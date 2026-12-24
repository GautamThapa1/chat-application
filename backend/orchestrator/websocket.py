"""WebSocket endpoint for chat messages, with background generation.

How it works (the important part):

* A generation (one service reply) is an asyncio task owned by the
  `GenerationHub`, NOT by the WebSocket that started it.
* The hub is keyed by (user_id, conversation_id), so every conversation has
  its own generation and its own status. Different conversations can generate
  at the same time.
* WebSockets are only "viewers": they subscribe to their user's events.
  Closing a socket (switching chat, refreshing the page, a network drop) just
  unsubscribes it. The task keeps consuming the service stream.
* Every event carries conversation_id and request_id so the browser can route
  it to the right conversation and ignore stale ones.
"""

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import grpc
from fastapi import WebSocket, WebSocketDisconnect

from backend.generated import chat_pb2
from backend.orchestrator import turns
from backend.orchestrator.rate_limit import message_limit_retry_after
from shared_common.common.log import trace_context

log = logging.getLogger(__name__)
# Same numbers as MAX_MESSAGE_CHARS / MAX_REQUEST_ID_CHARS in backend/chat/db.py;
# the orchestrator must not import backend.chat.
MAX_MESSAGE_CHARS = 10_000
MAX_REQUEST_ID_CHARS = 64
MAX_IMAGES_PER_MESSAGE = 3  # MAX_IMAGES_PER_MESSAGE in backend/chat/attachments.py

_GENERIC_CHAT_ERROR = "Something went wrong. Please try again."
_SAVE_PARTIAL_TIMEOUT_SECONDS = 5
_SAVE_PARTIAL_ATTEMPTS = 2
_CLAIM_STOP_TIMEOUT_SECONDS = 2
_FAILURE_TTL_SECONDS = 900  # how long a failed reply is remembered for `sync`


def _clock() -> float:
    """Monotonic seconds; tests patch this to move time."""
    return time.monotonic()


def _friendly_grpc_error(code: grpc.StatusCode) -> str:
    if code == grpc.StatusCode.UNAVAILABLE:
        return "The assistant is temporarily unavailable. Please try again."
    if code == grpc.StatusCode.RESOURCE_EXHAUSTED:
        return "The assistant is busy right now. Please try again shortly."
    return _GENERIC_CHAT_ERROR


def bad_id(value) -> bool:
    """True unless `value` is a positive integer (bools are not ids)."""
    return isinstance(value, bool) or not isinstance(value, int) or value < 1


def bad_attachment_ids(value) -> bool:
    """True unless `value` is a list of at most 3 distinct ids."""
    return (
        not isinstance(value, list)
        or len(value) > MAX_IMAGES_PER_MESSAGE
        or any(bad_id(item) for item in value)
        or len(set(value)) != len(value)
    )


class Connection:
    """One open WebSocket. Sends are serialised so events keep their order."""

    def __init__(self, websocket: WebSocket):
        self.websocket = websocket
        self._lock = asyncio.Lock()  # FIFO: first caller sends first
        self.alive = True

    async def send(self, data: dict) -> bool:
        if not self.alive:
            return False
        async with self._lock:
            try:
                await self.websocket.send_json(data)
                return True
            except Exception:  # a dead viewer must never break a generation
                self.alive = False
                return False


@dataclass
class Generation:
    """Everything the server knows about one in-flight reply."""

    user_id: int
    conversation_id: int
    request_id: str
    mode: str  # "message" | "edit" | "regenerate"
    prompt: str  # what the user asked (normal messages are saved only at the end)
    assistant_message_id: int | None = None  # set when regenerating
    message_id: int | None = None  # set when editing
    attachment_ids: list[int] = field(default_factory=list)  # new messages only
    revision: str = ""  # history an edit/regeneration is based on, from the service
    chunks: list[str] = field(default_factory=list)
    tool_results: list[dict] = field(default_factory=list)
    task: asyncio.Task | None = None
    stopping: bool = False  # Stop was accepted; later ones are ignored
    saving_stopped: bool = False  # saving the partial text; never cancel now
    # The save of the shown text made right after a claimed Stop, before the
    # cancel; the stop path reuses its result instead of saving again.
    early_save: asyncio.Task | None = None

    @property
    def text(self) -> str:
        return "".join(self.chunks)


class GenerationHub:
    """Registry of running generations and of connected viewers."""

    def __init__(self):
        # stores users generations and connections
        self._generations: dict[tuple[int, int], Generation] = {}
        self._connections: dict[int, set[Connection]] = {}
        self._stop_tasks: set[asyncio.Task] = set()
        # One failed reply per conversation, kept until the browser has seen it
        # (or it expires): (user_id, conversation_id) -> (expires_at, record).
        self._failures: dict[tuple[int, int], tuple[float, dict]] = {}

    def reset(self) -> None:
        """Forget everything (used by tests)."""
        self._generations.clear()
        self._connections.clear()
        self._stop_tasks.clear()
        self._failures.clear()

    # ---- viewers ---------------------------------------------------- #
    def add_connection(self, user_id: int, conn: Connection) -> None:
        self._connections.setdefault(user_id, set()).add(conn)

    def remove_connection(self, user_id: int, conn: Connection) -> None:
        conns = self._connections.get(user_id)
        if conns is not None:
            conns.discard(conn)
            if not conns:
                del self._connections[user_id]

    async def broadcast(self, user_id: int, event: dict) -> None:
        conns = list(self._connections.get(user_id, ()))
        if conns:
            await asyncio.gather(*(conn.send(event) for conn in conns))

    # ---- generations ------------------------------------------------ #
    def get(self, user_id: int, conversation_id: int) -> Generation | None:
        return self._generations.get((user_id, conversation_id))

    def active_event(self, user_id: int) -> dict:
        """Snapshot of this user's running generations, for (re)connecting."""
        return {
            "type": "active",
            "generations": [
                {
                    "conversation_id": gen.conversation_id,
                    "request_id": gen.request_id,
                    "mode": gen.mode,
                    "prompt": gen.prompt,
                    "assistant_message_id": gen.assistant_message_id,
                    "content": gen.text,
                    "tool_results": gen.tool_results,
                }
                for (uid, _), gen in self._generations.items()
                if uid == user_id
            ],
            "failed": self._failures_for(user_id),
        }

    def record_failure(self, gen: Generation, error: str) -> None:
        """Remember a failed reply so the next `sync` can tell the browser."""
        self._failures[(gen.user_id, gen.conversation_id)] = (
            _clock() + _FAILURE_TTL_SECONDS,
            {
                "conversation_id": gen.conversation_id,
                "request_id": gen.request_id,
                "mode": gen.mode,
                "prompt": gen.prompt,
                "message_id": gen.message_id,
                "assistant_message_id": gen.assistant_message_id,
                "error": error,
                "tool_results": list(gen.tool_results),
            },
        )

    def _failures_for(self, user_id: int) -> list[dict]:
        now = _clock()
        for key in [k for k, (expires, _) in self._failures.items() if expires <= now]:
            del self._failures[key]
        return [
            record
            for (uid, _), (_, record) in self._failures.items()
            if uid == user_id
        ]

    def seen_failure(self, user_id: int, request_id: object) -> None:
        """Forget this user's failure with that request id (unknown ids are ignored)."""
        for key, (_, record) in list(self._failures.items()):
            if key[0] == user_id and record["request_id"] == request_id:
                del self._failures[key]

    def start(self, gen: Generation, coroutine_factory) -> None:
        """Register `gen` and run it as a task that outlives any socket."""
        self._generations[(gen.user_id, gen.conversation_id)] = gen
        self._failures.pop((gen.user_id, gen.conversation_id), None)
        gen.task = asyncio.create_task(coroutine_factory(gen))
        gen.task.add_done_callback(lambda task: self._on_done(gen, task))

    def finish(self, gen: Generation) -> None:
        """Remove `gen` from the registry (safe to call twice)."""
        key = (gen.user_id, gen.conversation_id)
        if self._generations.get(key) is gen:
            del self._generations[key]

    @staticmethod
    def _cancel_task(gen: Generation) -> None:
        """Cancel the task unless it is done or already saving a stopped reply.

        Cancelling during that save would abandon it and lose the text.
        """
        if gen.task is not None and not gen.task.done() and not gen.saving_stopped:
            gen.task.cancel()

    async def stop(
        self, user_id: int, request_id: object, conversation_id: object, stub
    ) -> None:
        """Stop a reply: claim it in the service first, then cancel the task.

        The claim makes the service's own final save lose, so a Stop that lands
        during that save keeps the text as stopped, and it tells the service to
        save the stopped text itself when its stream is cancelled. "already_completed" means the
        full reply committed first, so the task is left to deliver `completed`.
        A failed claim falls back to cancelling alone.
        """
        gen = next(
            (
                g
                for (uid, conv_id), g in self._generations.items()
                if uid == user_id
                and g.request_id == request_id
                and (conversation_id is None or conversation_id == conv_id)
            ),
            None,
        )
        if gen is None or gen.task is None or gen.task.done() or gen.stopping:
            return
        gen.stopping = True
        try:
            response = await stub.ClaimStop(
                chat_pb2.ClaimStopRequest(
                    conversation_id=gen.conversation_id,
                    request_id=gen.request_id,
                ),
                timeout=_CLAIM_STOP_TIMEOUT_SECONDS,
            )
            if response.outcome == "already_completed":
                return
            # Save what the browser was shown now, before the cancel: once
            # turns run in this process, waiting for the turn to wind down would
            # lose the text if the process died in between. First commit wins.
            if not gen.saving_stopped:  # else the stop path is saving it already
                gen.early_save = asyncio.ensure_future(_save_stopped_reply(gen, stub))
                with contextlib.suppress(Exception):
                    await asyncio.shield(gen.early_save)
        except Exception as exc:
            log.warning("Could not claim the stop: %s", type(exc).__name__)
        self._cancel_task(gen)

    def start_stop(
        self, user_id: int, request_id: object, conversation_id: object, stub
    ) -> None:
        """Run `stop` as a task the hub keeps, so the socket keeps reading."""
        task = asyncio.create_task(
            self.stop(user_id, request_id, conversation_id, stub)
        )
        self._stop_tasks.add(task)
        task.add_done_callback(self._stop_done)

    def _stop_done(self, task: asyncio.Task) -> None:
        self._stop_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.warning(
                "Stop task failed: %s", type(task.exception()).__name__
            )

    def _on_done(self, gen: Generation, task: asyncio.Task) -> None:
        self.finish(gen)  # safety net: never leave a "busy" ghost behind
        if not task.cancelled() and task.exception() is not None:
            log.error("Message task crashed", exc_info=task.exception())


# One hub for the whole process. (With several worker processes each would
# have its own hub; run a single uvicorn worker, or move this state to Redis.)
hub = GenerationHub()


async def announce_title(user_id: int, conversation_id: int, title: str) -> None:
    """A new chat was named after its reply ended: tell every open page."""
    await hub.broadcast(user_id, {
        "type": "title", "conversation_id": conversation_id, "title": title})


async def _stopped_reply_outcome(gen: Generation, stub) -> str | None:
    """The early save's result if it finished, else save now (the backup)."""
    early = gen.early_save
    if early is not None:
        with contextlib.suppress(Exception):
            await asyncio.shield(early)
        if early.done() and not early.cancelled() and early.exception() is None:
            return early.result()
    return await _save_stopped_reply(gen, stub)


async def _save_stopped_reply(gen: Generation, stub) -> str | None:
    """Save what a stopped reply had produced, before the browser reloads.

    After a claimed Stop the service saves the stopped text itself; this is
    the backup, for when the service could not (or the claim failed, so it
    did not try). Whichever commits first wins: the other gets "saved". A
    normal message is added to the conversation. An edit
    or regeneration becomes a draft, so the earlier messages stay; for those the
    result is returned: "saved", "completed" or "failed". "completed" means the
    full reply was saved first; a normal message reports it too, and "failed"
    when its partial text could not be saved (None once it is saved). A
    retry is safe because the request_id makes a repeated save a no-op.
    """
    if gen.mode == "message":
        if gen.text:
            saved = await _save_with_retry(stub.SaveConversation, chat_pb2.SaveConversationRequest(
                conversation_id=gen.conversation_id,
                user_content=gen.prompt,
                assistant_content=gen.text,
                request_id=gen.request_id,
                attachment_ids=gen.attachment_ids,
            ))
            if saved is None:
                return "failed"  # the partial text is lost: say so
            if saved.outcome == "already_completed":
                return "completed"
        return None
    if not gen.text.strip():
        return None
    is_edit = gen.mode == "edit"
    response = await _save_with_retry(stub.SaveStoppedDraft, chat_pb2.SaveStoppedDraftRequest(
        conversation_id=gen.conversation_id,
        mode=gen.mode,
        target_message_id=gen.message_id if is_edit else gen.assistant_message_id,
        prompt=gen.prompt.strip() if is_edit else "",
        content=gen.text,
        request_id=gen.request_id,
        revision=gen.revision,
    ))
    outcome = response.outcome if response is not None else ""
    return {"saved": "saved", "already_completed": "completed"}.get(outcome, "failed")


async def _save_with_retry(rpc, request):
    """The RPC's response, or None if every attempt failed."""
    for attempt in range(1, _SAVE_PARTIAL_ATTEMPTS + 1):
        try:
            return await rpc(request, timeout=_SAVE_PARTIAL_TIMEOUT_SECONDS)
        except Exception:
            log.warning(
                "Could not save the stopped reply (attempt %d of %d)",
                attempt, _SAVE_PARTIAL_ATTEMPTS, exc_info=True,
            )
    return None


async def _run_generation(
    gen: Generation,
    stub,
    message: str,
    *,
    message_id: int | None = None,
) -> None:
    with trace_context():
        log.info("Starting chat generation")
        await _run_generation_with_trace(
            gen,
            stub,
            message,
            message_id=message_id,
        )


async def _run_generation_with_trace(
    gen: Generation,
    stub,
    message: str,
    *,
    message_id: int | None = None,
) -> None:
    """Bridge the service's gRPC stream to the existing WebSocket events."""
    conversation_id = gen.conversation_id
    request_id = gen.request_id

    async def emit(event_type: str, **fields) -> None:
        await hub.broadcast(gen.user_id, {
            "type": event_type,
            "conversation_id": conversation_id,
            "request_id": request_id,
            **fields,
        })

    async def emit_text(text: str, *, after_stop: bool = False) -> None:
        if gen.stopping and not after_stop:
            return  # Stop was pressed: the saved text is what was shown
        # The browser slices strings in UTF-16 units, where an emoji counts as 2.
        offset = len(gen.text.encode("utf-16-le", "surrogatepass")) // 2
        gen.chunks.append(text)
        await emit("chunk", content=text, offset=offset)

    async def emit_tool_result(tool: str, result: dict) -> None:
        index = len(gen.tool_results)
        tool_result = {"tool": tool, "result": result}
        gen.tool_results.append(tool_result)
        await emit("tool_result", index=index, **tool_result)

    terminal: tuple[str, dict] | None = None
    cancelled = False
    try:
        await emit("start", role="assistant")
        stream = stub.StreamMessage(chat_pb2.ChatTurnRequest(
            conversation_id=conversation_id,
            message=message,
            request_id=request_id,
            mode=gen.mode,
            message_id=message_id or 0,
            assistant_message_id=gen.assistant_message_id or 0,
            attachment_ids=gen.attachment_ids,
        ))
        saw_terminal = False
        events = stream.__aiter__()
        try:
            async for event in events:
                if saw_terminal:
                    raise ValueError("Chat stream returned events after termination.")
                payload = event.WhichOneof("payload")
                if payload == "started":
                    gen.revision = event.started.revision
                elif payload == "chunk":
                    await emit_text(event.chunk.content)
                elif payload == "tool_result":
                    result = json.loads(event.tool_result.result_json)
                    await emit_tool_result(event.tool_result.tool, result)
                elif payload == "status":
                    if not gen.stopping:
                        await emit("status", step=event.status.step, count=event.status.count)
                elif payload == "completed":
                    full_text = event.completed.full_text
                    if not full_text:
                        raise ValueError("Gemini returned an empty response.")
                    if not full_text.startswith(gen.text):
                        raise ValueError(
                            "Completed response did not match streamed text."
                        )
                    suffix = full_text[len(gen.text):]
                    if suffix:
                        await emit_text(suffix, after_stop=True)  # it finished first
                    terminal = ("complete", {})
                    saw_terminal = True
                elif payload == "cancelled":
                    terminal = ("cancelled", {})
                    saw_terminal = True
                elif payload == "error":
                    log.error(
                        "ChatService reported an error for request %s",
                        request_id,
                    )
                    terminal = ("error", {"error": _GENERIC_CHAT_ERROR})
                    saw_terminal = True
                else:
                    raise ValueError("Chat stream returned an unknown event.")
        except asyncio.CancelledError:
            stream.cancel()
            # A Stop that lands while an event is being sent leaves the turn
            # waiting at a yield: close it now, so its cleanup (the claimed
            # Stop's save) runs before the backup save below.
            aclose = getattr(events, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()
            raise
        except (grpc.aio.AioRpcError, turns.TurnRejected) as exc:
            log.error("gRPC stream failed: %s", exc.code())
            # FAILED_PRECONDITION carries only the service's attachment
            # messages (an image expired, foreign or already sent), written
            # for the user. Every other failure stays generic.
            error = (
                exc.details() or _GENERIC_CHAT_ERROR
                if exc.code() == grpc.StatusCode.FAILED_PRECONDITION
                else _friendly_grpc_error(exc.code())
            )
            terminal = ("error", {"error": error})
            saw_terminal = True

        if not saw_terminal and gen.stopping:
            # A claimed Stop makes the service's save end the stream with no
            # terminal event; treat it as a stop and save the partial text.
            raise asyncio.CancelledError
        if not saw_terminal:
            raise ValueError("Chat stream ended without a terminal event.")

    except asyncio.CancelledError:
        cancelled = True
        gen.saving_stopped = True
        draft = await _stopped_reply_outcome(gen, stub)
        terminal = ("cancelled", {"draft": draft} if draft else {})

    except Exception:
        log.exception("Failed to process chat message")
        terminal = ("error", {"error": _GENERIC_CHAT_ERROR})

    finally:
        # Free the conversation first, so a client that reacts to the final
        # event by sending again is not told "still answering".
        hub.finish(gen)
        if terminal is not None and terminal[0] == "error":
            hub.record_failure(gen, terminal[1]["error"])
        if terminal is not None:
            with contextlib.suppress(Exception):
                await emit(terminal[0], **terminal[1])

    if cancelled:
        raise asyncio.CancelledError


async def websocket_endpoint(
    websocket: WebSocket,
    stub,
    *,
    user_id: int,
    revalidate_session: Callable[[], Awaitable[int | None]] | None = None,
) -> None:
    await websocket.accept()
    log.info("WebSocket connected")
    conn = Connection(websocket)
    hub.add_connection(user_id, conn)

    try:
        while True:
            raw_message = await websocket.receive_text()

            # re-validate session on every message so expired websocket doesn't let it through
            if revalidate_session is not None:
                try:
                    current_user_id = await revalidate_session()
                except Exception:
                    log.exception("Session revalidation failed")
                    current_user_id = None
                if current_user_id is None or current_user_id != user_id:
                    log.warning("WebSocket session is invalid; closing connection")
                    await websocket.close(code=1008)
                    return

            # Parse the incoming message.
            try:
                payload = json.loads(raw_message)
            except json.JSONDecodeError:
                payload = {}
            kind = payload.get("type") if isinstance(payload, dict) else None

            # Heartbeat: the client asks "are you alive?", we answer at once.
            # Handled before the rate limit, so a throttled user stays connected.
            if kind == "ping":
                await conn.send({"type": "pong"})
                continue

            # "sync": the browser (re)connected and asks which generations are
            # still running, so it can show the right status per conversation.
            if kind == "sync":
                await conn.send(hub.active_event(user_id))
                continue

            # The browser showed a failed reply's notice: forget it.
            if kind == "seen_failure":
                hub.seen_failure(user_id, payload.get("request_id"))
                continue

            # stop/cancel one generation of this user
            if kind == "cancel":
                hub.start_stop(
                    user_id,
                    payload.get("request_id"),
                    payload.get("conversation_id"),
                    stub,
                )
                continue

            # Support structured JSON messages.
            if kind != "message":
                await conn.send({
                    "type": "error",
                    "request_id": None,
                    "error": "Invalid message payload.",
                })
                continue

            message = payload.get("content")
            request_id = payload.get("request_id")
            conversation_id = payload.get("conversation_id")
            mode = payload.get("mode", "message")
            message_id = payload.get("message_id")
            assistant_message_id = payload.get("assistant_message_id")
            attachment_ids = payload.get("attachment_ids", [])

            if (
                not isinstance(message, str)
                or not isinstance(request_id, str)
                or len(message) > MAX_MESSAGE_CHARS
                or len(request_id) > MAX_REQUEST_ID_CHARS
                or bad_id(conversation_id)
                or mode not in {"message", "edit", "regenerate"}
                or bad_attachment_ids(attachment_ids)
                or (mode != "message" and attachment_ids)
                # Blank text needs an image; for an edit the service checks
                # the images already linked to the message.
                or (mode == "message" and not message.strip() and not attachment_ids)
                or (mode == "edit" and bad_id(message_id))
                or (mode == "regenerate" and bad_id(assistant_message_id))
            ):
                await conn.send({
                    "type": "error",
                    "request_id": request_id,
                    "error": "Invalid message payload.",
                })
                continue

            # One at a time PER CONVERSATION; other conversations are free.
            # Refused messages do not use up the user's quota.
            if hub.get(user_id, conversation_id) is not None:
                await conn.send({
                    "type": "error",
                    "conversation_id": conversation_id,
                    "request_id": request_id,
                    "error": "Still answering the previous message.",
                })
                continue

            # Rate limit: only valid messages count, since only they cost money.
            retry_after = message_limit_retry_after(user_id)
            if retry_after is not None:
                await conn.send({
                    "type": "error",
                    "conversation_id": conversation_id,
                    "request_id": request_id,
                    "error": f"Too many messages. Try again in {retry_after}s.",
                })
                continue

            gen = Generation(
                user_id=user_id,
                conversation_id=conversation_id,
                request_id=request_id,
                mode=mode,
                prompt=message,
                assistant_message_id=(
                    assistant_message_id if mode == "regenerate" else None
                ),
                message_id=message_id if mode == "edit" else None,
                attachment_ids=attachment_ids,
            )
            hub.start(
                gen,
                lambda g, message=message, message_id=message_id: _run_generation(
                    g, stub, message,
                    message_id=message_id,
                ),
            )

    except WebSocketDisconnect:
        log.info("WebSocket disconnected")
    finally:
        # Only the viewer leaves. Running generations are NOT cancelled: they
        # finish, save to the database, and the browser re-syncs on return.
        conn.alive = False
        hub.remove_connection(user_id, conn)
