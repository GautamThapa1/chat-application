"""One chat turn, run in the orchestrator (plan 3).

The turn reads its context from chat (``GetTurnContext``), runs the LLM library
(Gemini calls from here; data through chat's ``CallData``; graph state through
chat's checkpoint RPCs), and saves through ``SaveTurn``, which commits the whole
turn in one transaction. It yields the same ``ChatEvent`` messages chat's
``StreamMessage`` sent, so the WebSocket bridge and the browser see no change,
and the same Stop guarantees hold:

- a reply is saved only on success, or on a claimed Stop with its partial text
  (``SaveTurn(stopped=True)``, which writes nothing without a claim);
- a full save that finds a Stop claim (``ABORTED``) keeps the whole text as the
  stopped reply, and the stream ends with no terminal event;
- the final save is shielded, so a cancel landing mid-save still commits.

A request chat refuses before the turn starts raises ``TurnRejected`` with chat's
status code and details, as the old stream's abort did.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from datetime import datetime
from typing import AsyncIterator
from zoneinfo import ZoneInfo

import grpc
from google.genai import errors as genai_errors
from google.genai import types

from backend.generated import chat_pb2, records_pb2
from backend.llm import api_keys, change_lines, chat_title, gemini_errors, runner
from backend.llm.turn_control import TurnControl, TurnStopped
from backend.llm.usage import TurnUsage, metered
from backend.orchestrator import proposals
from backend.orchestrator import admin
from backend.orchestrator.grpc_session import Identity, internal_metadata
from backend.orchestrator.llm_ports import RemoteData, RpcCheckpointSaver, turn_identity
from shared_common.common import spans
from shared_common.common.log import get_trace_id

logger = logging.getLogger(__name__)

TURN_TIMEOUT_SECONDS = 180
MAX_CONCURRENT_TURNS = 40  # as chat capped its streams
CHAT_STREAM_ERROR_MESSAGE = "Something went wrong. Please try again."
# A rate limit (429) or an overload that outlived the SDK retry (503): waiting helps.
_GEMINI_BUSY = (429, 503)
_RPC_TIMEOUT_SECONDS = 30
_USAGE_TIMEOUT_SECONDS = 2  # a count is not worth holding the end of a turn
REQUEST_TIMEOUT_MS = 60_000  # per attempt; the SDK retries only 503, stream_model_call a timeout
REQUEST_ATTEMPTS = 2


def build_http_options() -> types.HttpOptions:
    """Time limit and retry rules for the turn's Gemini requests."""
    retry_options = types.HttpRetryOptions(
        attempts=REQUEST_ATTEMPTS, initial_delay=1, max_delay=5, http_status_codes=[503])
    # Without this header the SDK asks the server to end every request after
    # the network timeout, which would cut off long replies.
    return types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS, retry_options=retry_options,
        headers={"X-Server-Timeout": str(TURN_TIMEOUT_SECONDS)})

# Kept equal to backend/chat/db.py CHANGE_CARDS (the layout forbids sharing).
CHANGE_CARDS = {
    "update_note": ("note", "note_id"),
    "save_note": ("note", "note_id"),
    "update_memory": ("memory", "memory_id"),
    "save_memory": ("memory", "memory_id"),
    "update_task": ("task", "task_id"),
    "create_task": ("task", "task_id"),
}


# A chat with no subject yet is tried again after its next message, up to its third.
NAMING_TRIES = 3


class TurnRejected(Exception):
    """Chat refused the turn before it started (code and details as chat sent them)."""

    def __init__(self, code: grpc.StatusCode, details: str) -> None:
        super().__init__(details)
        self._code, self._details = code, details

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return self._details


def startup_summary() -> str:
    """The turn settings the web app runs with, for its startup line. Names,
    models and on/off only: a secret is never printed."""
    import os

    from backend.llm.embeddings import embedding_model

    def on(*names: str) -> str:
        return "on" if all(os.getenv(name) for name in names) else "off"

    return (
        f"model={os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite')} "
        f"embeddings={embedding_model()} "
        f"max_input_tokens={os.getenv('GEMINI_MAX_INPUT_TOKENS', '24000')} "
        f"gemini_keys={len(api_keys.from_env('GEMINI_API_KEY'))} "
        f"tavily_keys={len(api_keys.from_env('TAVILY_API_KEY'))} "
        f"web_search={on('TAVILY_API_KEY')} push={on('VAPID_PRIVATE_KEY', 'VAPID_SUBJECT')}"
    )


def change_cards(tool: str, result) -> list[dict]:
    """The Undo cards a saved reply keeps from one streamed tool result (as chat
    kept them): an update with an `undo`, and each create_tasks revision as the
    single update_task card of that task; never a `changed_since` result."""
    if not isinstance(result, dict):
        return []
    if tool == "create_tasks":
        return [
            {"tool": "update_task", "result": {
                **{k: v for k, v in entry.items() if k != "position"},
                "status": change_lines.task_status(entry.get("undo"))}}
            for entry in result.get("updated") or []
            if isinstance(entry, dict) and isinstance(entry.get("undo"), dict)
            and isinstance(entry.get("task_id"), int)
        ]
    kind = CHANGE_CARDS.get(tool)
    if (kind is None or result.get("changed_since")
            or not isinstance(result.get("undo"), dict)
            or not isinstance(result.get(kind[1]), int)):
        return []
    return [{"tool": tool, "result": result}]


def time_context(timezone: str) -> str:
    """Tell the model today's date, so relative dates are not guessed."""
    try:
        zone = ZoneInfo(timezone)
    except Exception:
        zone, timezone = ZoneInfo("UTC"), "UTC"
    now = datetime.now(zone)
    return (
        f"The current date and time for this user is {now:%A, %Y-%m-%d %H:%M} "
        f"({timezone}). Work out relative dates from it, and ask if a date is ambiguous."
    )


def log_turn(turn_log: dict, usage: TurnUsage) -> None:
    """How a turn ended, how long it took, what it cost and which tools ran.
    Names and numbers only: never the message, reply or tool arguments."""
    turn = {
        "outcome": turn_log["outcome"],
        "mode": turn_log["mode"],
        "ms": int((time.monotonic() - turn_log["started"]) * 1000),
        "model_calls": usage.model_calls,
        "tokens_in": usage.tokens_in,
        "tokens_out": usage.tokens_out,
        "tools": list(turn_log["tools"]),
    }
    level = logging.INFO if turn["outcome"] in ("completed", "stopped") else logging.WARNING
    logger.log(
        level,
        "Turn %s mode=%s ms=%d model_calls=%d tokens_in=%d tokens_out=%d tools=%s",
        turn["outcome"], turn["mode"], turn["ms"], turn["model_calls"],
        turn["tokens_in"], turn["tokens_out"], ",".join(turn["tools"]) or "-",
        extra={"turn": turn},
    )


def _since_the_trace_began() -> int:
    trace = spans.current()
    return round((time.monotonic() - trace.spans[0].start) * 1000) if trace is not None else 0


def _describe_trace(turn_log: dict, usage: TurnUsage) -> None:
    """The turn's outcome and counts, on its trace."""
    trace = spans.current()
    if trace is not None:
        trace.spans[0].set(
            mode=turn_log["mode"], outcome=turn_log["outcome"], log_trace=get_trace_id(),
            model_calls=usage.model_calls, tools_run=len(turn_log["tools"]),
            first_ms=turn_log.get("first_ms"))


async def _fixed_turn(reply: str):
    """A reply the application wrote itself, with no model call."""
    yield ("chunk", reply)


class TurnRunner:
    """Runs turns: chat's stubs (async for the turn's own calls, sync for the
    library's ports, which run in worker threads) and the Gemini clients."""

    def __init__(self, *, chat_aio, chat_sync, gemini_client, gemini_aio, model: str,
                 records_aio=None, records_sync=None,
                 on_title=None, tracer=None,
                 max_concurrent_turns: int = MAX_CONCURRENT_TURNS) -> None:
        # Told (user_id, conversation_id, title) when a chat is named; without
        # it, chats keep the title made from their first message.
        self.on_title = on_title
        self.tracer = tracer  # tracing.Tracer; None: turns are not traced
        self.chat_aio = chat_aio
        self.chat_sync = chat_sync
        self.records_aio = records_aio
        self.records_sync = records_sync
        self.gemini_client = gemini_client
        self.gemini_aio = gemini_aio
        self.model = model
        self._background: set = set()
        self._slots = asyncio.Semaphore(max_concurrent_turns)
        self.active_turns = 0  # for the health line

    def trace(self, request):
        """What to run a turn inside: its trace, or nothing while tracing is off."""
        if self.tracer is None:
            return contextlib.nullcontext()
        return self.tracer.turn(request.conversation_id)

    async def drain(self, timeout: float = 5) -> None:
        """Let background EndTurn calls finish (at shutdown, before the channel closes)."""
        if self._background:
            await asyncio.wait(set(self._background), timeout=timeout)

    async def _rpc(self, who: Identity, method: str, message):
        return await getattr(self.chat_aio, method)(
            message, metadata=internal_metadata(who.user_id, who.timezone),
            timeout=_RPC_TIMEOUT_SECONDS)

    async def _store_cards(self, who: Identity, request, mode: str, saved,
                           changes: list[dict]) -> None:
        """Keep a saved reply's Undo cards in records, next to the items they
        undo: an edit moves the removed replies' cards onto the new reply, a
        regenerate drops them, then this turn's cards are stored (newest wins).
        The reply is already saved, so a failure loses only the cards."""
        if self.records_aio is None or not saved.message_id:
            return
        metadata = internal_metadata(who.user_id, who.timezone)
        removed = list(saved.removed_message_ids)
        try:
            if removed and mode == "edit":
                await self.records_aio.MoveReplyChanges(records_pb2.MoveReplyChangesRequest(
                    conversation_id=request.conversation_id, from_message_ids=removed,
                    to_message_id=saved.message_id), metadata=metadata,
                    timeout=_RPC_TIMEOUT_SECONDS)
            elif removed:
                await self.records_aio.DropReplyChanges(records_pb2.DropReplyChangesRequest(
                    conversation_id=request.conversation_id, message_ids=removed),
                    metadata=metadata, timeout=_RPC_TIMEOUT_SECONDS)
            if changes:
                await self.records_aio.StoreReplyChanges(records_pb2.StoreReplyChangesRequest(
                    conversation_id=request.conversation_id, message_id=saved.message_id,
                    cards_json=json.dumps(changes), key=f"cards:{request.request_id}"),
                    metadata=metadata, timeout=_RPC_TIMEOUT_SECONDS)
        except grpc.aio.AioRpcError as exc:
            logger.warning("Could not keep the reply's cards: %s", exc.code().name)

    async def _context(self, request, who: Identity):
        try:
            context = await self._rpc(who, "GetTurnContext", request)
            images = []
            for attachment in context.attachments:
                data = await self._rpc(who, "GetAttachment", chat_pb2.GetAttachmentRequest(
                    attachment_id=attachment.id))
                images.append({"id": attachment.id, "mime": data.mime, "data": data.data})
        except grpc.aio.AioRpcError as exc:
            if exc.code() in (grpc.StatusCode.NOT_FOUND, grpc.StatusCode.INVALID_ARGUMENT,
                              grpc.StatusCode.FAILED_PRECONDITION):
                raise TurnRejected(exc.code(), exc.details() or "") from None
            raise
        return context, images

    def _end_turn(self, who: Identity, request, forget: bool) -> None:
        """The turn ended with no saved reply: its marker goes (chat's EndTurn)
        and, if the graph ran, its thread too, under the card lock, so it leaves
        no cards. In the background, since it may run while the turn is being cancelled; if this
        process dies first, chat drops the thread once the marker is stale."""

        async def end():
            try:
                await proposals.end_turn(who, request.conversation_id, request.request_id,
                                         forget)
            except Exception as exc:
                logger.warning("Could not end the turn in chat: %s", type(exc).__name__)

        with spans.aside():  # it goes on after the turn's trace
            task = asyncio.ensure_future(end())
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _reserve(self, who: Identity) -> str:
        """Why this user may not send a message now, or "". If the count cannot
        be read the message goes through: a limit must not take the app down."""
        limit = admin.daily_limit(who.user_id)
        try:
            refused = (await self.chat_aio.ReserveTurn(
                chat_pb2.ReserveTurnRequest(daily_limit=limit),
                metadata=internal_metadata(who.user_id, who.timezone),
                timeout=_USAGE_TIMEOUT_SECONDS)).refused
        except Exception as exc:
            logger.warning("Could not check the message limit: %s", type(exc).__name__)
            return ""
        if refused == "blocked":
            return "Your account has been blocked from using the assistant."
        if refused == "limit":
            return (f"You have used your {limit} message{'' if limit == 1 else 's'} for today. "
                    "The limit resets at midnight Pacific time.")
        return ""

    def _name_chat(self, who: Identity, conversation_id: int, message: str, reply: str) -> None:
        """Name a new chat in the background: the reply is already saved, and
        any failure only leaves the title it has."""

        async def name():
            with (self.tracer.turn(conversation_id, "chat_title") if self.tracer
                  else contextlib.nullcontext()):
                await suggest()

        async def suggest():
            usage = TurnUsage()
            try:
                title = await chat_title.suggest(
                    metered(self.gemini_aio, usage), self.model, message, reply)
                if title and (await self._rpc(who, "NameConversation",
                                              chat_pb2.NameConversationRequest(
                                                  conversation_id=conversation_id,
                                                  title=title))).applied:
                    await self.on_title(who.user_id, conversation_id, title)
            except Exception as exc:
                logger.warning("Could not name the chat: %s", type(exc).__name__)
            finally:
                if usage.model_calls:
                    await self._record_usage(who, usage)

        with spans.aside():
            task = asyncio.ensure_future(name())
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _record_usage(self, who: Identity, usage: TurnUsage) -> None:
        """Count the turn for the admin page. Losing the count never loses the
        reply, and a cancel does not stop the write."""
        async def record():
            try:
                await self.chat_aio.RecordTurnUsage(
                    chat_pb2.TurnUsageRequest(
                        model_calls=usage.model_calls, tokens_in=usage.tokens_in,
                        tokens_out=usage.tokens_out, tokens_cached=usage.tokens_cached),
                    metadata=internal_metadata(who.user_id, who.timezone),
                    timeout=_USAGE_TIMEOUT_SECONDS)
            except Exception as exc:
                logger.warning("Could not record the turn's usage: %s", type(exc).__name__)

        task = asyncio.ensure_future(record())
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        await asyncio.shield(task)

    async def stream(self, request, who: Identity,
                     cancelled: threading.Event | None = None) -> AsyncIterator:
        """Run one turn and yield chat_pb2.ChatEvent messages."""
        if self._slots.locked():
            raise TurnRejected(grpc.StatusCode.RESOURCE_EXHAUSTED,
                               "Too many active chat streams.")
        async with self._slots:
            self.active_turns += 1
            try:
                async with contextlib.aclosing(self._stream(request, who, cancelled)) as events:
                    async for event in events:
                        yield event
            finally:
                self.active_turns -= 1

    async def _stream(self, request, who: Identity,
                      cancelled: threading.Event | None = None) -> AsyncIterator:
        # Read by tool code in worker threads, so it stays a threading.Event.
        cancelled = cancelled or threading.Event()
        mode = request.mode or "message"
        usage = TurnUsage()
        turn_log = {"outcome": "error", "mode": mode, "tools": [],
                    "started": time.monotonic()}
        try:
            try:
                context, images = await self._context(request, who)
            except TurnRejected:
                turn_log["outcome"] = "rejected"
                raise
            except Exception as exc:
                logger.error("Generation failed before it started: %s", type(exc).__name__)
                yield chat_pb2.ChatEvent(
                    request_id=request.request_id,
                    error=chat_pb2.ChatError(message=CHAT_STREAM_ERROR_MESSAGE))
                return
            refused = await self._reserve(who)
            if refused:
                turn_log["outcome"] = "limited"  # ends the turn chat had started
                raise TurnRejected(grpc.StatusCode.FAILED_PRECONDITION, refused)
            # aclosing: a close at a yield reaches _generate, whose handler
            # keeps a claimed Stop's text.
            async with contextlib.aclosing(self._generate(
                    request, who, mode, context, images, cancelled, usage,
                    turn_log)) as events:
                async for event in events:
                    if "first_ms" not in turn_log and event.WhichOneof("payload") == "chunk":
                        turn_log["first_ms"] = _since_the_trace_began()
                    yield event
        except asyncio.CancelledError:  # a Stop, also while the turn still loads
            if not turn_log.get("graph_ran") and turn_log["outcome"] == "error":
                turn_log["outcome"] = "stopped"
            raise
        finally:
            if turn_log["outcome"] not in ("completed", "rejected"):
                # A failed or stopped turn leaves no journal or tracker card.
                self._end_turn(who, request, forget=bool(turn_log.get("graph_ran")))
            log_turn(turn_log, usage)
            _describe_trace(turn_log, usage)
            try:
                if usage.model_calls:  # a failed or stopped turn used quota too
                    await self._record_usage(who, usage)
            finally:
                trace = spans.current()
                if trace is not None:  # a Stop or a limit is not a failure
                    trace.spans[0].finish(
                        ok=turn_log["outcome"] in ("completed", "stopped", "limited"))

    async def _generate(self, request, who, mode, context, images, cancelled, usage,
                        turn_log):
        message = context.message
        history = json.loads(context.history_json)
        revision = context.revision
        chunks: list[str] = []
        offset = 0
        tool_result_index = 0
        changes: list[dict] = []  # the turn's Undo cards, saved with a finished reply
        ended = False  # a terminal event was sent, or the stop is handled
        full_text = ""

        def save_request(reply: str, stopped: bool, clear_cards=()) -> chat_pb2.SaveTurnRequest:
            return chat_pb2.SaveTurnRequest(
                conversation_id=request.conversation_id, mode=mode,
                request_id=request.request_id, message=message if not stopped else request.message,
                reply=reply, attachment_ids=list(request.attachment_ids),
                message_id=request.message_id,
                assistant_message_id=request.assistant_message_id,
                replace_assistant_id=context.replace_assistant_id,
                keep_clear_cards=list(clear_cards), stopped=stopped, revision=revision)

        async def save_stop(text: str) -> None:
            """After a claimed Stop, keep `text` (SaveTurn writes nothing without
            the claim). Shielded like the final save; the bridge's own save after
            the Stop is the backup."""
            nonlocal ended
            ended = True
            if not text.strip():
                return
            save = asyncio.ensure_future(self._rpc(who, "SaveTurn", save_request(text, True)))
            try:
                await asyncio.shield(save)
            except asyncio.CancelledError:
                await asyncio.wait({save})
                _report_stop_save(save)
                raise
            except Exception:
                pass  # reported below; the bridge's save remains
            _report_stop_save(save)

        try:
            yield chat_pb2.ChatEvent(request_id=request.request_id,
                                     started=chat_pb2.Started(revision=revision))
            if cancelled.is_set():
                turn_log["outcome"] = "stopped"
                return  # Stop: end quietly, no text to keep
            answered = None
            if mode == "message" and not request.attachment_ids:
                answered = await proposals.typed_answer(
                    who, request.conversation_id, message, history, request.request_id)
            control = TurnControl(
                allow_writes=mode != "regenerate",
                can_confirm=mode == "message",
                conversation_id=request.conversation_id,
                turn_anchor=context.anchor,
                create_anchor=context.create_anchor,
                create_seed=context.seed,
                cancelled=cancelled,
                deadline=time.monotonic() + TURN_TIMEOUT_SECONDS,
                time_context=time_context(who.timezone),
                editing=mode == "edit",
            )
            turn_log["graph_ran"] = not answered
            spans.score("tool_errors", 0)  # counted up by flow.tool_step
            with turn_identity(who):
                turn = _fixed_turn(answered) if answered else runner.run_turn_async(
                    message, self.gemini_client, metered(self.gemini_aio, usage), self.model,
                    history, who.user_id, request.request_id, images=images, control=control,
                    data=RemoteData(self.chat_sync, who, records=self.records_sync),
                    checkpointer=RpcCheckpointSaver(self.chat_sync, who),
                    thread_id=f"{int(who.user_id)}:{int(request.conversation_id)}",
                )
                # The limit covers each await on the turn, never a yield.
                deadline = asyncio.get_running_loop().time() + TURN_TIMEOUT_SECONDS
                try:
                    while True:
                        async with asyncio.timeout_at(deadline):
                            try:
                                kind, *payload = await anext(turn)
                            except StopAsyncIteration:
                                break
                        if cancelled.is_set():
                            turn_log["outcome"] = "stopped"
                            await save_stop("".join(chunks))
                            return  # Stop: end quietly
                        if kind == "chunk":
                            text = payload[0]
                            chunks.append(text)
                            yield chat_pb2.ChatEvent(
                                request_id=request.request_id,
                                chunk=chat_pb2.TextChunk(content=text, offset=offset))
                            offset += len(text)
                        elif kind == "tool_result":
                            tool, result = payload
                            turn_log["tools"].append(tool)
                            changes.extend(change_cards(tool, result))
                            yield chat_pb2.ChatEvent(
                                request_id=request.request_id,
                                tool_result=chat_pb2.ToolResult(
                                    index=tool_result_index, tool=tool,
                                    result_json=json.dumps(result)))
                            tool_result_index += 1
                        elif kind == "status":
                            step, count = payload
                            yield chat_pb2.ChatEvent(
                                request_id=request.request_id,
                                status=chat_pb2.Status(step=step, count=count))
                        elif kind == "final":
                            chunks.append(payload[0])
                        else:
                            raise ValueError(f"Unknown Gemini turn event: {kind!r}.")
                finally:
                    await turn.aclose()

            # Stop may arrive while the last read is still in flight.
            if cancelled.is_set():
                turn_log["outcome"] = "stopped"
                await save_stop("".join(chunks))
                return

            full_text = "".join(chunks)
            if not full_text:
                raise ValueError("Gemini returned an empty response.")

            # Shielded: a cancel during the save must not leave half a turn, so a
            # started save always runs to its commit (or failure) in chat.
            save = asyncio.ensure_future(self._rpc(
                who, "SaveTurn", save_request(full_text, False, control.clear_cards)))
            try:
                await asyncio.shield(save)
            except asyncio.CancelledError:
                await asyncio.wait({save})
                if not save.cancelled() and save.exception() is None:
                    ended = True  # the full reply is saved: no stop save
                raise

            turn_log["outcome"] = "completed"  # saved: the reply is kept
            trace = spans.current()
            if trace is not None and "reply_not_empty" not in trace.scores:
                spans.score("reply_not_empty", True)  # else a fixed reply stood in
            ended = True
            await self._store_cards(who, request, mode, save.result(), changes)
            if (self.on_title and mode == "message" and save.result().needs_title
                    and len(history) < 2 * NAMING_TRIES and not chat_title.small_talk(message)):
                self._name_chat(who, request.conversation_id, message, full_text)
            yield chat_pb2.ChatEvent(request_id=request.request_id,
                                     completed=chat_pb2.Completed(full_text=full_text))
        except grpc.aio.AioRpcError as exc:
            if exc.code() != grpc.StatusCode.ABORTED or not full_text:
                logger.error("Generation failed: chat answered %s", exc.code())
                yield chat_pb2.ChatEvent(
                    request_id=request.request_id,
                    error=chat_pb2.ChatError(message=CHAT_STREAM_ERROR_MESSAGE))
                return
            # A Stop claimed this reply during its final save: the whole text is
            # kept as the stopped reply (or draft), not lost.
            turn_log["outcome"] = "stopped"
            await save_stop(full_text)
            return
        except (asyncio.CancelledError, GeneratorExit):
            # Stop cancelled the task, which aborts the in-flight Gemini read.
            # Tool code in threads sees the flag, so no new model or tool call
            # starts. A claimed Stop keeps the text so far; the bridge's own
            # save is the backup. A plain disconnect (no claim) saves nothing.
            cancelled.set()
            turn_log["outcome"] = "stopped"
            if not ended:
                await save_stop("".join(chunks))
            raise
        except TurnStopped:
            cancelled.set()
            turn_log["outcome"] = "stopped"
            await save_stop("".join(chunks))
            return
        except Exception as exc:
            if isinstance(exc, genai_errors.APIError) and exc.code in _GEMINI_BUSY:
                # Shown as "busy": waiting helps, unlike after other failures.
                turn_log["outcome"] = "rate_limited" if exc.code == 429 else "overloaded"
                logger.warning("Gemini refused the turn: %s", gemini_errors.describe(exc))
                raise TurnRejected(grpc.StatusCode.RESOURCE_EXHAUSTED,
                                   "The model is busy.") from None
            turn_log["outcome"] = "timeout" if isinstance(exc, TimeoutError) else "error"
            logger.exception("Generation failed")
            yield chat_pb2.ChatEvent(request_id=request.request_id,
                                     error=chat_pb2.ChatError(message=CHAT_STREAM_ERROR_MESSAGE))


def _report_stop_save(save: "asyncio.Future") -> None:
    """Log how the save of a claimed Stop went: never its text."""
    if save.cancelled():
        return
    error = save.exception()
    if error is not None:
        code = error.code().name if isinstance(error, grpc.aio.AioRpcError) else None
        logger.warning("Stop save failed: %s", code or type(error).__name__)
    else:
        logger.info("Stop saved by the turn: %s", save.result().outcome)
