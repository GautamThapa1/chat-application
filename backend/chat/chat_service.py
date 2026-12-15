"""gRPC servicer for ChatService — each RPC delegates to db.py."""

import asyncio
import contextlib
import json
import logging
import os
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import grpc
from google.genai import errors as genai_errors

from backend.generated import chat_pb2, chat_pb2_grpc
from backend.chat import clear_cards, journal, record_proposals
from backend.chat import attachments, db, memory_store, text_items, trackers
from backend.chat import checkpoint_store, data_rpc
from backend.chat.checkpoint_store import turn_checkpoint
from backend.chat.llm_data import ChatDataAdapter
from backend.llm.tracker_units import to_x100
from backend.llm import runner as gemini_chat
from backend.chat import local_users
from backend.internal_auth import InternalInterceptor, current_user_id
from backend.llm.usage import TurnUsage, metered
from backend.llm.turn_control import TurnControl, TurnStopped

logger = logging.getLogger(__name__)

# Chat's data for the LLM library: every turn reads and writes through it.
_CHAT_DATA = ChatDataAdapter()


class _ConversationMessageNotFound(LookupError):
    pass


_CHAT_STREAM_ERROR_MESSAGE = "Something went wrong. Please try again."
# Gemini's answer when the project's quota (requests per minute) is used up.
_GEMINI_RATE_LIMITED = 429
_INVALID_REQUEST_MESSAGE = "Invalid request."
# Checked before each model and tool call, so a turn can overrun by one call.
TURN_TIMEOUT_SECONDS = 180


def _time_context(user_id: int) -> str:
    """Tell the model today's date, so relative dates are not guessed."""
    zone = db.get_user_timezone(user_id)
    now = datetime.now(ZoneInfo(zone))
    return (
        f"The current date and time for this user is {now:%A, %Y-%m-%d %H:%M} "
        f"({zone}). Work out relative dates from it, and ask if a date is ambiguous."
    )


def _raised_at(exc: BaseException) -> str:
    """file:line where an exception was raised, for a log line without its message."""
    frame = exc.__traceback__
    while frame is not None and frame.tb_next is not None:
        frame = frame.tb_next
    if frame is None:
        return "unknown"
    return f"{os.path.basename(frame.tb_frame.f_code.co_filename)}:{frame.tb_lineno}"


async def _abort_invalid(context, exc: ValueError) -> None:
    """Reject bad input, showing only messages written for the user."""
    if isinstance(exc, db.InvalidInput):
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
    # The type and where it was raised: the message may quote what the user sent.
    logger.warning("Rejected a request: %s at %s", type(exc).__name__, _raised_at(exc))
    await context.abort(grpc.StatusCode.INVALID_ARGUMENT, _INVALID_REQUEST_MESSAGE)


async def _require_text(context, *values: str) -> None:
    if not all(value.strip() for value in values):
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Text cannot be blank.")


async def _require_within_limits(context, *, message: str = "", request_id: str = "") -> None:
    if len(message) > db.MAX_MESSAGE_CHARS:
        await context.abort(
            grpc.StatusCode.INVALID_ARGUMENT,
            f"Messages can be at most {db.MAX_MESSAGE_CHARS} characters.",
        )
    if len(request_id) > db.MAX_REQUEST_ID_CHARS:
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Request id is too long.")


def _prepare_turn(request, user_id: int, mode: str):
    """Everything a turn reads before generation, in one thread hop.

    Returns (revision, message, history, replace_assistant_id, anchor,
    create anchor, create seed, images); images are the turn's attachments, each {"id", "mime", "data"}.
    """
    # Taken before the history is read, so a change in between makes a
    # stopped draft stale rather than wrongly current.
    revision = (
        "" if mode == "message"
        else db.conversation_revision(user_id, request.conversation_id)
    )
    message, history, replace_assistant_id, images = _load_history_for_mode(
        request, user_id, mode
    )
    anchor = db.turn_anchor(
        user_id,
        request.conversation_id,
        request.message_id if mode == "edit" else None,
        regenerating=replace_assistant_id if mode == "regenerate" else None,
    )
    # The exact prompt of a stopped reply repeats that turn: its creates are
    # keyed on the stopped turn's anchor and seed, also when it is later
    # edited or regenerated (turn_keys remembers both).
    stopped_anchor = (
        db.create_anchor(user_id, request.conversation_id, message, anchor)
        if mode == "message" else None
    )
    seed, create_anchor = db.turn_keys(
        user_id, request.conversation_id, anchor, message,
        list(request.attachment_ids), mode, stopped_anchor,
    )
    return (revision, message, history, replace_assistant_id, anchor,
            create_anchor, seed, images)


_BULK_UPDATE_STATUS = "📅 Task deadline updated"


def _change_cards(tool: str, result) -> list[dict]:
    """The Undo cards a saved reply keeps from one streamed tool result.

    An update with an `undo` is kept as streamed. A create_tasks revision is
    kept per task, as the single update_task card of that task, so the
    browser renders it like any other. A result marked `changed_since`
    carries no undo and is never kept.
    """
    if not isinstance(result, dict):
        return []
    if tool == "create_tasks":
        return [
            {"tool": "update_task", "result": {
                **{k: v for k, v in entry.items() if k != "position"},
                "status": _BULK_UPDATE_STATUS}}
            for entry in result.get("updated") or []
            if isinstance(entry, dict) and isinstance(entry.get("undo"), dict)
            and isinstance(entry.get("task_id"), int)
        ]
    kind = db.CHANGE_CARDS.get(tool)
    if (kind is None or result.get("changed_since")
            or not isinstance(result.get("undo"), dict)
            or not isinstance(result.get(kind[1]), int)):
        return []
    return [{"tool": tool, "result": result}]


def _save_turn(request, user_id: int, mode: str, message: str, full_text: str,
               replace_assistant_id: int | None, clear_cards_asked: list[str] = (),
               changes: list[dict] = ()) -> str:
    """Commit a finished reply (one complete sync unit, run in a thread).

    `changes` (the turn's update cards) are kept with the saved reply.
    Returns the outcome ("saved", or "already_completed" for a new message
    whose request was saved before)."""
    if mode == "edit":
        if not db.replace_edited_turn(
            user_id,
            request.conversation_id,
            request.message_id,
            message,
            full_text,
            request.request_id,
            changes=list(changes),
        ):
            raise ValueError("Could not save the edited message.")
        return "saved"
    elif replace_assistant_id is not None:
        replaced = db.replace_assistant_response(
            user_id,
            request.conversation_id,
            replace_assistant_id,
            full_text,
            request.request_id,
            changes=list(changes),
        )
        if not replaced:
            raise ValueError("Could not replace the assistant response.")
        return "saved"
    else:
        return db.save_conversation(
            user_id,
            request.conversation_id,
            message,
            full_text,
            request.request_id,
            attachment_ids=list(request.attachment_ids),
            keep_clear_cards=list(clear_cards_asked),
            changes=list(changes),
        )


def _save_claimed_stop(request, user_id: int, mode: str, text: str,
                       revision: str) -> str:
    """Keep a stopped reply's text, only if a Stop claimed it (a thread hop).

    The same saves the orchestrator makes after a Stop (SaveConversation,
    SaveStoppedDraft), so whichever commits first wins and the other is a
    no-op. The prompt is kept as sent, as the orchestrator does: the browser
    compares it. Returns the outcome; "not_claimed" when no Stop claimed it
    (a plain disconnect), which writes nothing.
    """
    if mode == "message":
        return db.save_conversation(
            user_id, request.conversation_id, request.message, text,
            request.request_id, attachment_ids=list(request.attachment_ids),
            stop_save=True, require_claim=True,
        )
    is_edit = mode == "edit"
    return db.save_stopped_draft(
        user_id, request.conversation_id, mode,
        request.message_id if is_edit else request.assistant_message_id,
        text, request.message.strip() if is_edit else "",
        request.request_id, revision, require_claim=True,
    )


async def _fixed_turn(reply: str):
    """A reply the application wrote itself, with no model call."""
    yield ("chunk", reply)


def _journal_fields(values: dict) -> chat_pb2.JournalFields:
    return chat_pb2.JournalFields(**{name: values[name] for name in journal.EDITABLE})


def _tracker_fields(values: dict) -> chat_pb2.TrackerFields:
    return chat_pb2.TrackerFields(
        category=values["category"], event_date=values["event_date"], note=values["note"],
        amounts=[chat_pb2.TrackerAmount(unit=a["unit"], amount=a["amount_x100"] / 100)
                 for a in values["amounts"]])


def _record_proposal(card: dict) -> chat_pb2.RecordProposal:
    if card["type"] == "book":
        return chat_pb2.RecordProposal(
            proposal_id=card["proposal_id"], type="book", action=card["action"],
            record_id=card["record_id"] or 0, unchanged=card["unchanged"],
            created_at=card["created_at"], book=chat_pb2.BookFields(**card["fields"]))
    journal_type = card["type"] == "journal"
    fields, before = card["fields"], card.get("before")
    convert = _journal_fields if journal_type else _tracker_fields
    name = "journal" if journal_type else "tracker"
    return chat_pb2.RecordProposal(
        proposal_id=card["proposal_id"], type=card["type"], action=card["action"],
        record_id=card["record_id"] or 0, unchanged=card["unchanged"],
        created_at=card["created_at"],
        **{name: convert(fields)}, **({f"{name}_before": convert(before)} if before else {}),
    )


def _tracker_edits(fields: chat_pb2.TrackerFields) -> dict:
    """Card edits as stored values; to_x100 refuses a bad amount (InvalidInput)."""
    return {
        "category": fields.category, "event_date": fields.event_date, "note": fields.note,
        "amounts": [{"unit": a.unit, "amount_x100": to_x100(a.amount)}
                    for a in fields.amounts],
    }








_NO_CLEAR_CARD = "This request has expired or was already answered. Ask again."
_EMPTY_MESSAGE = "Message content must not be empty."


async def _check_turn_request(context, request, mode: str) -> None:
    """The checks every turn request passes (StreamMessage, GetTurnContext)."""
    if request.conversation_id < 1:
        await context.abort(
            grpc.StatusCode.INVALID_ARGUMENT,
            "conversation_id must be a positive integer.",
        )
    if mode not in {"message", "edit", "regenerate"}:
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid message mode.")
    if mode == "edit" and request.message_id < 1:
        await context.abort(
            grpc.StatusCode.INVALID_ARGUMENT,
            "message_id must be a positive integer.",
        )
    if mode == "regenerate" and request.assistant_message_id < 1:
        await context.abort(
            grpc.StatusCode.INVALID_ARGUMENT,
            "assistant_message_id must be a positive integer.",
        )


def _load_history_for_mode(
    request,
    user_id: int,
    mode: str,
) -> tuple[str, list[dict[str, str]], int | None, list[dict]]:
    """Returns (message, history, replace_assistant_id, images).

    A message needs text or at least one image. Edit and regenerate re-send
    the images already linked to the turn's user message.
    """
    if db.get_conversation(user_id, request.conversation_id) is None:
        raise db.ConversationNotFound

    if mode == "edit":
        # Nothing is written until the new reply is complete.
        message = request.message.strip()
        success, history = db.get_edit_context(
            user_id,
            request.conversation_id,
            request.message_id,
        )
        if not success:
            raise _ConversationMessageNotFound("Message not found.")
        images = attachments.list_for_message(user_id, request.message_id)
        if not message and not images:
            raise db.InvalidInput(_EMPTY_MESSAGE)
        return message, history, None, images

    if mode == "regenerate":
        success, message, history = db.get_regeneration_context(
            user_id,
            request.conversation_id,
            request.assistant_message_id,
        )
        if not success:
            raise _ConversationMessageNotFound("Message not found.")
        user_message_id = db.preceding_user_message_id(
            user_id, request.conversation_id, request.assistant_message_id
        )
        images = attachments.list_for_message(user_id, user_message_id)
        return message, history, request.assistant_message_id, images

    if not request.message.strip() and not request.attachment_ids:
        raise db.InvalidInput(_EMPTY_MESSAGE)
    images = attachments.load_for_turn(
        user_id, request.conversation_id, request.attachment_ids
    )
    history = [
        {"role": row["role"], "content": row["content"]}
        for row in db.get_conversation_messages(user_id, request.conversation_id)
    ]
    return request.message, history, None, images


def _report_stop_save(save: "asyncio.Future") -> None:
    """Log how the service's save of a claimed Stop went: never its text."""
    if save.cancelled():
        return
    error = save.exception()
    if error is not None:
        logger.warning("Stop save failed: %s", type(error).__name__)
    elif save.result() != "not_claimed":
        logger.info("Stop saved by the service: %s", save.result())


def _forget_turn_state(user_id: int, conversation_id: int) -> None:
    """Drop the conversation's saved agent state in the background (it may run
    while the handler is being cancelled, so it is not awaited)."""
    task = asyncio.ensure_future(record_proposals.forget_thread(user_id, conversation_id))
    _background.add(task)
    task.add_done_callback(_background.discard)


_background: set = set()


def _log_turn(turn_log: dict, usage: "TurnUsage") -> None:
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


def _text_expected(request) -> dict | None:
    """An Undo's `expected` note or memory text (compare-and-set), else None."""
    if not request.HasField("expected"):
        return None
    return {"title": request.expected.title, "content": request.expected.content}


def _task_expected(request) -> dict | None:
    """An Undo's `expected` task fields (compare-and-set), else None."""
    if not request.HasField("expected"):
        return None
    expected = request.expected
    return {"title": expected.title, "due_at_utc": expected.due_at_utc,
            "legacy_due_date": expected.legacy_due_date}


class ChatServicer(chat_pb2_grpc.ChatServiceServicer):
    def __init__(
        self,
        gemini_client=None,
        model: str | None = None,
        max_concurrent_streams: int = 40,
        gemini_aio=None,
    ):
        if max_concurrent_streams < 1:
            raise ValueError("max_concurrent_streams must be positive.")
        self._gemini_client = gemini_client
        # The async client makes model calls; the sync one stays for tools.
        self._gemini_aio = (
            gemini_aio if gemini_aio is not None else getattr(gemini_client, "aio", None)
        )
        if gemini_client is not None and self._gemini_aio is None:
            raise ValueError(
                "ChatServicer needs an async Gemini client: pass gemini_aio, "
                "or a gemini_client that has .aio."
            )
        self._model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self._stream_slots = asyncio.Semaphore(max_concurrent_streams)

    async def SendMessage(self, request, context):
        user_id = current_user_id()
        if request.role not in {"", "user"}:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "Only user messages are accepted."
            )
        reply = f"Echo: {request.content}"
        try:
            await asyncio.to_thread(
                db.save_conversation,
                user_id,
                request.conversation_id,
                request.content,
                reply,
            )
        except db.ConversationNotFound:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
        return chat_pb2.ChatResponse(role="assistant", content=reply)

    async def StreamMessage(self, request, context):
        user_id = current_user_id()
        await _require_within_limits(
            context, message=request.message, request_id=request.request_id
        )
        if self._stream_slots.locked():
            await context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                "Too many active chat streams.",
            )
        await self._stream_slots.acquire()
        try:
            # aclosing: when gRPC closes this generator, the inner one's
            # finally (closing the turn) runs now, not at garbage collection.
            async with contextlib.aclosing(
                self._stream_message_events(request, context, user_id)
            ) as events:
                async for event in events:
                    yield event
        finally:
            self._stream_slots.release()

    async def _stream_message_events(self, request, context, user_id: int):
        # Read by tool code in worker threads, so it stays a threading.Event.
        cancelled = threading.Event()
        context.add_done_callback(lambda _context: cancelled.set())
        mode = request.mode or "message"

        await _check_turn_request(context, request, mode)

        logger.info("StreamMessage started")

        # One summary line however the turn ends (_log_turn): never text.
        usage = TurnUsage()
        turn_log = {"outcome": "error", "mode": mode, "tools": [],
                    "started": time.monotonic()}
        try:
            try:
                # images: the turn's attachments, validated here, for the model.
                revision, message, history, replace_assistant_id, anchor, create_anchor, seed, images = (
                    await asyncio.to_thread(_prepare_turn, request, user_id, mode)
                )
            except db.ConversationNotFound:
                turn_log["outcome"] = "rejected"
                await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
            except _ConversationMessageNotFound as exc:
                turn_log["outcome"] = "rejected"
                await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
            except attachments.AttachmentUnavailable as exc:
                # Its own status: the orchestrator shows only these details.
                turn_log["outcome"] = "rejected"
                await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
            except ValueError as exc:
                turn_log["outcome"] = "rejected"
                await _abort_invalid(context, exc)
            except Exception:
                logger.exception("StreamMessage failed before generation")
                yield chat_pb2.ChatEvent(
                    request_id=request.request_id,
                    error=chat_pb2.ChatError(message=_CHAT_STREAM_ERROR_MESSAGE),
                )
                return

            chunks = []
            offset = 0
            tool_result_index = 0
            changes = []  # the turn's Undo cards, saved with a finished reply
            ended = False  # a terminal event was sent, or the stop is handled

            async def save_stop(text: str) -> None:
                """After a claimed Stop, keep `text` here, not only in the
                orchestrator, whose save is lost if it crashes after the claim.
                Shielded like the final save; a failure leaves its backup."""
                nonlocal ended
                ended = True
                if not text.strip():
                    return
                save = asyncio.ensure_future(asyncio.to_thread(
                    _save_claimed_stop, request, user_id, mode, text, revision))
                try:
                    await asyncio.shield(save)
                except asyncio.CancelledError:
                    await asyncio.wait({save})
                    _report_stop_save(save)
                    raise
                except Exception:
                    pass  # reported below; the orchestrator's save remains
                _report_stop_save(save)

            try:
                yield chat_pb2.ChatEvent(
                    request_id=request.request_id,
                    started=chat_pb2.Started(revision=revision),
                )
                if cancelled.is_set():
                    turn_log["outcome"] = "stopped"
                    return  # Stop: end quietly, no text to keep
                time_context = await asyncio.to_thread(_time_context, user_id)
                answered = None
                if mode == "message" and not request.attachment_ids:
                    answered = await record_proposals.typed_answer(
                        user_id, request.conversation_id, message, history)
                control = TurnControl(
                    allow_writes=mode != "regenerate",
                    can_confirm=mode == "message",
                    conversation_id=request.conversation_id,
                    turn_anchor=anchor,
                    create_anchor=create_anchor,
                    create_seed=seed,
                    cancelled=cancelled,
                    deadline=time.monotonic() + TURN_TIMEOUT_SECONDS,
                    time_context=time_context,
                    editing=mode == "edit",
                )
                saver, thread = turn_checkpoint(user_id, request.conversation_id)
                turn_log["graph_ran"] = not answered
                turn = _fixed_turn(answered) if answered else gemini_chat.run_turn_async(
                    message,
                    self._gemini_client,
                    metered(self._gemini_aio, usage),
                    self._model,
                    history,
                    user_id,
                    request.request_id,
                    images=images,
                    control=control,
                    data=_CHAT_DATA,
                    checkpointer=saver,
                    thread_id=thread,
                )
                # The limit covers each await on the turn, never a yield: the
                # consumer of this generator may resume it from another task.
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
                                chunk=chat_pb2.TextChunk(
                                    content=text,
                                    offset=offset,
                                ),
                            )
                            offset += len(text)
                        elif kind == "tool_result":
                            tool, result = payload
                            turn_log["tools"].append(tool)
                            changes.extend(_change_cards(tool, result))
                            yield chat_pb2.ChatEvent(
                                request_id=request.request_id,
                                tool_result=chat_pb2.ToolResult(
                                    index=tool_result_index,
                                    tool=tool,
                                    result_json=json.dumps(result),
                                ),
                            )
                            tool_result_index += 1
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

                # Shielded: a cancel during the save must not leave half a turn,
                # so a started save always runs to its commit (or failure).
                save = asyncio.ensure_future(asyncio.to_thread(
                    _save_turn, request, user_id, mode, message, full_text,
                    replace_assistant_id, list(control.clear_cards),
                    changes,
                ))
                try:
                    await asyncio.shield(save)
                except asyncio.CancelledError:
                    await asyncio.wait({save})
                    # The handler is cancelled anyway; retrieve a failed save's
                    # error (ReplyStopped, ...) so asyncio does not log it.
                    if not save.cancelled() and save.exception() is None:
                        ended = True  # the full reply is saved: no stop save
                    raise

                turn_log["outcome"] = "completed"  # saved: the reply is kept
                ended = True
                yield chat_pb2.ChatEvent(
                    request_id=request.request_id,
                    completed=chat_pb2.Completed(full_text=full_text),
                )
            except db.ReplyStopped:
                # A Stop claimed this reply during its final save: the whole
                # text is kept as the stopped reply (or draft), not lost.
                turn_log["outcome"] = "stopped"
                await save_stop(full_text)
                return
            except (asyncio.CancelledError, GeneratorExit):
                # The client cancelled (Stop): gRPC cancelled this task, which
                # aborts the in-flight Gemini read (GeneratorExit: it was
                # cancelled while this generator waited at a yield). Tool code
                # in threads sees the flag, so no new model or tool call
                # starts. A claimed Stop keeps the text so far; the
                # orchestrator's own save is the backup. A plain disconnect
                # (no claim) saves nothing.
                cancelled.set()
                turn_log["outcome"] = "stopped"
                if not ended:
                    await save_stop("".join(chunks))
                raise
            except TurnStopped:
                # Stop seen by the agent: end quietly, keeping the text so far
                # if the Stop was claimed (the orchestrator saves it too).
                cancelled.set()
                turn_log["outcome"] = "stopped"
                await save_stop("".join(chunks))
                return
            except Exception as exc:
                if isinstance(exc, genai_errors.APIError) and exc.code == _GEMINI_RATE_LIMITED:
                    # Its own status, which the orchestrator shows as "busy":
                    # waiting helps, unlike after other failures. Nothing is saved.
                    turn_log["outcome"] = "rate_limited"
                    await context.abort(
                        grpc.StatusCode.RESOURCE_EXHAUSTED, "The model's rate limit was reached."
                    )
                turn_log["outcome"] = "timeout" if isinstance(exc, TimeoutError) else "error"
                logger.exception("StreamMessage failed")
                yield chat_pb2.ChatEvent(
                    request_id=request.request_id,
                    error=chat_pb2.ChatError(message=_CHAT_STREAM_ERROR_MESSAGE),
                )
        finally:
            if turn_log.get("graph_ran") and turn_log["outcome"] != "completed":
                # A failed or stopped turn leaves no journal or tracker card.
                _forget_turn_state(user_id, request.conversation_id)
            _log_turn(turn_log, usage)

    # ---------------------------------------------------------------- #
    # Saving a stopped reply
    # ---------------------------------------------------------------- #
    async def SaveConversation(self, request, context):
        # The user's text may be blank only when the message has images.
        await _require_text(context, request.assistant_content)
        if not request.attachment_ids:
            await _require_text(context, request.user_content)
        await _require_within_limits(
            context, message=request.user_content, request_id=request.request_id
        )
        try:
            outcome = await asyncio.to_thread(db.save_conversation,
                current_user_id(),
                request.conversation_id,
                request.user_content,
                request.assistant_content,
                request.request_id,
                attachment_ids=list(request.attachment_ids),
                stop_save=True,  # only the orchestrator's Stop path calls this RPC
            )
        except db.ConversationNotFound:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.SaveConversationResponse(success=True, outcome=outcome)

    async def ClaimStop(self, request, context):
        await _require_text(context, request.request_id)
        await _require_within_limits(context, request_id=request.request_id)
        user_id = current_user_id()
        try:
            outcome = await asyncio.to_thread(
                db.claim_stop, user_id, request.conversation_id, request.request_id
            )
        except db.ConversationNotFound:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
        logger.info(
            "ClaimStop %s user=%s conversation=%s",
            outcome, user_id, request.conversation_id,
        )
        return chat_pb2.ClaimStopResponse(outcome=outcome)

    async def SaveStoppedDraft(self, request, context):
        if request.mode not in {"edit", "regenerate"}:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid message mode.")
        if request.target_message_id < 1:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "target_message_id must be a positive integer.",
            )
        await _require_text(context, request.content, request.request_id, request.revision)
        await _require_within_limits(
            context, message=request.prompt, request_id=request.request_id
        )
        if request.mode == "edit" and not request.prompt.strip():
            # A blank edit is valid only for a message that has images.
            if not await asyncio.to_thread(attachments.message_has_images,
                current_user_id(), request.target_message_id
            ):
                await _require_text(context, request.prompt)
        try:
            outcome = await asyncio.to_thread(db.save_stopped_draft,
                current_user_id(),
                request.conversation_id,
                request.mode,
                request.target_message_id,
                request.content,
                request.prompt if request.mode == "edit" else "",
                request.request_id,
                request.revision,
            )
        except db.ConversationNotFound:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
        return chat_pb2.SaveStoppedDraftResponse(outcome=outcome)

    async def _own_thread(self, context, thread_id: str) -> None:
        # Another user's thread (or a malformed id) is NOT_FOUND, never 403.
        if not checkpoint_store.owns_thread(current_user_id(), thread_id):
            await context.abort(grpc.StatusCode.NOT_FOUND, "Thread not found.")

    async def GetCheckpoint(self, request, context):
        await self._own_thread(context, request.thread_id)
        raw = await asyncio.to_thread(
            checkpoint_store.get_raw, request.thread_id, request.checkpoint_ns,
            request.checkpoint_id,
        )
        if raw is None:
            return chat_pb2.GetCheckpointResponse(found=False)
        return chat_pb2.GetCheckpointResponse(
            found=True,
            checkpoint_id=raw["checkpoint_id"],
            parent_checkpoint_id=raw["parent_checkpoint_id"],
            checkpoint_type=raw["checkpoint_type"], checkpoint=raw["checkpoint"],
            metadata_type=raw["metadata_type"], metadata=raw["metadata"],
            writes=[chat_pb2.CheckpointWrite(**w) for w in raw["writes"]],
        )

    async def PutCheckpoint(self, request, context):
        await self._own_thread(context, request.thread_id)
        await _require_text(context, request.checkpoint_id)
        await asyncio.to_thread(
            checkpoint_store.put_raw, request.thread_id, request.checkpoint_ns,
            request.checkpoint_id, request.parent_checkpoint_id, request.checkpoint_type,
            request.checkpoint, request.metadata_type, request.metadata,
        )
        return chat_pb2.PutCheckpointResponse()

    async def PutCheckpointWrites(self, request, context):
        await self._own_thread(context, request.thread_id)
        await _require_text(context, request.checkpoint_id, request.task_id)
        await asyncio.to_thread(
            checkpoint_store.put_writes_raw, request.thread_id, request.checkpoint_ns,
            request.checkpoint_id, request.task_id, request.task_path,
            [(w.idx, w.channel, w.value_type, w.value) for w in request.writes],
            request.replace,
        )
        return chat_pb2.PutCheckpointWritesResponse()

    async def KeepLatestCheckpoint(self, request, context):
        await self._own_thread(context, request.thread_id)
        await asyncio.to_thread(checkpoint_store.agent_saver().keep_latest, request.thread_id)
        return chat_pb2.KeepLatestCheckpointResponse()

    async def DeleteCheckpointThread(self, request, context):
        # A failed or stopped turn drops its thread, so it leaves no cards.
        # Under the thread's lock, so it never races a card's Save or Dismiss.
        await self._own_thread(context, request.thread_id)
        user_id, conversation_id = (int(part) for part in request.thread_id.split(":"))
        await record_proposals.forget_thread(user_id, conversation_id)
        return chat_pb2.DeleteCheckpointThreadResponse()

    async def TypedAnswer(self, request, context):
        """A typed yes or no to the journal card the last reply offered,
        answered here, where card answers hold the thread's lock."""
        await self._own_conversation(context, request.conversation_id)
        try:
            history = json.loads(request.history_json or "[]")
        except ValueError:
            history = None
        if not isinstance(history, list):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid request.")
        reply = await record_proposals.typed_answer(
            current_user_id(), request.conversation_id, request.message, history)
        return chat_pb2.TypedAnswerResponse(answered=reply is not None, reply=reply or "")

    async def ReserveWebSearch(self, request, context):
        if min(request.daily_limit, request.monthly_limit, request.user_monthly_limit) < 1:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Limits must be positive.")
        allowed = await asyncio.to_thread(
            db.reserve_web_search, current_user_id(), request.daily_limit,
            request.monthly_limit, None, request.user_monthly_limit,
        )
        return chat_pb2.ReserveWebSearchResponse(allowed=allowed)

    async def _own_conversation(self, context, conversation_id: int) -> None:
        if await asyncio.to_thread(
            db.get_conversation, current_user_id(), conversation_id
        ) is None:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")

    async def GetJournalQuestion(self, request, context):
        await self._own_conversation(context, request.conversation_id)
        state = await asyncio.to_thread(
            journal.load_question, current_user_id(), request.conversation_id)
        if state is None:
            return chat_pb2.GetJournalQuestionResponse(found=False)
        return chat_pb2.GetJournalQuestionResponse(found=True, state_json=json.dumps(state))

    async def PutJournalQuestion(self, request, context):
        await self._own_conversation(context, request.conversation_id)
        try:
            state = json.loads(request.state_json)
        except ValueError:
            state = None
        if not isinstance(state, dict):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid request.")
        await asyncio.to_thread(
            journal.save_question, current_user_id(), request.conversation_id, state)
        return chat_pb2.PutJournalQuestionResponse()

    async def GetTurnContext(self, request, context):
        """What a turn run outside chat reads before generation: today's
        _prepare_turn, with attachment ids and types instead of bytes (the
        caller fetches each file with GetAttachment)."""
        mode = request.mode or "message"
        await _require_within_limits(
            context, message=request.message, request_id=request.request_id)
        await _check_turn_request(context, request, mode)
        user_id = current_user_id()
        try:
            (revision, message, history, replace_assistant_id, anchor, create_anchor,
             seed, images) = await asyncio.to_thread(_prepare_turn, request, user_id, mode)
        except db.ConversationNotFound:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
        except _ConversationMessageNotFound as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except attachments.AttachmentUnavailable as exc:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.TurnContext(
            revision=revision, message=message, history_json=json.dumps(history),
            replace_assistant_id=replace_assistant_id or 0, anchor=anchor,
            create_anchor=create_anchor, seed=seed,
            attachments=[chat_pb2.TurnAttachment(id=i["id"], mime=i["mime"])
                         for i in images],
        )

    async def SaveTurn(self, request, context):
        """Save a turn run outside chat, in one transaction keyed by
        request_id: today's final save, or (stopped) the save of a Stop's
        text, which writes only under a Stop claim. A full save that finds a
        Stop claim answers ABORTED (ReplyStopped)."""
        mode = request.mode or "message"
        if mode not in {"message", "edit", "regenerate"}:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid message mode.")
        await _require_text(context, request.request_id)
        await _require_within_limits(
            context, message=request.message, request_id=request.request_id)
        try:
            changes = json.loads(request.change_cards_json or "[]")
        except ValueError:
            changes = None
        if not isinstance(changes, list) or not all(isinstance(c, dict) for c in changes):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid request.")
        user_id = current_user_id()
        try:
            if request.stopped:
                outcome = await asyncio.to_thread(
                    _save_claimed_stop, request, user_id, mode, request.reply,
                    request.revision)
            else:
                outcome = await asyncio.to_thread(
                    _save_turn, request, user_id, mode, request.message, request.reply,
                    request.replace_assistant_id or None, list(request.keep_clear_cards),
                    changes)
        except db.ReplyStopped:
            await context.abort(grpc.StatusCode.ABORTED, "The reply was stopped.")
        except db.ConversationNotFound:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
        except ValueError as exc:
            await _abort_invalid(context, exc)
        logger.info("SaveTurn %s user=%s conversation=%s mode=%s",
                    outcome, user_id, request.conversation_id, mode)
        return chat_pb2.SaveTurnResponse(outcome=outcome)

    async def CallData(self, request, context):
        try:
            args = json.loads(request.args_json or "{}")
        except ValueError:
            args = None
        try:
            result = await asyncio.to_thread(
                data_rpc.call, current_user_id(), request.method, args)
        except data_rpc.UnknownCall:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid request.")
        except tuple(error for error, _ in data_rpc.ERROR_KINDS) as exc:
            kind = next(name for error, name in data_rpc.ERROR_KINDS if isinstance(exc, error))
            return chat_pb2.DataCallResponse(error_kind=kind, error_message=str(exc))
        return chat_pb2.DataCallResponse(result_json=json.dumps(result))

    async def DeleteStoppedDraft(self, request, context):
        if not await asyncio.to_thread(db.delete_stopped_draft,
            current_user_id(), request.conversation_id, request.draft_id
        ):
            await context.abort(grpc.StatusCode.NOT_FOUND, "Draft not found.")
        return chat_pb2.DeleteStoppedDraftResponse(success=True)

    async def ListRecordProposals(self, request, context):
        cards = await record_proposals.list_pending(current_user_id(), request.conversation_id)
        return chat_pb2.ListRecordProposalsResponse(
            proposals=[_record_proposal(card) for card in cards])

    async def ResolveRecordProposal(self, request, context):
        edits = None
        try:
            if request.HasField("journal_edits"):
                edits = {name: getattr(request.journal_edits, name) for name in journal.EDITABLE}
                edits["tags"] = list(edits["tags"])
            elif request.HasField("tracker_edits"):
                edits = _tracker_edits(request.tracker_edits)
            outcome = await record_proposals.resolve(
                current_user_id(), request.conversation_id, request.proposal_id,
                request.decision, edits)
        except ValueError as exc:
            await _abort_invalid(context, exc)
        record = outcome["record"] or {}
        return chat_pb2.ResolveRecordProposalResponse(
            status=outcome["status"], message=outcome["message"],
            action=record.get("action", ""),
            record_id=record.get("entry_id") or record.get("record_id") or 0)

    async def ListClearCards(self, request, context):
        cards = await asyncio.to_thread(
            clear_cards.list_cards, current_user_id(), request.conversation_id)
        return chat_pb2.ListClearCardsResponse(
            cards=[chat_pb2.ClearCard(**card) for card in cards])

    async def ConfirmClearCard(self, request, context):
        if request.action not in clear_cards.ACTIONS:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Unknown delete card.")
        try:
            done = await asyncio.to_thread(
                clear_cards.confirm, current_user_id(), request.conversation_id, request.action,
                request.scope)
        except db.ConfirmationInvalid:
            await context.abort(grpc.StatusCode.NOT_FOUND, _NO_CLEAR_CARD)
        logger.info("Delete card confirmed action=%s deleted=%d user_id=%d",
                    done["action"], done["deleted_count"], current_user_id())
        return chat_pb2.ConfirmClearCardResponse(**done)

    async def DismissClearCard(self, request, context):
        if not await asyncio.to_thread(
                clear_cards.dismiss, current_user_id(), request.conversation_id,
                request.action, request.scope):
            await context.abort(grpc.StatusCode.NOT_FOUND, _NO_CLEAR_CARD)
        logger.info("Delete card kept action=%s user_id=%d", request.action, current_user_id())
        return chat_pb2.DismissClearCardResponse(success=True)

    async def CreateConversation(self, request, context):
        conversation = await asyncio.to_thread(db.create_conversation, current_user_id(), request.title)
        return chat_pb2.CreateConversationResponse(
            conversation=_conversation_message(conversation)
        )


    async def ListConversations(self, request, context):
        user_id = current_user_id()

        # Use defaults when the caller omits pagination values.
        limit = request.limit or 20
        offset = request.offset

        try:
            conversations, total_count = await asyncio.to_thread(db.list_conversations,
                user_id,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            await _abort_invalid(context, exc)

        return chat_pb2.ListConversationsResponse(
            conversations=[
                _conversation_message(row)
                for row in conversations
            ],
            total_count=total_count,
        )


    async def GetConversation(self, request, context):
        user_id = current_user_id()
        conversation, messages, drafts, cards = await asyncio.to_thread(
            _conversation_with_messages, user_id, request.conversation_id
        )
        if conversation is None:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
        return chat_pb2.GetConversationResponse(
            conversation=_conversation_message(conversation),
            messages=[
                chat_pb2.ConversationMessage(
                    message_id=row["id"],
                    conversation_id=row["conversation_id"],
                    user_id=row["user_id"],
                    role=row["role"],
                    content=row["content"],
                    created_at=str(row["created_at"] or ""),
                    attachments=[
                        chat_pb2.AttachmentInfo(**info) for info in row["attachments"]
                    ],
                    change_cards_json=[
                        json.dumps(card) for card in cards.get(row["id"], [])
                    ],
                )
                for row in messages
            ],
            drafts=[
                chat_pb2.StoppedDraft(
                    **{**row, "created_at": str(row["created_at"] or "")}
                )
                for row in drafts
            ],
        )

    async def DeleteConversation(self, request, context):
        deleted = await asyncio.to_thread(db.delete_conversation,
            current_user_id(), request.conversation_id
        )
        if not deleted:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
        return chat_pb2.DeleteConversationResponse(success=True)

    async def SearchConversations(self, request, context):
        user_id = current_user_id()
        try:
            # Titles only: message content and vectors are not searched.
            rows = await asyncio.to_thread(db.search_conversation_titles,
                user_id, request.keyword, limit=request.limit or 20
            )
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.SearchConversationsResponse(
            results=[
                chat_pb2.ConversationSearchResult(
                    conversation_id=row["conversation_id"],
                    title=row["title"],
                    excerpt=row["excerpt"],
                    updated_at=str(row["updated_at"] or ""),
                    score=row["score"],
                    message_start_id=row.get("message_start_id", 0),
                    message_end_id=row.get("message_end_id", 0),
                )
                for row in rows
            ]
        )

    async def EditConversationMessage(self, request, context):
        try:
            success, content = await asyncio.to_thread(db.edit_conversation_message,
                current_user_id(),
                request.conversation_id,
                request.message_id,
                request.content,
            )
        except ValueError as exc:
            await _abort_invalid(context, exc)
        if not success:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Message not found.")
        return chat_pb2.EditConversationMessageResponse(
            success=True,
            user_content=content,
        )

    async def RegenerateConversationMessage(self, request, context):
        success, user_content, history = await asyncio.to_thread(db.get_regeneration_context,
            current_user_id(),
            request.conversation_id,
            request.assistant_message_id,
        )
        if not success:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Message not found.")
        return chat_pb2.RegenerateConversationMessageResponse(
            success=True,
            user_content=user_content,
            history=[
                chat_pb2.ConversationMessage(
                    conversation_id=request.conversation_id,
                    user_id=current_user_id(),
                    role=row["role"],
                    content=row["content"],
                )
                for row in history
            ],
        )

    async def ReplaceConversationMessage(self, request, context):
        success = await asyncio.to_thread(db.replace_assistant_response,
            current_user_id(),
            request.conversation_id,
            request.message_id,
            request.content,
            request.request_id,
        )
        if not success:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Message not found.")
        return chat_pb2.ReplaceConversationMessageResponse(success=True)

    # ---------------------------------------------------------------- #
    # Attachments (image bytes are never logged)
    # ---------------------------------------------------------------- #
    async def SaveAttachment(self, request, context):
        try:
            result = await asyncio.to_thread(
                attachments.save_attachment_idempotent,
                current_user_id(),
                request.conversation_id,
                request.upload_id,
                request.filename,
                request.data,
            )
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.AttachmentInfo(
            id=result["id"],
            mime=result["mime"],
            filename=result["filename"],
            size_bytes=result["size_bytes"],
            pages=result["pages"],
        )

    async def GetAttachment(self, request, context):
        row = await asyncio.to_thread(
            attachments.get_attachment, current_user_id(), request.attachment_id
        )
        if row is None:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Attachment not found.")
        return chat_pb2.AttachmentData(
            mime=row["mime"], filename=row["filename"], data=row["data"]
        )

    async def DeleteAttachment(self, request, context):
        deleted = await asyncio.to_thread(
            attachments.delete_attachment, current_user_id(), request.attachment_id
        )
        if not deleted:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Attachment not found.")
        return chat_pb2.DeleteAttachmentResponse(success=True)

    # ---------------------------------------------------------------- #
    # Notes  (db.save_note / db.search_notes)
    # ---------------------------------------------------------------- #
    async def SaveNote(self, request, context):
        await _require_text(context, request.title, request.content)
        try:
            result = await asyncio.to_thread(db.save_note_idempotent,
                current_user_id(),
                request.title,
                request.content,
                request.idempotency_key,
            )
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.SaveNoteResponse(
            note=chat_pb2.Note(
                id=result["id"],
                title=result["title"],
                content=result["content"],
                created_at=result["created_at"],
            )
        )

    async def UpdateNote(self, request, context):
        await _require_text(context, request.title, request.content)
        user_id = current_user_id()
        try:
            result = await asyncio.to_thread(db.update_note_idempotent,
                user_id,
                request.note_id,
                request.title,
                request.content,
                request.idempotency_key,
                _text_expected(request),
            )
        except db.StaleVersion as exc:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        if not result["found"]:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Note not found.")
        return chat_pb2.UpdateNoteResponse(
            note=chat_pb2.Note(
                id=result["id"],
                title=result["title"],
                content=result["content"],
                created_at=result["created_at"],
            )
        )

    async def DeleteNote(self, request, context):
        return chat_pb2.DeleteNoteResponse(
            success=await asyncio.to_thread(db.delete_note, current_user_id(), request.note_id)
        )

    async def ListNotes(self, request, context):
        try:
            rows, total = await asyncio.to_thread(
                text_items.list_items, text_items.NOTE, current_user_id(),
                limit=request.limit or 20, offset=request.offset)
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.ListNotesResponse(
            notes=[chat_pb2.Note(id=r["id"], title=r["title"], content=r["content"],
                                 created_at=str(r["created_at"] or "")) for r in rows],
            total_count=total)

    async def SearchNotes(self, request, context):
        rows = await asyncio.to_thread(db.search_notes, current_user_id(), request.keyword)
        return chat_pb2.SearchNotesResponse(
            notes=[
                chat_pb2.Note(
                    id=r["id"],
                    title=r["title"],
                    content=r["content"],
                    created_at=str(r["created_at"] or ""),
                )
                for r in rows
            ]
        )

    async def SearchNotesHybrid(self, request, context):
        try:
            rows = await asyncio.to_thread(db.search_notes_hybrid,
                current_user_id(),
                request.keyword,
                list(request.embedding),
                request.embedding_model,
                limit=request.limit or 20,
            )
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.SearchNotesResponse(
            notes=[
                chat_pb2.Note(
                    id=row["id"],
                    title=row["title"],
                    content=row["content"],
                    created_at=str(row["created_at"] or ""),
                )
                for row in rows
            ]
        )

    async def UpsertNoteEmbedding(self, request, context):
        try:
            indexed = await asyncio.to_thread(db.upsert_note_embedding,
                current_user_id(),
                request.note_id,
                list(request.embedding),
                request.embedding_model,
                request.content_hash,
            )
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.UpsertNoteEmbeddingResponse(indexed=indexed)

    async def ClearNotes(self, request, context):
        try:
            result = await asyncio.to_thread(db.clear_notes_idempotent,
                current_user_id(),
                request.idempotency_key,
            )
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.ClearNotesResponse(
            deleted_count=result["deleted_count"]
        )

    # ---------------------------------------------------------------- #
    # Memories
    # ---------------------------------------------------------------- #
    async def SaveMemory(self, request, context):
        await _require_text(context, request.title, request.content)
        try:
            result = await asyncio.to_thread(memory_store.save_memory_idempotent,
                current_user_id(),
                request.title,
                request.content,
                request.idempotency_key,
            )
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.SaveMemoryResponse(
            memory=chat_pb2.Memory(
                id=result["id"],
                title=result["title"],
                content=result["content"],
                created_at=str(result["created_at"] or ""),
            )
        )

    async def UpdateMemory(self, request, context):
        await _require_text(context, request.title, request.content)
        try:
            result = await asyncio.to_thread(memory_store.update_memory_idempotent,
                current_user_id(),
                request.memory_id,
                request.title,
                request.content,
                request.idempotency_key,
                _text_expected(request),
            )
        except db.StaleVersion as exc:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        if not result["found"]:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Memory not found.")
        return chat_pb2.UpdateMemoryResponse(
            memory=chat_pb2.Memory(
                id=result["id"],
                title=result["title"],
                content=result["content"],
                created_at=str(result["created_at"] or ""),
            )
        )

    async def DeleteMemory(self, request, context):
        return chat_pb2.DeleteMemoryResponse(
            success=await asyncio.to_thread(memory_store.delete_memory,
                current_user_id(), request.memory_id
            )
        )

    async def ListMemories(self, request, context):
        try:
            rows, total_count = await asyncio.to_thread(memory_store.list_memories,
                current_user_id(),
                limit=request.limit or 20,
                offset=request.offset,
            )
        except ValueError as exc:
            await _abort_invalid(context, exc)
        # this passes memory to memory_store.py    
        return chat_pb2.ListMemoriesResponse(
            memories=[
                chat_pb2.Memory(
                    id=row["id"],
                    title=row["title"],
                    content=row["content"],
                    created_at=str(row["created_at"] or ""),
                )
                for row in rows
            ],
            total_count=total_count,
        )

    async def SearchMemories(self, request, context):
        try:
            rows = await asyncio.to_thread(memory_store.search_memories,
                current_user_id(), request.keyword
            )
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.SearchMemoriesResponse(
            memories=[
                chat_pb2.Memory(
                    id=row["id"],
                    title=row["title"],
                    content=row["content"],
                    created_at=str(row["created_at"] or ""),
                )
                for row in rows
            ]
        )

    async def SearchMemoriesHybrid(self, request, context):
        try:
            rows = await asyncio.to_thread(memory_store.search_memories_hybrid,
                current_user_id(),
                request.keyword,
                list(request.embedding),
                request.embedding_model,
                limit=request.limit or 20,
            )
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.SearchMemoriesResponse(
            memories=[
                chat_pb2.Memory(
                    id=row["id"],
                    title=row["title"],
                    content=row["content"],
                    created_at=str(row["created_at"] or ""),
                )
                for row in rows
            ]
        )

    async def UpsertMemoryEmbedding(self, request, context):
        try:
            indexed = await asyncio.to_thread(memory_store.upsert_memory_embedding,
                current_user_id(),
                request.memory_id,
                list(request.embedding),
                request.embedding_model,
                request.content_hash,
            )
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.UpsertMemoryEmbeddingResponse(indexed=indexed)

    # ---------------------------------------------------------------- #
    # Tasks  (db.create_task / db.get_tasks / db.complete_task)
    # ---------------------------------------------------------------- #
    async def CreateTask(self, request, context):
        await _require_text(context, request.title)
        try:
            result = await asyncio.to_thread(db.create_task_idempotent,
                current_user_id(),
                request.title,
                request.due_at_local,
                request.idempotency_key,
            )
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.CreateTaskResponse(
            task=chat_pb2.Task(
                id=result["id"],
                title=result["title"],
                due_at_utc=result["due_at_utc"],
                timezone=result["timezone"],
                legacy_due_date=result["legacy_due_date"],
                completed=result["completed"],
                created_at=result["created_at"],
            )
        )

    async def UpdateTask(self, request, context):
        try:
            result = await asyncio.to_thread(db.edit_task_idempotent,
                current_user_id(),
                request.task_id,
                request.title or None,
                None if request.keep_deadline else request.due_at_local,
                request.idempotency_key,
                _task_expected(request),
            )
        except db.StaleVersion as exc:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        if not result.get("found"):
            await context.abort(grpc.StatusCode.NOT_FOUND, "Task not found.")
        return chat_pb2.UpdateTaskResponse(
            task=chat_pb2.Task(
                id=result["id"],
                title=result["title"],
                due_at_utc=result["due_at_utc"],
                timezone=result["timezone"],
                legacy_due_date=result["legacy_due_date"],
                completed=result["completed"],
                created_at=result["created_at"],
            )
        )

    async def ListTasks(self, request, context):
        rows = await asyncio.to_thread(db.get_tasks, current_user_id())
        return chat_pb2.ListTasksResponse(
            tasks=[
                chat_pb2.Task(
                    id=r["id"],
                    title=r["title"],
                    due_at_utc=r["due_at_utc"],
                    timezone=r["timezone"],
                    legacy_due_date=r["legacy_due_date"],
                    completed=bool(r["completed"]),
                    created_at=str(r["created_at"] or ""),
                )
                for r in rows
            ]
        )

    async def CompleteTask(self, request, context):
        try:
            result = await asyncio.to_thread(db.complete_task_idempotent,
                current_user_id(),
                request.task_id,
                request.idempotency_key,
            )
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.CompleteTaskResponse(success=result["success"])

    async def ReopenTask(self, request, context):
        try:
            result = await asyncio.to_thread(db.reopen_task_idempotent,
                current_user_id(),
                request.task_id,
                request.idempotency_key,
            )
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.ReopenTaskResponse(success=result["success"])

    async def DeleteTask(self, request, context):
        try:
            result = await asyncio.to_thread(db.delete_task_idempotent,
                current_user_id(),
                request.task_id,
                request.idempotency_key,
            )
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.DeleteTaskResponse(success=result["success"])

    async def ClearTasks(self, request, context):
        try:
            result = await asyncio.to_thread(db.clear_tasks_idempotent,
                current_user_id(),
                request.idempotency_key,
            )
        except db.IdempotencyConflict as exc:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except db.IdempotencyInProgress as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.ClearTasksResponse(deleted_count=result["deleted_count"])

    async def SavePushSubscription(self, request, context):
        if not request.endpoint or not request.p256dh or not request.auth:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "Push endpoint and keys are required.",
            )
        try:
            await asyncio.to_thread(db.save_push_subscription,
                current_user_id(),
                request.endpoint,
                request.p256dh,
                request.auth,
            )
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.SavePushSubscriptionResponse()

    async def DeletePushSubscription(self, request, context):
        # Deleting one that is already gone is fine (a retry, another tab), so
        # the answer carries nothing (chat.proto).
        await asyncio.to_thread(db.delete_push_subscription,
            current_user_id(), request.endpoint
        )
        return chat_pb2.DeletePushSubscriptionResponse()


def _conversation_with_messages(user_id: int, conversation_id: int):
    conversation = db.get_conversation(user_id, conversation_id)
    if conversation is None:
        return None, [], [], {}
    return (
        conversation,
        db.get_conversation_messages(user_id, conversation_id),
        db.list_stopped_drafts(user_id, conversation_id),
        db.list_reply_changes(user_id, conversation_id),
    )


def _conversation_message(row: dict) -> chat_pb2.Conversation:
    return chat_pb2.Conversation(
        conversation_id=row["id"],
        user_id=row["user_id"],
        title=row["title"],
        created_at=str(row["created_at"] or ""),
        updated_at=str(row["updated_at"] or ""),
    )


# Image uploads (up to MAX_IMAGE_BYTES) exceed gRPC's default 4 MiB limit.
GRPC_MAX_MESSAGE_BYTES = 8 * 1024 * 1024
GRPC_MESSAGE_OPTIONS = [
    ("grpc.max_receive_message_length", GRPC_MAX_MESSAGE_BYTES),
    ("grpc.max_send_message_length", GRPC_MAX_MESSAGE_BYTES),
]


def create_server(
    port: int = 50051,
    host: str | None = None,
    gemini_client=None,
    model: str | None = None,
    max_concurrent_streams: int = 40,
    gemini_aio=None,
) -> grpc.aio.Server:
    """An unstarted async server; the caller awaits ``server.start()``."""
    # Loopback by default (safe for local runs). In Docker the orchestrator is a
    # different container, so compose sets GRPC_BIND=0.0.0.0 and the port stays
    # on the private compose network (it is never published to the host).
    host = host or os.getenv("GRPC_BIND", "127.0.0.1")
    server = grpc.aio.server(
        interceptors=[InternalInterceptor(on_user=local_users.ensure)], options=GRPC_MESSAGE_OPTIONS
    )
    chat_pb2_grpc.add_ChatServiceServicer_to_server(
        ChatServicer(
            gemini_client=gemini_client,
            model=model,
            max_concurrent_streams=max_concurrent_streams,
            gemini_aio=gemini_aio,
        ),
        server,
    )
    server.add_insecure_port(f"{host}:{port}")
    return server
