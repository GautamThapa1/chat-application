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

from backend.generated import chat_pb2, chat_pb2_grpc
from backend.service import db, memory_store
from backend.service.gemini import runner as gemini_chat
from backend.service.auth_interceptor import AuthInterceptor, current_user_id
from backend.service.turn_control import TurnControl, TurnStopped

logger = logging.getLogger(__name__)


class _ConversationMessageNotFound(LookupError):
    pass


_CHAT_STREAM_ERROR_MESSAGE = "Something went wrong. Please try again."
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


async def _abort_invalid(context, exc: ValueError) -> None:
    """Reject bad input, showing only messages written for the user."""
    if isinstance(exc, db.InvalidInput):
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
    logger.warning("Rejected a request: %s", exc)
    await context.abort(grpc.StatusCode.INVALID_ARGUMENT, _INVALID_REQUEST_MESSAGE)


async def _require_text(context, *values: str) -> None:
    if not all(value.strip() for value in values):
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Text cannot be blank.")


def _prepare_turn(request, user_id: int, mode: str):
    """Everything a turn reads before generation, in one thread hop.

    Returns (revision, message, history, replace_assistant_id, anchor).
    """
    # Taken before the history is read, so a change in between makes a
    # stopped draft stale rather than wrongly current.
    revision = (
        "" if mode == "message"
        else db.conversation_revision(user_id, request.conversation_id)
    )
    message, history, replace_assistant_id = _load_history_for_mode(
        request, user_id, mode
    )
    anchor = db.turn_anchor(
        user_id,
        request.conversation_id,
        request.message_id if mode == "edit" else None,
    )
    return revision, message, history, replace_assistant_id, anchor


def _save_turn(request, user_id: int, mode: str, message: str, full_text: str,
               replace_assistant_id: int | None) -> None:
    """Commit a finished reply (one complete sync unit, run in a thread)."""
    if mode == "edit":
        if not db.replace_edited_turn(
            user_id,
            request.conversation_id,
            request.message_id,
            message,
            full_text,
            request.request_id,
        ):
            raise ValueError("Could not save the edited message.")
    elif replace_assistant_id is not None:
        replaced = db.replace_assistant_response(
            user_id,
            request.conversation_id,
            replace_assistant_id,
            full_text,
            request.request_id,
        )
        if not replaced:
            raise ValueError("Could not replace the assistant response.")
    else:
        db.save_conversation(
            user_id,
            request.conversation_id,
            message,
            full_text,
            request.request_id,
        )


def _load_history_for_mode(
    request,
    user_id: int,
    mode: str,
) -> tuple[str, list[dict[str, str]], int | None]:
    if db.get_conversation(user_id, request.conversation_id) is None:
        raise db.ConversationNotFound

    if mode == "edit":
        # Nothing is written until the new reply is complete.
        message = request.message.strip()
        if not message:
            raise db.InvalidInput("Message content must not be empty.")
        success, history = db.get_edit_context(
            user_id,
            request.conversation_id,
            request.message_id,
        )
        if not success:
            raise _ConversationMessageNotFound("Message not found.")
        return message, history, None

    if mode == "regenerate":
        success, message, history = db.get_regeneration_context(
            user_id,
            request.conversation_id,
            request.assistant_message_id,
        )
        if not success:
            raise _ConversationMessageNotFound("Message not found.")
        return message, history, request.assistant_message_id

    history = [
        {"role": row["role"], "content": row["content"]}
        for row in db.get_conversation_messages(user_id, request.conversation_id)
    ]
    return request.message, history, None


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

        logger.info("StreamMessage started")

        try:
            revision, message, history, replace_assistant_id, anchor = (
                await asyncio.to_thread(_prepare_turn, request, user_id, mode)
            )
        except db.ConversationNotFound:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
        except _ConversationMessageNotFound as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        except Exception:
            logging.exception("StreamMessage failed before generation")
            yield chat_pb2.ChatEvent(
                request_id=request.request_id,
                error=chat_pb2.ChatError(message=_CHAT_STREAM_ERROR_MESSAGE),
            )
            return

        chunks = []
        offset = 0
        tool_result_index = 0
        try:
            yield chat_pb2.ChatEvent(
                request_id=request.request_id,
                started=chat_pb2.Started(revision=revision),
            )
            if cancelled.is_set():
                return  # Stop: end quietly, nothing saved
            time_context = await asyncio.to_thread(_time_context, user_id)
            turn = gemini_chat.run_turn_async(
                message,
                self._gemini_client,
                self._gemini_aio,
                self._model,
                history,
                user_id,
                request.request_id,
                control=TurnControl(
                    allow_writes=mode != "regenerate",
                    can_confirm=mode == "message",
                    conversation_id=request.conversation_id,
                    turn_anchor=anchor,
                    cancelled=cancelled,
                    deadline=time.monotonic() + TURN_TIMEOUT_SECONDS,
                    time_context=time_context,
                ),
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
                        return  # Stop: end quietly, nothing saved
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
                return

            full_text = "".join(chunks)
            if not full_text:
                raise ValueError("Gemini returned an empty response.")

            # Shielded: a cancel during the save must not leave half a turn,
            # so a started save always runs to its commit (or failure).
            save = asyncio.ensure_future(asyncio.to_thread(
                _save_turn, request, user_id, mode, message, full_text,
                replace_assistant_id,
            ))
            try:
                await asyncio.shield(save)
            except asyncio.CancelledError:
                await asyncio.wait({save})
                raise

            yield chat_pb2.ChatEvent(
                request_id=request.request_id,
                completed=chat_pb2.Completed(full_text=full_text),
            )
        except db.ReplyStopped:
            return  # Stop saved this reply as a draft; the caller is gone
        except asyncio.CancelledError:
            # The client cancelled (Stop): gRPC cancelled this task, which
            # aborts the in-flight Gemini read. Nothing is saved here; the
            # orchestrator saves a stopped reply itself. Tool code in threads
            # sees the flag, so no new model or tool call starts.
            cancelled.set()
            logger.info("StreamMessage cancelled")
            raise
        except TurnStopped:
            # Stop seen by the agent: end quietly with nothing saved. The
            # orchestrator saves a stopped reply (SaveConversation or
            # SaveStoppedDraft) before it tells the browser.
            cancelled.set()
            return
        except Exception:
            logging.exception("StreamMessage failed")
            yield chat_pb2.ChatEvent(
                request_id=request.request_id,
                error=chat_pb2.ChatError(message=_CHAT_STREAM_ERROR_MESSAGE),
            )

    # ---------------------------------------------------------------- #
    # Auth
    # ---------------------------------------------------------------- #
    async def Register(self, request, context):
        try:
            user_id = await asyncio.to_thread(db.register_user, request.username, request.password)
        except db.UsernameTaken as exc:  # must come first: it is a ValueError too
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.RegisterResponse(user_id=user_id)

    async def Login(self, request, context):
        user_id, token = await asyncio.to_thread(
            _login, request.username, request.password
        )
        if user_id is None:
            await context.abort(
                grpc.StatusCode.UNAUTHENTICATED, "Invalid username or password."
            )
        return chat_pb2.LoginResponse(session_token=token, user_id=user_id)

    async def Logout(self, request, context):
        await asyncio.to_thread(db.delete_session, request.session_token)
        return chat_pb2.LogoutResponse()

    async def ValidateSession(self, request, context):
        identity = await asyncio.to_thread(
            db.get_session_identity, request.session_token
        )
        user_id, username = identity or (0, "")
        return chat_pb2.ValidateSessionResponse(
            valid=identity is not None,
            user_id=user_id,
            username=username,
        )

    async def SaveConversation(self, request, context):
        await _require_text(context, request.user_content, request.assistant_content)
        try:
            outcome = await asyncio.to_thread(db.save_conversation,
                current_user_id(),
                request.conversation_id,
                request.user_content,
                request.assistant_content,
                request.request_id,
            )
        except db.ConversationNotFound:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Conversation not found.")
        return chat_pb2.SaveConversationResponse(success=True, outcome=outcome)

    async def SaveStoppedDraft(self, request, context):
        if request.mode not in {"edit", "regenerate"}:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid message mode.")
        if request.target_message_id < 1:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "target_message_id must be a positive integer.",
            )
        await _require_text(context, request.content, request.request_id, request.revision)
        if request.mode == "edit":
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

    async def DeleteStoppedDraft(self, request, context):
        if not await asyncio.to_thread(db.delete_stopped_draft,
            current_user_id(), request.conversation_id, request.draft_id
        ):
            await context.abort(grpc.StatusCode.NOT_FOUND, "Draft not found.")
        return chat_pb2.DeleteStoppedDraftResponse(success=True)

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
        conversation, messages, drafts = await asyncio.to_thread(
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
            )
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
            )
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
            result = await asyncio.to_thread(db.update_task_deadline_idempotent,
                current_user_id(),
                request.task_id,
                request.due_at_local,
                request.idempotency_key,
            )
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

    async def SetUserTimezone(self, request, context):
        try:
            if not await asyncio.to_thread(db.set_user_timezone, current_user_id(), request.timezone):
                await context.abort(grpc.StatusCode.NOT_FOUND, "User not found.")
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return chat_pb2.SetUserTimezoneResponse()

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
        success = await asyncio.to_thread(db.delete_push_subscription,
            current_user_id(), request.endpoint
        )
        return chat_pb2.DeletePushSubscriptionResponse(success=success)


def _login(username: str, password: str) -> tuple[int | None, str | None]:
    user_id = db.authenticate(username, password)
    if user_id is None:
        return None, None
    return user_id, db.create_session(user_id)


def _conversation_with_messages(user_id: int, conversation_id: int):
    conversation = db.get_conversation(user_id, conversation_id)
    if conversation is None:
        return None, [], []
    return (
        conversation,
        db.get_conversation_messages(user_id, conversation_id),
        db.list_stopped_drafts(user_id, conversation_id),
    )


def _conversation_message(row: dict) -> chat_pb2.Conversation:
    return chat_pb2.Conversation(
        conversation_id=row["id"],
        user_id=row["user_id"],
        title=row["title"],
        created_at=str(row["created_at"] or ""),
        updated_at=str(row["updated_at"] or ""),
    )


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
    server = grpc.aio.server(interceptors=[AuthInterceptor()])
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
