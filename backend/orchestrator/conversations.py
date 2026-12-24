"""HTTP endpoints for the signed-in user's conversations."""

import asyncio
import json
import logging

import grpc
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.generated import chat_pb2, records_pb2
from backend.orchestrator import clear_cards, record_proposals, records
from backend.orchestrator.auth import SESSION_COOKIE
from backend.orchestrator.grpc_session import SessionStub
from backend.orchestrator.rpc_log import log_rpc_failure

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


class CreateConversationBody(BaseModel):
    title: str = Field(default="New chat", max_length=120)


MIN_SEARCH_LENGTH = 4  # matches db.MIN_TITLE_SEARCH_LENGTH


class SearchConversationsBody(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    limit: int = Field(default=20, ge=1, le=50)


def _session_stub(request: Request) -> SessionStub:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Not logged in.")
    return SessionStub(request.app.state, token)


async def _call(request: Request, method: str, message):
    stub = _session_stub(request)
    try:
        return await getattr(stub, method)(message)
    except grpc.aio.AioRpcError as exc:
        log_rpc_failure(method, exc)
        status = {
            grpc.StatusCode.INVALID_ARGUMENT: 400,
            grpc.StatusCode.UNAUTHENTICATED: 401,
            grpc.StatusCode.NOT_FOUND: 404,
        }.get(exc.code(), 503)
        detail = exc.details() if status != 503 else "Service temporarily unavailable."
        raise HTTPException(status_code=status, detail=detail) from exc


def _conversation_json(conversation) -> dict:
    return {
        "conversation_id": conversation.conversation_id,
        "title": conversation.title,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
    }



def _change_cards(message_id: int, entries: list) -> list[dict]:
    """A message's stored cards; an entry that is not a {tool, result} is skipped."""
    cards = []
    for card in entries:
        if not (
            isinstance(card, dict)
            and isinstance(card.get("tool"), str)
            and isinstance(card.get("result"), dict)
        ):
            log.warning("Skipped a change card of message %s: %s",
                        message_id, type(card).__name__)
            continue
        cards.append({"tool": card["tool"], "result": card["result"]})
    return cards


async def _reply_changes(request: Request, conversation_id: int) -> dict[int, list]:
    """The conversation's lasting Undo cards from records, by message id. If
    records cannot answer, the conversation still loads, without them."""
    try:
        found = await records.call(request, "ListReplyChanges",
                                   records_pb2.ConversationRef(conversation_id=conversation_id))
        cards = json.loads(found.cards_json or "{}")
        return {int(message_id): entries for message_id, entries in cards.items()
                if isinstance(entries, list)}
    except HTTPException as exc:
        if exc.status_code < 500:
            raise
    except ValueError as exc:
        log.warning("Could not read the reply cards: %s", type(exc).__name__)
    return {}


# A slow read leaves its cards out; the browser then asks for them on their own.
_CARDS_TIMEOUT_SECONDS = 2


async def _waiting_cards(read) -> dict | None:
    """The cards one of the card routes lists; None if it fails or is slow, so
    the conversation still loads."""
    try:
        return await asyncio.wait_for(read, _CARDS_TIMEOUT_SECONDS)
    except Exception as exc:
        log.warning("Could not read the waiting cards: %s", type(exc).__name__)
        return None


@router.get("")
async def list_conversations(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    result = await _call(
        request,
        "ListConversations",
        chat_pb2.ListConversationsRequest(
            limit=limit,
            offset=offset,
        ),
    )

    return {
        "conversations": [
            _conversation_json(row)
            for row in result.conversations
        ],
        "pagination": {
            "limit": limit,
            "offset": offset,
            "total_count": result.total_count,
        },
    }


@router.post("", status_code=201)
async def create_conversation(body: CreateConversationBody, request: Request):
    result = await _call(
        request,
        "CreateConversation",
        chat_pb2.CreateConversationRequest(title=body.title),
    )
    return {"conversation": _conversation_json(result.conversation)}


@router.post("/search")
async def search_conversations(body: SearchConversationsBody, request: Request):
    query = body.query.strip()
    if len(query) < MIN_SEARCH_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"Search needs at least {MIN_SEARCH_LENGTH} characters.",
        )

    result = await _call(
        request,
        "SearchConversations",
        chat_pb2.SearchConversationsRequest(keyword=query, limit=body.limit),
    )
    return {
        "results": [
            {
                "conversation_id": row.conversation_id,
                "title": row.title,
                "excerpt": row.excerpt,
                "updated_at": row.updated_at,
                "score": row.score,
                "message_start_id": row.message_start_id,
                "message_end_id": row.message_end_id,
            }
            for row in result.results
        ]
    }


@router.get("/{conversation_id}")
async def get_conversation(conversation_id: int, request: Request):
    if conversation_id < 1:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    result = await _call(
        request,
        "GetConversation",
        chat_pb2.GetConversationRequest(conversation_id=conversation_id),
    )
    # Read after the messages: a card never comes without the reply that made it.
    cards, proposals, deletes = await asyncio.gather(
        _reply_changes(request, conversation_id),
        _waiting_cards(record_proposals.list_proposals(request, conversation_id)),
        _waiting_cards(clear_cards.list_cards(request, conversation_id)),
    )
    return {
        "conversation": _conversation_json(result.conversation),
        "messages": [
            {
                "message_id": message.message_id,
                "conversation_id": message.conversation_id,
                "role": message.role,
                "content": message.content,
                "created_at": message.created_at,
                "attachments": [
                    {
                        "id": info.id,
                        "mime": info.mime,
                        "filename": info.filename,
                        "size_bytes": info.size_bytes,
                        "pages": info.pages,
                    }
                    for info in message.attachments
                ],
                "change_cards": _change_cards(message.message_id,
                                              cards.get(message.message_id, [])),
            }
            for message in result.messages
        ],
        "drafts": [
            {
                "draft_id": draft.draft_id,
                "mode": draft.mode,
                "target_message_id": draft.target_message_id,
                "prompt": draft.prompt,
                "content": draft.content,
                "created_at": draft.created_at,
            }
            for draft in result.drafts
        ],
        "record_proposals": proposals,
        "clear_cards": deletes["cards"] if deletes else None,
    }


@router.delete("/{conversation_id}")
async def delete_conversation(conversation_id: int, request: Request):
    if conversation_id < 1:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    await _call(
        request,
        "DeleteConversation",
        chat_pb2.DeleteConversationRequest(conversation_id=conversation_id),
    )
    try:  # its lasting cards go too (records keeps them next to the items)
        await records.call(request, "DropReplyChanges", records_pb2.DropReplyChangesRequest(
            conversation_id=conversation_id, all=True))
    except HTTPException as exc:
        log.warning("Could not drop the deleted conversation's cards: %s", exc.status_code)
    return {"ok": True}


@router.delete("/{conversation_id}/drafts/{draft_id}")
async def delete_draft(conversation_id: int, draft_id: int, request: Request):
    if conversation_id < 1 or draft_id < 1:
        raise HTTPException(status_code=404, detail="Draft not found.")
    await _call(
        request,
        "DeleteStoppedDraft",
        chat_pb2.DeleteStoppedDraftRequest(
            conversation_id=conversation_id, draft_id=draft_id
        ),
    )
    return {"ok": True}
