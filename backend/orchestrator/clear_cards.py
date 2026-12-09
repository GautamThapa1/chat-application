"""HTTP API for delete-all cards: the user's "Delete all" is the confirmation."""

from typing import Literal

from fastapi import APIRouter, Path, Request

from backend.generated import chat_pb2
from backend.orchestrator.trackers import _call

router = APIRouter(prefix="/api", tags=["clear-cards"])

Action = Literal["clear_notes", "clear_tasks", "clear_trackers", "clear_memories", "clear_journal"]


@router.get("/conversations/{conversation_id}/clear-cards")
async def list_cards(request: Request, conversation_id: int = Path(gt=0)):
    result = await _call(request, "ListClearCards",
                         chat_pb2.ListClearCardsRequest(conversation_id=conversation_id))
    return {"cards": [{"action": c.action, "scope": c.scope, "count": c.count}
                      for c in result.cards]}


@router.post("/conversations/{conversation_id}/clear-cards/{action}/confirm")
async def confirm(request: Request, action: Action, conversation_id: int = Path(gt=0)):
    done = await _call(request, "ConfirmClearCard", chat_pb2.ClearCardRequest(
        conversation_id=conversation_id, action=action))
    return {"action": done.action, "scope": done.scope, "deleted_count": done.deleted_count}


@router.delete("/conversations/{conversation_id}/clear-cards/{action}")
async def dismiss(request: Request, action: Action, conversation_id: int = Path(gt=0)):
    await _call(request, "DismissClearCard", chat_pb2.ClearCardRequest(
        conversation_id=conversation_id, action=action))
    return {"ok": True}
