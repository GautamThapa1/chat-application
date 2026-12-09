"""HTTP API for delete cards: the user's "Delete all" or "Delete" is the confirmation."""

from typing import Literal

from fastapi import APIRouter, Path, Query, Request

from backend.generated import chat_pb2
from backend.orchestrator.trackers import _call

router = APIRouter(prefix="/api", tags=["clear-cards"])

Action = Literal["clear_notes", "clear_tasks", "clear_trackers", "clear_memories", "clear_journal",
                 "delete_note", "delete_task", "delete_memory"]
# A single delete's card is picked by its item id; delete-alls ignore it.
Scope = Query(default="", max_length=20, pattern=r"^\d*$")


@router.get("/conversations/{conversation_id}/clear-cards")
async def list_cards(request: Request, conversation_id: int = Path(gt=0)):
    result = await _call(request, "ListClearCards",
                         chat_pb2.ListClearCardsRequest(conversation_id=conversation_id))
    return {"cards": [{"action": c.action, "scope": c.scope, "count": c.count,
                       **({"title": c.title} if c.action.startswith("delete_") else {})}
                      for c in result.cards]}


@router.post("/conversations/{conversation_id}/clear-cards/{action}/confirm")
async def confirm(request: Request, action: Action, conversation_id: int = Path(gt=0),
                  scope: str = Scope):
    done = await _call(request, "ConfirmClearCard", chat_pb2.ClearCardRequest(
        conversation_id=conversation_id, action=action, scope=scope))
    return {"action": done.action, "scope": done.scope, "deleted_count": done.deleted_count}


@router.delete("/conversations/{conversation_id}/clear-cards/{action}")
async def dismiss(request: Request, action: Action, conversation_id: int = Path(gt=0),
                  scope: str = Scope):
    await _call(request, "DismissClearCard", chat_pb2.ClearCardRequest(
        conversation_id=conversation_id, action=action, scope=scope))
    return {"ok": True}
