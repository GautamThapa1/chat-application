"""HTTP API for delete cards: the user's "Delete all" or "Delete" is the confirmation.

Chat keeps every card. Notes, memories and tasks live in records (plan 2b), so
for those the web app runs the delete itself: chat names the card's stable key
without using it up (ClaimClearCard), records deletes under the key
`clear:<key>` (a retry gets the first answer, so it deletes once), then chat
uses the card up (FinishClearCard) and forgets graph states that may quote
what was deleted (ForgetUnparked). Journal and tracker cards still run in chat.
"""

import json
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Path, Query, Request

from backend.generated import chat_pb2, records_pb2
from backend.orchestrator import records
from backend.orchestrator.trackers import _call

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["clear-cards"])

Action = Literal["clear_notes", "clear_tasks", "clear_trackers", "clear_memories", "clear_journal",
                 "delete_note", "delete_task", "delete_memory"]
# A single delete's card is picked by its item id; delete-alls ignore it.
Scope = Query(default="", max_length=20, pattern=r"^\d*$")


_KIND = {"clear_notes": "note", "clear_memories": "memory", "delete_note": "note",
         "delete_memory": "memory"}
ITEM_ACTIONS = frozenset({*_KIND, "clear_tasks", "delete_task"})


async def _item_card(request: Request, who, card) -> dict | None:
    """A note, memory or task card with its count and title from records; a
    single delete whose item is gone is dropped (None)."""
    if card.action == "clear_tasks":
        found = await records.call(request, "ListTasks", records_pb2.Empty(), who)
        return {"action": card.action, "scope": card.scope,
                "count": len(json.loads(found.tasks_json))}
    if card.action.startswith("clear_"):
        page = await records.call(request, "ListItems", records_pb2.ListItemsRequest(
            kind=_KIND[card.action], limit=1), who)
        return {"action": card.action, "scope": card.scope, "count": page.total_count}
    try:
        if card.action == "delete_task":
            item = json.loads((await records.call(request, "GetTask", records_pb2.TaskRef(
                id=int(card.scope)), who)).task_json)
        else:
            item = json.loads((await records.call(request, "GetItem", records_pb2.ItemRef(
                kind=_KIND[card.action], id=int(card.scope)), who)).item_json)
    except HTTPException as exc:
        if exc.status_code == 404:
            return None
        raise
    return {"action": card.action, "scope": card.scope, "count": 1, "title": item["title"]}


@router.get("/conversations/{conversation_id}/clear-cards")
async def list_cards(request: Request, conversation_id: int = Path(gt=0)):
    result = await _call(request, "ListClearCards", chat_pb2.ListClearCardsRequest(
        conversation_id=conversation_id, items_unread=True))
    who = None
    cards = []
    for card in result.cards:
        if card.action in ITEM_ACTIONS:
            who = who or await records.identity(request)
            found = await _item_card(request, who, card)
            if found is not None:
                cards.append(found)
        else:
            cards.append({"action": card.action, "scope": card.scope, "count": card.count,
                          **({"title": card.title} if card.action.startswith("delete_")
                             else {})})
    return {"cards": cards}


async def _delete_in_records(request: Request, who, action: str, scope: str,
                             key: str) -> int:
    if action == "clear_tasks":
        return (await records.call(request, "ClearTasks", records_pb2.ClearTasksRequest(
            key=key), who)).count
    if action.startswith("clear_"):
        return (await records.call(request, "ClearItems", records_pb2.ClearItemsRequest(
            kind=_KIND[action], key=key), who)).count
    if action == "delete_task":
        done = await records.call(request, "DeleteTask", records_pb2.TaskWrite(
            id=int(scope), key=key), who)
    else:
        done = await records.call(request, "DeleteItem", records_pb2.DeleteItemRequest(
            kind=_KIND[action], id=int(scope), key=key), who)
    return 1 if done.success else 0


@router.post("/conversations/{conversation_id}/clear-cards/{action}/confirm")
async def confirm(request: Request, action: Action, conversation_id: int = Path(gt=0),
                  scope: str = Scope):
    card = chat_pb2.ClearCardRequest(conversation_id=conversation_id, action=action,
                                     scope=scope)
    if action not in ITEM_ACTIONS:
        done = await _call(request, "ConfirmClearCard", card)
        return {"action": done.action, "scope": done.scope,
                "deleted_count": done.deleted_count}
    who = await records.identity(request)
    claimed = await _call(request, "ClaimClearCard", card)
    if action.startswith("delete_") and not claimed.scope.isdigit():
        raise HTTPException(status_code=404, detail="Not found.")
    deleted = await _delete_in_records(request, who, action, claimed.scope,
                                       f"clear:{claimed.key}")
    await _call(request, "FinishClearCard", card)
    await records.forget_unparked(request, who)
    logger.info("Delete card confirmed action=%s deleted=%d user_id=%d",
                action, deleted, who.user_id)
    return {"action": action, "scope": claimed.scope if action.startswith("delete_") else "",
            "deleted_count": deleted}


@router.delete("/conversations/{conversation_id}/clear-cards/{action}")
async def dismiss(request: Request, action: Action, conversation_id: int = Path(gt=0),
                  scope: str = Scope):
    await _call(request, "DismissClearCard", chat_pb2.ClearCardRequest(
        conversation_id=conversation_id, action=action, scope=scope))
    return {"ok": True}
