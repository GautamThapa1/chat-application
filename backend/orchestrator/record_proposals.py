"""HTTP API for the journal, tracker and book cards under replies.

A card is a record proposal waiting in the conversation's parked agent state.
Save and Dismiss are the user's own action over an authenticated route the
model cannot reach; a refused answer (409) leaves the card pending unless its
message says it is no longer pending or expired. Answered here, in the web app
(plan 2b): ``proposals`` resumes the graph under the thread's lock."""

from typing import Literal

import grpc
from fastapi import APIRouter, HTTPException, Path, Request
from pydantic import BaseModel

from backend.llm import ports
from backend.llm.tracker_units import to_x100
from backend.orchestrator import books, journal, proposals, records, trackers
from backend.orchestrator.rpc_log import log_rpc_failure

router = APIRouter(prefix="/api", tags=["record-proposals"])

_UNAVAILABLE = "Service temporarily unavailable."


def _refused(exc: grpc.RpcError) -> HTTPException:
    """The chat service's refusal: the chat is missing or another user's, or it is down."""
    log_rpc_failure("record cards", exc)
    if exc.code() == grpc.StatusCode.NOT_FOUND:
        return HTTPException(status_code=404, detail="Conversation not found.")
    return HTTPException(status_code=503, detail=_UNAVAILABLE)


class Answer(BaseModel):
    decision: Literal["save", "dismiss"]
    journal_edits: journal.Fields | None = None
    tracker_edits: trackers.Fields | None = None
    book_edits: books.BookFields | None = None


def _journal_values(values: dict) -> dict:
    return {name: (list(values[name]) if name == "tags" else values[name])
            for name in ("title", "content", "event_date", "category", "tags")}


def _tracker_values(values: dict) -> dict:
    return {"category": values["category"], "event_date": values["event_date"],
            "note": values["note"],
            "amounts": [{"unit": a["unit"], "amount": a["amount_x100"] / 100}
                        for a in values["amounts"]]}


def _card(card: dict) -> dict:
    if card["type"] == "book":
        fields = card["fields"]
        return {"proposal_id": card["proposal_id"], "action": card["action"],
                "record_id": card["record_id"] or 0,
                "title": fields["title"], "author": fields["author"],
                "finished_on": fields["finished_on"], "rating": fields["rating"],
                "before": card.get("before")}
    journal_type = card["type"] == "journal"
    values = _journal_values if journal_type else _tracker_values
    return {
        "proposal_id": card["proposal_id"], "action": card["action"],
        "entry_id" if journal_type else "record_id": card["record_id"] or 0,
        **values(card["fields"]),
        "before": values(card["before"]) if card.get("before") else None,
        "unchanged": card["unchanged"],
    }


@router.get("/conversations/{conversation_id}/record-proposals")
async def list_proposals(request: Request, conversation_id: int = Path(gt=0)):
    who = await records.identity(request)
    try:
        cards = await proposals.list_pending(who, conversation_id)
    except ports.RecordsUnavailable:
        raise HTTPException(status_code=503, detail=_UNAVAILABLE) from None
    except grpc.RpcError as exc:
        raise _refused(exc) from None
    return {
        "journal": [_card(c) for c in cards if c["type"] == "journal"],
        "trackers": [_card(c) for c in cards if c["type"] == "tracker"],
        "books": [_card(c) for c in cards if c["type"] == "book"],
    }


@router.post("/conversations/{conversation_id}/record-proposals/{proposal_id}")
async def answer(
    body: Answer,
    request: Request,
    conversation_id: int = Path(gt=0),
    proposal_id: str = Path(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
):
    who = await records.identity(request)
    edits = None
    try:
        if body.journal_edits is not None:
            edits = body.journal_edits.model_dump()
        elif body.tracker_edits is not None:
            fields = body.tracker_edits
            edits = {"category": fields.category, "event_date": fields.event_date,
                     "note": fields.note,
                     "amounts": [{"unit": a.unit, "amount_x100": to_x100(a.amount)}
                                 for a in fields.amounts]}
        elif body.book_edits is not None:
            edits = body.book_edits.model_dump()
        done = await proposals.resolve(who, conversation_id, proposal_id, body.decision, edits)
    except ports.InvalidInput as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except grpc.RpcError as exc:
        raise _refused(exc) from None
    if done["status"] == "refused":
        raise HTTPException(status_code=409, detail=done["message"])
    record = done["record"] or {}
    return {"status": done["status"], "action": record.get("action", ""),
            "record_id": record.get("entry_id") or record.get("record_id") or 0}
