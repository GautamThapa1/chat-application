"""HTTP API for the journal and tracker cards under replies.

A card is a record proposal waiting in the conversation's parked agent state.
Save and Dismiss are the user's own action over an authenticated route the
model cannot reach; a refused answer (409) leaves the card pending unless its
message says it is no longer pending or expired."""

from typing import Literal

from fastapi import APIRouter, HTTPException, Path, Request
from pydantic import BaseModel, Field

from backend.generated import chat_pb2
from backend.orchestrator import journal, trackers

router = APIRouter(prefix="/api", tags=["record-proposals"])


class Answer(BaseModel):
    decision: Literal["save", "dismiss"]
    journal_edits: journal.Fields | None = None
    tracker_edits: trackers.Fields | None = None


def _book_card(proposal) -> dict:
    book = proposal.book
    return {"proposal_id": proposal.proposal_id, "action": proposal.action,
            "title": book.title, "author": book.author, "finished_on": book.finished_on,
            "rating": book.rating}


def _card(proposal) -> dict:
    if proposal.type == "journal":
        fields, before, id_name = journal._fields, "journal_before", "entry_id"
        values = proposal.journal
    else:
        fields, before, id_name = trackers._fields, "tracker_before", "record_id"
        values = proposal.tracker
    return {
        "proposal_id": proposal.proposal_id, "action": proposal.action,
        id_name: proposal.record_id, **fields(values),
        "before": fields(getattr(proposal, before)) if proposal.HasField(before) else None,
        "unchanged": proposal.unchanged,
    }


@router.get("/conversations/{conversation_id}/record-proposals")
async def list_proposals(request: Request, conversation_id: int = Path(gt=0)):
    result = await journal._call(
        request, "ListRecordProposals",
        chat_pb2.ListRecordProposalsRequest(conversation_id=conversation_id))
    return {
        "journal": [_card(p) for p in result.proposals if p.type == "journal"],
        "trackers": [_card(p) for p in result.proposals if p.type == "tracker"],
        "books": [_book_card(p) for p in result.proposals if p.type == "book"],
    }


@router.post("/conversations/{conversation_id}/record-proposals/{proposal_id}")
async def answer(
    body: Answer,
    request: Request,
    conversation_id: int = Path(gt=0),
    proposal_id: str = Path(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
):
    message = chat_pb2.ResolveRecordProposalRequest(
        conversation_id=conversation_id, proposal_id=proposal_id, decision=body.decision)
    if body.journal_edits is not None:
        message.journal_edits.CopyFrom(chat_pb2.JournalFields(**body.journal_edits.model_dump()))
    elif body.tracker_edits is not None:
        message.tracker_edits.CopyFrom(trackers._message_fields(body.tracker_edits))
    done = await journal._call(request, "ResolveRecordProposal", message)
    if done.status == "refused":
        raise HTTPException(status_code=409, detail=done.message)
    return {"status": done.status, "action": done.action, "record_id": done.record_id}
