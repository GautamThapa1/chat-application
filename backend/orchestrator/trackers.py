"""HTTP API for the tracker record cards."""

import grpc
from fastapi import APIRouter, HTTPException, Path, Request
from pydantic import BaseModel, Field

from backend.generated import chat_pb2
from backend.orchestrator.auth import SESSION_COOKIE
from backend.orchestrator.grpc_session import SessionStub

router = APIRouter(prefix="/api", tags=["trackers"])


class Amount(BaseModel):
    unit: str = Field(min_length=1, max_length=10)
    amount: float = Field(gt=0, le=1_000_000_000)


class Fields(BaseModel):
    category: str = Field(min_length=1, max_length=20)
    event_date: str = Field(min_length=10, max_length=10)
    note: str = Field(default="", max_length=200)
    amounts: list[Amount] = Field(min_length=1, max_length=3)


class Confirmation(BaseModel):
    edits: Fields | None = None


async def _call(request: Request, method: str, message):
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Not logged in.")
    stub = SessionStub(request.app.state.grpc_stub, token)
    try:
        return await getattr(stub, method)(message)
    except grpc.aio.AioRpcError as exc:
        status = {
            grpc.StatusCode.INVALID_ARGUMENT: 400,
            grpc.StatusCode.UNAUTHENTICATED: 401,
            grpc.StatusCode.NOT_FOUND: 404,
        }.get(exc.code(), 503)
        detail = exc.details() if status != 503 else "Service temporarily unavailable."
        raise HTTPException(status_code=status, detail=detail) from exc


def _fields(fields) -> dict:
    return {
        "category": fields.category, "event_date": fields.event_date, "note": fields.note,
        "amounts": [{"unit": a.unit, "amount": a.amount} for a in fields.amounts],
    }


@router.get("/conversations/{conversation_id}/tracker-drafts")
async def list_drafts(request: Request, conversation_id: int = Path(gt=0)):
    result = await _call(
        request, "ListTrackerDrafts",
        chat_pb2.ListTrackerDraftsRequest(conversation_id=conversation_id))
    return {"drafts": [
        {
            "draft_id": draft.draft_id, "action": draft.action,
            "record_id": draft.record_id, **_fields(draft.fields),
            "before": _fields(draft.before) if draft.HasField("before") else None,
        }
        for draft in result.drafts
    ]}


@router.post("/tracker-drafts/{draft_id}/confirm")
async def confirm(body: Confirmation, request: Request, draft_id: int = Path(gt=0)):
    message = chat_pb2.ConfirmTrackerDraftRequest(draft_id=draft_id)
    if body.edits is not None:
        edits = body.edits
        message.edits.CopyFrom(chat_pb2.TrackerFields(
            category=edits.category, event_date=edits.event_date, note=edits.note,
            amounts=[chat_pb2.TrackerAmount(unit=a.unit, amount=a.amount)
                     for a in edits.amounts]))
    done = await _call(request, "ConfirmTrackerDraft", message)
    return {"action": done.action, "record_id": done.record_id}


@router.delete("/tracker-drafts/{draft_id}")
async def dismiss(request: Request, draft_id: int = Path(gt=0)):
    await _call(
        request, "DismissTrackerDraft",
        chat_pb2.DismissTrackerDraftRequest(draft_id=draft_id))
    return {"ok": True}
