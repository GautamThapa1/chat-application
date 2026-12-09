"""HTTP API for the tracker record cards and the sidebar's record list.

Editing or deleting a record here is the user's own action over an
authenticated route the model cannot reach."""

import grpc
from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from backend.generated import chat_pb2
from backend.orchestrator.auth import SESSION_COOKIE
from backend.orchestrator.grpc_session import SessionStub
from backend.orchestrator.rpc_log import log_rpc_failure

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


class RecordEdit(BaseModel):
    fields: Fields
    version: str = Field(min_length=1, max_length=200)


async def _call(request: Request, method: str, message):
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Not logged in.")
    stub = SessionStub(request.app.state.grpc_stub, token)
    try:
        return await getattr(stub, method)(message)
    except grpc.aio.AioRpcError as exc:
        log_rpc_failure(method, exc)
        status = {
            grpc.StatusCode.INVALID_ARGUMENT: 400,
            grpc.StatusCode.UNAUTHENTICATED: 401,
            grpc.StatusCode.NOT_FOUND: 404,
            grpc.StatusCode.FAILED_PRECONDITION: 409,  # changed since it was read
        }.get(exc.code(), 503)
        detail = exc.details() if status != 503 else "Service temporarily unavailable."
        raise HTTPException(status_code=status, detail=detail) from exc


def _fields(fields) -> dict:
    return {
        "category": fields.category, "event_date": fields.event_date, "note": fields.note,
        "amounts": [{"unit": a.unit, "amount": a.amount} for a in fields.amounts],
    }


def _message_fields(fields: Fields) -> chat_pb2.TrackerFields:
    return chat_pb2.TrackerFields(
        category=fields.category, event_date=fields.event_date, note=fields.note,
        amounts=[chat_pb2.TrackerAmount(unit=a.unit, amount=a.amount) for a in fields.amounts])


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
        message.edits.CopyFrom(_message_fields(body.edits))
    done = await _call(request, "ConfirmTrackerDraft", message)
    return {"action": done.action, "record_id": done.record_id}


@router.delete("/tracker-drafts/{draft_id}")
async def dismiss(request: Request, draft_id: int = Path(gt=0)):
    await _call(
        request, "DismissTrackerDraft",
        chat_pb2.DismissTrackerDraftRequest(draft_id=draft_id))
    return {"ok": True}


def _record(record) -> dict:
    return {"record_id": record.id, "version": record.version, **_fields(record.fields)}


@router.get("/trackers")
async def list_records(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    result = await _call(request, "ListTrackerRecords",
                         chat_pb2.ListTrackerRecordsRequest(limit=limit, offset=offset))
    return {
        "records": [_record(record) for record in result.records],
        "month": result.month,
        "month_totals": [{"unit": a.unit, "amount": a.amount} for a in result.month_totals],
        "pagination": {"limit": limit, "offset": offset, "total_count": result.total_count},
    }


@router.put("/trackers/{record_id}")
async def update_record(body: RecordEdit, request: Request, record_id: int = Path(gt=0)):
    record = await _call(
        request, "UpdateTrackerRecord",
        chat_pb2.UpdateTrackerRecordRequest(
            record_id=record_id, version=body.version, fields=_message_fields(body.fields)))
    return _record(record)


@router.delete("/trackers/{record_id}")
async def delete_record(
    request: Request,
    record_id: int = Path(gt=0),
    version: str = Query(min_length=1, max_length=200),
):
    await _call(
        request, "DeleteTrackerRecord",
        chat_pb2.DeleteTrackerRecordRequest(record_id=record_id, version=version))
    return {"ok": True}
