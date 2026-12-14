"""HTTP API for the sidebar's record list (cards: record_proposals.py).

Editing or deleting a record here is the user's own action over an
authenticated route the model cannot reach."""

import grpc
from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

from backend.generated import chat_pb2, records_pb2
from backend.orchestrator import records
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


class RecordEdit(BaseModel):
    fields: Fields
    version: str = Field(min_length=1, max_length=200)


async def _call(request: Request, method: str, message):
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Not logged in.")
    stub = SessionStub(request.app.state, token)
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


def _record(record) -> dict:
    """A records TrackerRecord for the browser (amounts as display values)."""
    fields = record.fields
    return {"record_id": record.record_id, "version": record.version,
            "category": fields.category, "event_date": fields.event_date, "note": fields.note,
            "amounts": [{"unit": a.unit, "amount": a.amount_x100 / 100} for a in fields.amounts]}


def _x100(amount: float) -> int:
    value = Decimal(str(amount)) * 100
    if value != value.to_integral_value():
        raise HTTPException(status_code=400, detail="An amount can have at most 2 decimal places.")
    return int(value)


def _records_fields(fields: Fields) -> records_pb2.TrackerFields:
    return records_pb2.TrackerFields(
        category=fields.category, event_date=fields.event_date, note=fields.note,
        amounts=[records_pb2.TrackerAmount(unit=a.unit, amount_x100=_x100(a.amount))
                 for a in fields.amounts])


@router.get("/trackers")
async def list_records(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    who = await records.identity(request)
    try:
        today = datetime.now(ZoneInfo(who.timezone)).date()
    except (KeyError, ValueError):
        today = datetime.now(ZoneInfo("UTC")).date()
    result = await records.call(request, "ListTrackerRecords",
                                records_pb2.ListTrackerRecordsRequest(limit=limit, offset=offset),
                                who)
    month = await records.call(request, "TrackerTotals", records_pb2.TrackerTotalsRequest(
        start=today.replace(day=1).isoformat(), end=today.isoformat()), who)
    return {
        "records": [_record(record) for record in result.records],
        "month": today.strftime("%Y-%m"),
        "month_totals": [{"unit": a.unit, "amount": a.amount_x100 / 100} for a in month.by_unit],
        "pagination": {"limit": limit, "offset": offset, "total_count": result.total},
    }


@router.put("/trackers/{record_id}")
async def update_record(body: RecordEdit, request: Request, record_id: int = Path(gt=0)):
    record = await records.call(
        request, "UpdateTrackerRecord",
        records_pb2.UpdateTrackerRecordRequest(
            record_id=record_id, version=body.version, key=records.write_key(),
            fields=_records_fields(body.fields)))
    return _record(record)


@router.delete("/trackers/{record_id}")
async def delete_record(
    request: Request,
    record_id: int = Path(gt=0),
    version: str = Query(min_length=1, max_length=200),
):
    await records.call(
        request, "DeleteTrackerRecord",
        records_pb2.DeleteRequest(id=record_id, version=version, key=records.write_key()))
    return {"ok": True}
