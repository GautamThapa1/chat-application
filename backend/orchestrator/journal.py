"""HTTP API for the sidebar's journal list (cards: record_proposals.py).

Editing or deleting an entry here is the user's own action over an
authenticated route the model cannot reach."""

import grpc
from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from datetime import datetime, timezone

from backend.generated import chat_pb2, records_pb2
from backend.orchestrator import records
from backend.orchestrator.auth import SESSION_COOKIE
from backend.orchestrator.grpc_session import SessionStub
from backend.orchestrator.rpc_log import log_rpc_failure

router = APIRouter(prefix="/api", tags=["journal"])


class Fields(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=10000)
    event_date: str = Field(min_length=10, max_length=10)
    category: str = Field(max_length=20)
    tags: list[str] = Field(default_factory=list, max_length=20)


class EntryEdit(BaseModel):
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
        "title": fields.title, "content": fields.content,
        "event_date": fields.event_date, "category": fields.category,
        "tags": list(fields.tags),
    }


def _entry(entry) -> dict:
    created = datetime.fromtimestamp(entry.created_at, timezone.utc)
    return {"entry_id": entry.id, **_fields(entry.fields),
            "created_at": created.strftime("%Y-%m-%d %H:%M:%S"), "version": entry.version}


@router.get("/journal")
async def list_entries(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    result = await records.call(
        request, "ListJournalEntries", records_pb2.Page(limit=limit, offset=offset))
    return {
        "entries": [_entry(entry) for entry in result.entries],
        "pagination": {"limit": limit, "offset": offset, "total_count": result.total},
    }


@router.put("/journal/{entry_id}")
async def update_entry(body: EntryEdit, request: Request, entry_id: int = Path(gt=0)):
    entry = await records.call(
        request, "UpdateJournalEntry",
        records_pb2.UpdateJournalEntryRequest(
            id=entry_id, version=body.version, key=records.write_key(),
            fields=records_pb2.JournalFields(**body.fields.model_dump())))
    return _entry(entry)


@router.delete("/journal/{entry_id}")
async def delete_entry(
    request: Request,
    entry_id: int = Path(gt=0),
    version: str = Query(min_length=1, max_length=200),
):
    await records.call(
        request, "DeleteJournalEntry",
        records_pb2.DeleteRequest(id=entry_id, version=version, key=records.write_key()))
    return {"ok": True}
