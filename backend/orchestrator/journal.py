"""HTTP API for the sidebar's journal list (cards: record_proposals.py).

Editing or deleting an entry here is the user's own action over an
authenticated route the model cannot reach."""

import grpc
from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from backend.generated import chat_pb2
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
    return {"entry_id": entry.id, **_fields(entry.fields),
            "created_at": entry.created_at, "version": entry.version}


@router.get("/journal")
async def list_entries(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    result = await _call(
        request, "ListJournalEntries",
        chat_pb2.ListJournalEntriesRequest(limit=limit, offset=offset))
    return {
        "entries": [_entry(entry) for entry in result.entries],
        "pagination": {"limit": limit, "offset": offset, "total_count": result.total_count},
    }


@router.put("/journal/{entry_id}")
async def update_entry(body: EntryEdit, request: Request, entry_id: int = Path(gt=0)):
    entry = await _call(
        request, "UpdateJournalEntry",
        chat_pb2.UpdateJournalEntryRequest(
            entry_id=entry_id, version=body.version,
            fields=chat_pb2.JournalFields(**body.fields.model_dump())))
    return _entry(entry)


@router.delete("/journal/{entry_id}")
async def delete_entry(
    request: Request,
    entry_id: int = Path(gt=0),
    version: str = Query(min_length=1, max_length=200),
):
    await _call(
        request, "DeleteJournalEntry",
        chat_pb2.DeleteJournalEntryRequest(entry_id=entry_id, version=version))
    return {"ok": True}
