"""HTTP endpoints for the signed-in user's notes: list, edit and delete."""

import grpc
from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from backend.generated import chat_pb2
from backend.orchestrator.auth import SESSION_COOKIE
from backend.orchestrator.grpc_session import SessionStub
from backend.orchestrator.rpc_log import log_rpc_failure
from backend.orchestrator.undo import ExpectedText, text_expected

router = APIRouter(prefix="/api/notes", tags=["notes"])


class NoteBody(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=10000)
    # Sent by an Undo only: refused (409) if the note changed since.
    expected: ExpectedText | None = None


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
            grpc.StatusCode.FAILED_PRECONDITION: 409,  # an Undo: changed since
        }.get(exc.code(), 503)
        detail = exc.details() if status != 503 else "Service temporarily unavailable."
        raise HTTPException(status_code=status, detail=detail) from exc


def _note_json(note) -> dict:
    return {"note_id": note.id, "title": note.title, "content": note.content,
            "created_at": note.created_at}


@router.get("")
async def list_notes(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    result = await _call(request, "ListNotes", chat_pb2.ListNotesRequest(limit=limit, offset=offset))
    return {
        "notes": [_note_json(note) for note in result.notes],
        "pagination": {"limit": limit, "offset": offset, "total_count": result.total_count},
    }


@router.put("/{note_id}")
async def update_note(request: Request, body: NoteBody, note_id: int = Path(gt=0)):
    """The user's own edit from the sidebar (the last write wins), or an
    Undo, which sends `expected` and is refused if the note changed since."""
    title, content = body.title.strip(), body.content.strip()
    if not title or not content:
        raise HTTPException(status_code=422, detail="Title and text cannot be blank.")
    result = await _call(request, "UpdateNote", chat_pb2.UpdateNoteRequest(
        note_id=note_id, title=title, content=content,
        expected=text_expected(body.expected)))
    return {"note": _note_json(result.note)}


@router.delete("/{note_id}")
async def delete_note(request: Request, note_id: int = Path(gt=0)):
    response = await _call(request, "DeleteNote", chat_pb2.DeleteNoteRequest(note_id=note_id))
    if not response.success:
        raise HTTPException(status_code=404, detail="Note not found.")
    return {"ok": True}
