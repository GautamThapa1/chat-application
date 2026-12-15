"""HTTP endpoints for the signed-in user's notes (kept by records): list, edit and delete."""

import json

from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from backend.generated import records_pb2
from backend.orchestrator import records
from backend.orchestrator.undo import ExpectedText, text_expected

router = APIRouter(prefix="/api/notes", tags=["notes"])


class NoteBody(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=10000)
    # Sent by an Undo only: refused (409) if the note changed since.
    expected: ExpectedText | None = None


def _note_json(note: dict) -> dict:
    return {"note_id": note["id"], "title": note["title"], "content": note["content"],
            "created_at": note.get("created_at", "")}


@router.get("")
async def list_notes(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    page = await records.call(request, "ListItems", records_pb2.ListItemsRequest(
        kind="note", limit=limit, offset=offset))
    return {
        "notes": [_note_json(note) for note in json.loads(page.items_json)],
        "pagination": {"limit": limit, "offset": offset, "total_count": page.total_count},
    }


@router.put("/{note_id}")
async def update_note(request: Request, body: NoteBody, note_id: int = Path(gt=0)):
    """The user's own edit from the sidebar (the last write wins), or an
    Undo, which sends `expected` and is refused if the note changed since."""
    title, content = body.title.strip(), body.content.strip()
    if not title or not content:
        raise HTTPException(status_code=422, detail="Title and text cannot be blank.")
    found = await records.call(request, "UpdateItem", records_pb2.UpdateItemRequest(
        kind="note", id=note_id, title=title, content=content, key=records.write_key(),
        expected_json=text_expected(body.expected)))
    note = json.loads(found.item_json)
    if not note.get("found"):
        raise HTTPException(status_code=404, detail="Note not found.")
    return {"note": _note_json(note)}


@router.delete("/{note_id}")
async def delete_note(request: Request, note_id: int = Path(gt=0)):
    who = await records.identity(request)
    done = await records.call(request, "DeleteItem", records_pb2.DeleteItemRequest(
        kind="note", id=note_id, key=records.write_key()), who)
    if not done.success:
        raise HTTPException(status_code=404, detail="Note not found.")
    await records.forget_unparked(request, who)
    return {"ok": True}
