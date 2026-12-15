"""HTTP API for managing the signed-in user's long-term memories (kept by records)."""

import json

from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from backend.generated import records_pb2
from backend.orchestrator import records
from backend.orchestrator.undo import ExpectedText, text_expected

router = APIRouter(prefix="/api/memories", tags=["memories"])


class MemoryBody(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=10000)


class MemoryEdit(MemoryBody):
    # Sent by an Undo only: refused (409) if the memory changed since.
    expected: ExpectedText | None = None


def _memory_json(memory: dict) -> dict:
    return {
        "memory_id": memory["id"],
        "title": memory["title"],
        "content": memory["content"],
        "created_at": memory.get("created_at", ""),
    }


def _validated_body(body: MemoryBody) -> tuple[str, str]:
    title, content = body.title.strip(), body.content.strip()
    if not title or not content:
        raise HTTPException(status_code=422, detail="Title and content cannot be blank.")
    return title, content


@router.get("")
async def list_memories(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    page = await records.call(request, "ListItems", records_pb2.ListItemsRequest(
        kind="memory", limit=limit, offset=offset))
    return {
        "memories": [_memory_json(memory) for memory in json.loads(page.items_json)],
        "pagination": {"limit": limit, "offset": offset, "total_count": page.total_count},
    }


@router.get("/search")
async def search_memories(
    request: Request,
    keyword: str = Query(min_length=1, max_length=500),
):
    keyword = keyword.strip()
    if not keyword:
        raise HTTPException(status_code=422, detail="Keyword cannot be blank.")
    page = await records.call(request, "SearchItems", records_pb2.SearchItemsRequest(
        kind="memory", keyword=keyword))
    return {"memories": [_memory_json(memory) for memory in json.loads(page.items_json)]}


@router.post("", status_code=201)
async def create_memory(body: MemoryBody, request: Request):
    title, content = _validated_body(body)
    saved = await records.call(request, "SaveItem", records_pb2.SaveItemRequest(
        kind="memory", title=title, content=content, key=records.write_key()))
    return {"memory": _memory_json(json.loads(saved.item_json))}


@router.put("/{memory_id}")
async def update_memory(
    request: Request,
    body: MemoryEdit,
    memory_id: int = Path(gt=0),
):
    title, content = _validated_body(body)
    found = await records.call(request, "UpdateItem", records_pb2.UpdateItemRequest(
        kind="memory", id=memory_id, title=title, content=content, key=records.write_key(),
        expected_json=text_expected(body.expected)))
    memory = json.loads(found.item_json)
    if not memory.get("found"):
        raise HTTPException(status_code=404, detail="Memory not found.")
    return {"memory": _memory_json(memory)}


@router.delete("/{memory_id}")
async def delete_memory(request: Request, memory_id: int = Path(gt=0)):
    who = await records.identity(request)
    done = await records.call(request, "DeleteItem", records_pb2.DeleteItemRequest(
        kind="memory", id=memory_id, key=records.write_key()), who)
    if not done.success:
        raise HTTPException(status_code=404, detail="Memory not found.")
    await records.forget_unparked(request, who)
    return {"ok": True}
