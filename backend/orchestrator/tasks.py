"""HTTP API for the sidebar's task list (kept by records): list, mark done or
open again, edit and delete."""

import json

from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from backend.generated import records_pb2
from backend.orchestrator import records
from backend.orchestrator.undo import ExpectedTask, task_expected

router = APIRouter(prefix="/api/tasks", tags=["tasks"])

_NOT_FOUND = "Task not found."


class Completion(BaseModel):
    idempotency_key: str = Field(min_length=1, max_length=100)


class TaskEdit(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    # Left out: the deadline stays as it is. "" clears it.
    due_at_local: str | None = Field(default=None, max_length=100)
    idempotency_key: str = Field(min_length=1, max_length=100)
    # Sent by an Undo only: refused (409) if the task changed or was done since.
    expected: ExpectedTask | None = None


async def _call(request: Request, method: str, message, who=None):
    try:
        return await records.call(request, method, message, who)
    except HTTPException as exc:
        if exc.status_code == 404:
            raise HTTPException(status_code=404, detail=_NOT_FOUND) from exc
        raise


def _task_json(task: dict) -> dict:
    return {
        "task_id": task["id"], "title": task["title"], "due_at_utc": task["due_at_utc"],
        "timezone": task["timezone"], "legacy_due_date": task["legacy_due_date"],
        "completed": task["completed"], "created_at": task["created_at"],
    }


def _sidebar_key(key: str) -> str:
    """The browser's key, kept apart from the model's keys for the same user."""
    return f"sidebar:{key}"


@router.get("")
async def list_tasks(request: Request):
    found = await _call(request, "ListTasks", records_pb2.Empty())
    return {"tasks": [_task_json(task) for task in json.loads(found.tasks_json)]}


@router.put("/{task_id}")
async def edit_task(body: TaskEdit, request: Request, task_id: int = Path(gt=0)):
    """The user's own edit of a title and deadline (the last write wins), or
    an Undo, which sends `expected` and is refused if the task changed since."""
    title = body.title.strip()
    if not title:
        raise HTTPException(status_code=422, detail="Task title cannot be blank.")
    keep = body.due_at_local is None
    found = await _call(request, "UpdateTask", records_pb2.UpdateTaskRequest(
        id=task_id, title=title, keep_deadline=keep,
        due_at_local="" if keep else body.due_at_local.strip(),
        key=_sidebar_key(body.idempotency_key), expected_json=task_expected(body.expected)))
    task = json.loads(found.task_json)
    if not task.get("found"):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return {"task": _task_json(task)}


async def _task_write(request: Request, method: str, task_id: int, key: str) -> dict:
    who = await records.identity(request)
    done = await _call(request, method, records_pb2.TaskWrite(
        id=task_id, key=_sidebar_key(key)), who)
    if not done.success:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    if method == "DeleteTask":
        await records.forget_unparked(request, who)
    return {"ok": True}


@router.post("/{task_id}/complete")
async def complete_task(body: Completion, request: Request, task_id: int = Path(gt=0)):
    return await _task_write(request, "CompleteTask", task_id, body.idempotency_key)


@router.post("/{task_id}/reopen")
async def reopen_task(body: Completion, request: Request, task_id: int = Path(gt=0)):
    """Undo a completion. The reminder comes back only if it is still ahead."""
    return await _task_write(request, "ReopenTask", task_id, body.idempotency_key)


@router.delete("/{task_id}")
async def delete_task(
    request: Request,
    task_id: int = Path(gt=0),
    idempotency_key: str = Query(min_length=1, max_length=100),
):
    return await _task_write(request, "DeleteTask", task_id, idempotency_key)
