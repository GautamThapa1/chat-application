"""HTTP API for the sidebar's task list: list, mark done or open again, edit and delete."""

import grpc
from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from backend.generated import chat_pb2
from backend.orchestrator.auth import SESSION_COOKIE
from backend.orchestrator.grpc_session import SessionStub
from backend.orchestrator.rpc_log import log_rpc_failure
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
            grpc.StatusCode.ALREADY_EXISTS: 409,
            grpc.StatusCode.FAILED_PRECONDITION: 409,  # an Undo: changed since
        }.get(exc.code(), 503)
        detail = exc.details() if status != 503 else "Service temporarily unavailable."
        if status == 404:
            detail = _NOT_FOUND
        raise HTTPException(status_code=status, detail=detail) from exc


def _task_json(task) -> dict:
    return {
        "task_id": task.id, "title": task.title, "due_at_utc": task.due_at_utc,
        "timezone": task.timezone, "legacy_due_date": task.legacy_due_date,
        "completed": task.completed, "created_at": task.created_at,
    }


@router.get("")
async def list_tasks(request: Request):
    result = await _call(request, "ListTasks", chat_pb2.ListTasksRequest())
    return {"tasks": [_task_json(task) for task in result.tasks]}


@router.put("/{task_id}")
async def edit_task(body: TaskEdit, request: Request, task_id: int = Path(gt=0)):
    """The user's own edit of a title and deadline (the last write wins), or
    an Undo, which sends `expected` and is refused if the task changed since."""
    title = body.title.strip()
    if not title:
        raise HTTPException(status_code=422, detail="Task title cannot be blank.")
    keep = body.due_at_local is None
    result = await _call(request, "UpdateTask", chat_pb2.UpdateTaskRequest(
        task_id=task_id, title=title, keep_deadline=keep,
        due_at_local="" if keep else body.due_at_local.strip(),
        idempotency_key=body.idempotency_key, expected=task_expected(body.expected)))
    return {"task": _task_json(result.task)}


@router.post("/{task_id}/complete")
async def complete_task(body: Completion, request: Request, task_id: int = Path(gt=0)):
    result = await _call(request, "CompleteTask", chat_pb2.CompleteTaskRequest(
        task_id=task_id, idempotency_key=body.idempotency_key))
    if not result.success:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return {"ok": True}


@router.post("/{task_id}/reopen")
async def reopen_task(body: Completion, request: Request, task_id: int = Path(gt=0)):
    """Undo a completion. The reminder comes back only if it is still ahead."""
    result = await _call(request, "ReopenTask", chat_pb2.ReopenTaskRequest(
        task_id=task_id, idempotency_key=body.idempotency_key))
    if not result.success:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return {"ok": True}


@router.delete("/{task_id}")
async def delete_task(
    request: Request,
    task_id: int = Path(gt=0),
    idempotency_key: str = Query(min_length=1, max_length=100),
):
    result = await _call(request, "DeleteTask", chat_pb2.DeleteTaskRequest(
        task_id=task_id, idempotency_key=idempotency_key))
    if not result.success:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return {"ok": True}
