"""HTTP API for the sidebar's task list: list, mark done or open again, edit and delete."""

import grpc
from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from backend.generated import chat_pb2
from backend.orchestrator.auth import SESSION_COOKIE
from backend.orchestrator.grpc_session import SessionStub

router = APIRouter(prefix="/api/tasks", tags=["tasks"])

_NOT_FOUND = "Task not found."


class Completion(BaseModel):
    idempotency_key: str = Field(min_length=1, max_length=100)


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
            grpc.StatusCode.ALREADY_EXISTS: 409,
        }.get(exc.code(), 503)
        detail = exc.details() if status != 503 else "Service temporarily unavailable."
        if status == 404:
            detail = _NOT_FOUND
        raise HTTPException(status_code=status, detail=detail) from exc


@router.get("")
async def list_tasks(request: Request):
    result = await _call(request, "ListTasks", chat_pb2.ListTasksRequest())
    return {"tasks": [
        {
            "task_id": task.id, "title": task.title, "due_at_utc": task.due_at_utc,
            "timezone": task.timezone, "legacy_due_date": task.legacy_due_date,
            "completed": task.completed, "created_at": task.created_at,
        }
        for task in result.tasks
    ]}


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
