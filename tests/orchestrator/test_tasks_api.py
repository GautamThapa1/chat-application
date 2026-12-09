from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.generated import chat_pb2
from backend.orchestrator.tasks import router

TASK = chat_pb2.Task(id=5, title="Call mum", due_at_utc="2026-12-08T11:15:00Z",
                     timezone="Asia/Kathmandu", completed=False, created_at="c")


class Failure(grpc.aio.AioRpcError):
    def __init__(self, code, details):
        self._c, self._d = code, details

    def code(self):
        return self._c

    def details(self):
        return self._d


def client(**overrides):
    stub = SimpleNamespace(
        ListTasks=AsyncMock(return_value=chat_pb2.ListTasksResponse(tasks=[TASK])),
        CompleteTask=AsyncMock(return_value=chat_pb2.CompleteTaskResponse(success=True)),
        ReopenTask=AsyncMock(return_value=chat_pb2.ReopenTaskResponse(success=True)),
        DeleteTask=AsyncMock(return_value=chat_pb2.DeleteTaskResponse(success=True)),
    )
    for name, value in overrides.items():
        setattr(stub, name, value)
    app = FastAPI()
    app.state.grpc_stub = stub
    app.include_router(router)
    return TestClient(app), stub


def test_task_routes_require_a_session():
    api, stub = client()
    assert api.get("/api/tasks").status_code == 401
    assert api.post("/api/tasks/5/complete", json={"idempotency_key": "k"}).status_code == 401
    assert api.delete("/api/tasks/5?idempotency_key=k").status_code == 401
    stub.ListTasks.assert_not_awaited()
    stub.CompleteTask.assert_not_awaited()
    stub.DeleteTask.assert_not_awaited()


def test_list_tasks_shape():
    api, _ = client()
    api.cookies.set("session", "s")
    assert api.get("/api/tasks").json() == {"tasks": [{
        "task_id": 5, "title": "Call mum", "due_at_utc": "2026-12-08T11:15:00Z",
        "timezone": "Asia/Kathmandu", "legacy_due_date": "", "completed": False,
        "created_at": "c",
    }]}


def test_task_writes_pass_idempotency_key():
    api, stub = client()
    api.cookies.set("session", "s")

    assert api.post("/api/tasks/5/complete", json={"idempotency_key": "k1"}).json() == {"ok": True}
    assert api.delete("/api/tasks/5?idempotency_key=k2").json() == {"ok": True}

    sent = stub.CompleteTask.await_args.args[0]
    assert (sent.task_id, sent.idempotency_key) == (5, "k1")
    sent = stub.DeleteTask.await_args.args[0]
    assert (sent.task_id, sent.idempotency_key) == (5, "k2")
    assert api.post("/api/tasks/5/complete", json={"idempotency_key": ""}).status_code == 422
    assert api.delete("/api/tasks/0?idempotency_key=k").status_code == 422


def test_task_routes_map_not_found_to_404():
    api, _ = client(
        CompleteTask=AsyncMock(return_value=chat_pb2.CompleteTaskResponse(success=False)),
        DeleteTask=AsyncMock(side_effect=Failure(grpc.StatusCode.NOT_FOUND, "nope")),
    )
    api.cookies.set("session", "s")

    response = api.post("/api/tasks/5/complete", json={"idempotency_key": "k"})

    assert response.status_code == 404
    assert response.json()["detail"] == "Task not found."
    assert api.delete("/api/tasks/5?idempotency_key=k").status_code == 404


def test_reused_key_is_409():
    api, _ = client(CompleteTask=AsyncMock(side_effect=Failure(
        grpc.StatusCode.ALREADY_EXISTS, "That key was used for another request.")))
    api.cookies.set("session", "s")
    assert api.post("/api/tasks/5/complete", json={"idempotency_key": "k"}).status_code == 409


def test_reopen_task_passes_idempotency_key_and_maps_errors():
    api, stub = client()
    assert api.post("/api/tasks/5/reopen", json={"idempotency_key": "k"}).status_code == 401
    stub.ReopenTask.assert_not_awaited()
    api.cookies.set("session", "s")

    assert api.post("/api/tasks/5/reopen", json={"idempotency_key": "k3"}).json() == {"ok": True}
    sent = stub.ReopenTask.await_args.args[0]
    assert (sent.task_id, sent.idempotency_key) == (5, "k3")
    assert api.post("/api/tasks/5/reopen", json={"idempotency_key": ""}).status_code == 422

    stub.ReopenTask = AsyncMock(return_value=chat_pb2.ReopenTaskResponse(success=False))
    response = api.post("/api/tasks/5/reopen", json={"idempotency_key": "k4"})
    assert (response.status_code, response.json()["detail"]) == (404, "Task not found.")
