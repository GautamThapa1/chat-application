"""The notes, memories, tasks and push routes against a live records server
(plan 2b, task 5). Chat answers only ForgetUnparked here."""

import contextlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.generated import records_pb2_grpc
from backend.orchestrator import memories, notes, reminders, tasks
from backend.records import items
from backend.records import tasks as record_tasks
from tests.orchestrator.fake_auth import FakeAuth

USER = 7
ENDPOINT = "https://fcm.googleapis.com/push/token-1"


@pytest.fixture
def api(records_runtime):
    chat = SimpleNamespace(ForgetUnparked=AsyncMock(return_value=SimpleNamespace()))

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with grpc.aio.insecure_channel(f"127.0.0.1:{records_runtime.port}") as channel:
            app.state.records_stub = records_pb2_grpc.RecordsServiceStub(channel)
            yield

    app = FastAPI(lifespan=lifespan)
    app.state.grpc_stub = chat
    app.state.auth_stub = FakeAuth(user_id=USER)
    app.state.vapid_public_key = ""
    for module in (notes, memories, tasks, reminders):
        app.include_router(module.router)
    with TestClient(app) as client:
        yield client, chat


def signed_in(api):
    client, chat = api
    client.cookies.set("session", "s")
    return client, chat


def test_item_routes_require_a_session(api):
    client, _ = api
    for method, path in (("get", "/api/notes"), ("get", "/api/memories"),
                         ("get", "/api/tasks"), ("delete", "/api/notes/1")):
        assert getattr(client, method)(path).status_code == 401


def test_notes_list_page_edit_and_delete(api):
    client, chat = signed_in(api)
    first = items.save("note", USER, "Boiler", "May", "k1")
    items.save("note", USER, "Milk", "oat", "k2")
    items.save("note", USER + 1, "Not mine", "x", "k3")

    page = client.get("/api/notes?limit=1&offset=0").json()
    assert [n["title"] for n in page["notes"]] == ["Milk"]
    assert page["pagination"] == {"limit": 1, "offset": 0, "total_count": 2}
    assert set(page["notes"][0]) == {"note_id", "title", "content", "created_at"}

    edited = client.put(f"/api/notes/{first['id']}",
                        json={"title": " Boiler ", "content": " June "})
    assert edited.json()["note"]["content"] == "June"
    assert client.put("/api/notes/999", json={"title": "a", "content": "b"}).status_code == 404
    assert client.put("/api/notes/1", json={"title": " ", "content": "b"}).status_code == 422

    assert client.delete(f"/api/notes/{first['id']}").json() == {"ok": True}
    assert items.get("note", USER, first["id"]) is None
    chat.ForgetUnparked.assert_awaited()  # its text leaves no trace in chat
    assert client.delete(f"/api/notes/{first['id']}").status_code == 404


def test_an_undo_is_compare_and_set(api):
    client, _ = signed_in(api)
    note = items.save("note", USER, "Milk", "buy milk", "k1")
    body = {"title": "Milk", "content": "buy milk",
            "expected": {"title": "Milk", "content": "buy oat milk"}}
    stale = client.put(f"/api/notes/{note['id']}", json=body)
    assert (stale.status_code, stale.json()["detail"]) == (
        409, "It was changed since, so it was not undone.")
    body["expected"]["content"] = "buy milk"
    assert client.put(f"/api/notes/{note['id']}", json=body).status_code == 200


def test_memories_list_search_create_edit_delete(api):
    client, chat = signed_in(api)
    created = client.post("/api/memories", json={"title": "Diet", "content": "vegetarian"})
    assert created.status_code == 201
    memory_id = created.json()["memory"]["memory_id"]
    listed = client.get("/api/memories").json()
    assert [m["title"] for m in listed["memories"]] == ["Diet"]
    assert listed["pagination"]["total_count"] == 1
    found = client.get("/api/memories/search?keyword=vegetarian").json()
    assert [m["memory_id"] for m in found["memories"]] == [memory_id]
    assert client.put(f"/api/memories/{memory_id}",
                      json={"title": "Diet", "content": "vegan"}).status_code == 200
    assert client.put("/api/memories/999",
                      json={"title": "a", "content": "b"}).status_code == 404
    assert client.delete(f"/api/memories/{memory_id}").json() == {"ok": True}
    chat.ForgetUnparked.assert_awaited()
    assert client.delete(f"/api/memories/{memory_id}").status_code == 404


def test_tasks_edit_complete_reopen_delete(api):
    client, chat = signed_in(api)
    task = record_tasks.create(USER, "Call mum", "2030-01-15T09:00", "UTC", "c1")
    listed = client.get("/api/tasks").json()["tasks"]
    assert [t["task_id"] for t in listed] == [task["id"]]
    assert set(listed[0]) == {"task_id", "title", "due_at_utc", "timezone",
                              "legacy_due_date", "completed", "created_at"}

    kept = client.put(f"/api/tasks/{task['id']}",
                      json={"title": " Call dad ", "idempotency_key": "e1"}).json()["task"]
    assert (kept["title"], kept["due_at_utc"]) == ("Call dad", listed[0]["due_at_utc"])
    cleared = client.put(f"/api/tasks/{task['id']}", json={
        "title": "Call dad", "due_at_local": "", "idempotency_key": "e2"}).json()["task"]
    assert cleared["due_at_utc"] == ""
    bad = client.put(f"/api/tasks/{task['id']}", json={
        "title": "t", "due_at_local": "soon", "idempotency_key": "e3"})
    assert bad.status_code == 400
    assert client.put("/api/tasks/999", json={"title": "t", "idempotency_key": "e4"}) \
        .status_code == 404

    stale = client.put(f"/api/tasks/{task['id']}", json={
        "title": "Call mum", "idempotency_key": "u1",
        "expected": {"title": "Something else", "due_at_utc": None}})
    assert stale.status_code == 409

    done = {"idempotency_key": "d1"}
    assert client.post(f"/api/tasks/{task['id']}/complete", json=done).json() == {"ok": True}
    assert client.post(f"/api/tasks/{task['id']}/complete",
                       json={"idempotency_key": "d1x"}).status_code == 200
    assert client.post("/api/tasks/999/complete", json={"idempotency_key": "d2"}) \
        .status_code == 404
    assert client.post(f"/api/tasks/{task['id']}/reopen",
                       json={"idempotency_key": "r1"}).json() == {"ok": True}
    reused = client.post(f"/api/tasks/{task['id']}/reopen", json={"idempotency_key": "d1"})
    assert reused.status_code == 409  # a reused key with other arguments

    assert client.delete(f"/api/tasks/{task['id']}?idempotency_key=x1").json() == {"ok": True}
    chat.ForgetUnparked.assert_awaited()
    missing = client.delete(f"/api/tasks/{task['id']}?idempotency_key=x2")
    assert (missing.status_code, missing.json()["detail"]) == (404, "Task not found.")


def test_push_subscription_save_and_delete(api):
    client, _ = signed_in(api)
    body = {"endpoint": ENDPOINT, "keys": {"p256dh": "key", "auth": "auth"}}
    assert client.post("/api/push/subscription", json=body).json() == {"ok": True}
    assert [s["endpoint"] for s in record_tasks.get_push_subscriptions(USER)] == [ENDPOINT]
    bad = client.post("/api/push/subscription",
                      json={**body, "endpoint": "http://evil.example/x"})
    assert bad.status_code == 400
    assert client.request("DELETE", "/api/push/subscription",
                          json={"endpoint": ENDPOINT}).json() == {"ok": True}
    assert record_tasks.get_push_subscriptions(USER) == []


def test_an_expected_answer_is_not_logged_as_a_failure(api, caplog):
    client, _ = signed_in(api)
    with caplog.at_level(logging.INFO):
        assert client.delete("/api/notes/4").status_code == 404
    assert not [r for r in caplog.records
                if r.levelno >= logging.ERROR and r.name.startswith("backend")]
