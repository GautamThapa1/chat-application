from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.orchestrator.fake_auth import USER_METADATA, FakeAuth
from backend.generated import chat_pb2
from backend.orchestrator.notes import router


def notes_client():
    stub = SimpleNamespace(
        DeleteNote=AsyncMock(return_value=SimpleNamespace(success=True))
    )
    app = FastAPI()
    app.state.grpc_stub = stub
    app.state.auth_stub = FakeAuth()
    app.include_router(router)
    return TestClient(app), stub


def test_delete_note_requires_session_cookie():
    client, stub = notes_client()

    response = client.delete("/api/notes/42")

    assert response.status_code == 401
    stub.DeleteNote.assert_not_awaited()


def test_delete_note_forwards_authenticated_request():
    client, stub = notes_client()
    client.cookies.set("session", "user-session")

    response = client.delete("/api/notes/42")

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert stub.DeleteNote.await_args.args[0].note_id == 42
    assert stub.DeleteNote.await_args.kwargs["metadata"] == USER_METADATA


def test_delete_note_rejects_invalid_id_and_missing_note():
    client, stub = notes_client()
    client.cookies.set("session", "user-session")

    invalid = client.delete("/api/notes/0")
    stub.DeleteNote.return_value = SimpleNamespace(success=False)
    missing = client.delete("/api/notes/42")

    assert invalid.status_code == 422
    assert missing.status_code == 404
    assert stub.DeleteNote.await_count == 1


def test_list_notes_shape_and_paging():
    client, stub = notes_client()
    stub.ListNotes = AsyncMock(return_value=SimpleNamespace(
        notes=[SimpleNamespace(id=4, title="Groceries", content="Milk", created_at="c")],
        total_count=25))

    assert client.get("/api/notes").status_code == 401
    client.cookies.set("session", "user-session")
    body = client.get("/api/notes?limit=10&offset=20").json()

    assert body == {
        "notes": [{"note_id": 4, "title": "Groceries", "content": "Milk", "created_at": "c"}],
        "pagination": {"limit": 10, "offset": 20, "total_count": 25},
    }
    sent = stub.ListNotes.await_args.args[0]
    assert (sent.limit, sent.offset) == (10, 20)
    assert client.get("/api/notes?limit=101").status_code == 422


class Failure(grpc.aio.AioRpcError):
    def __init__(self, code, details):
        self._c, self._d = code, details

    def code(self):
        return self._c

    def details(self):
        return self._d


def test_update_note_forwards_trimmed_text_and_returns_the_note():
    client, stub = notes_client()
    stub.UpdateNote = AsyncMock(return_value=chat_pb2.UpdateNoteResponse(note=chat_pb2.Note(
        id=42, title="Groceries", content="Milk, eggs", created_at="c")))

    assert client.put("/api/notes/42", json={"title": "x", "content": "y"}).status_code == 401
    stub.UpdateNote.assert_not_awaited()
    client.cookies.set("session", "user-session")
    response = client.put("/api/notes/42", json={"title": " Groceries ", "content": "Milk, eggs\n"})

    assert response.status_code == 200
    assert response.json() == {"note": {
        "note_id": 42, "title": "Groceries", "content": "Milk, eggs", "created_at": "c"}}
    sent = stub.UpdateNote.await_args.args[0]
    assert (sent.note_id, sent.title, sent.content) == (42, "Groceries", "Milk, eggs")
    assert stub.UpdateNote.await_args.kwargs["metadata"] == USER_METADATA


def test_update_note_rejects_bad_input_without_calling_the_service():
    client, stub = notes_client()
    stub.UpdateNote = AsyncMock()
    client.cookies.set("session", "user-session")

    assert client.put("/api/notes/0", json={"title": "t", "content": "c"}).status_code == 422
    assert client.put("/api/notes/1", json={"title": "  ", "content": "c"}).status_code == 422
    assert client.put("/api/notes/1", json={"title": "t", "content": ""}).status_code == 422
    assert client.put("/api/notes/1", json={"title": "t" * 201, "content": "c"}).status_code == 422
    assert client.put("/api/notes/1", json={"title": "t", "content": "c" * 10001}).status_code == 422
    stub.UpdateNote.assert_not_awaited()


def test_update_note_maps_service_errors():
    client, stub = notes_client()
    client.cookies.set("session", "user-session")

    stub.UpdateNote = AsyncMock(side_effect=Failure(grpc.StatusCode.NOT_FOUND, "Note not found."))
    missing = client.put("/api/notes/42", json={"title": "t", "content": "c"})
    stub.UpdateNote = AsyncMock(side_effect=Failure(grpc.StatusCode.INTERNAL, "secret"))
    broken = client.put("/api/notes/42", json={"title": "t", "content": "c"})

    assert (missing.status_code, missing.json()["detail"]) == (404, "Note not found.")
    assert (broken.status_code, broken.json()["detail"]) == (503, "Service temporarily unavailable.")


def test_an_unexpected_service_failure_is_logged_but_an_expected_answer_is_not(caplog):
    import logging
    client, stub = notes_client()
    client.cookies.set("session", "user-session")
    stub.ListNotes = AsyncMock(side_effect=Failure(grpc.StatusCode.UNAVAILABLE, "connect failed: 10.0.0.5"))
    with caplog.at_level(logging.DEBUG):
        assert client.get("/api/notes").status_code == 503
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [r.getMessage() for r in errors] == ["gRPC ListNotes failed: UNAVAILABLE"]
    assert "10.0.0.5" not in caplog.text, "details stay out: the service logs them"

    caplog.clear()
    stub.DeleteNote = AsyncMock(side_effect=Failure(grpc.StatusCode.NOT_FOUND, "Note not found."))
    with caplog.at_level(logging.INFO):
        assert client.delete("/api/notes/4").status_code == 404
    assert not [r for r in caplog.records if r.levelno >= logging.INFO and r.name.startswith("backend")]


def test_an_undo_sends_what_it_expects_and_a_change_since_is_409():
    client, stub = notes_client()
    stub.UpdateNote = AsyncMock(return_value=chat_pb2.UpdateNoteResponse(note=chat_pb2.Note(
        id=42, title="Milk", content="buy milk", created_at="c")))
    client.cookies.set("session", "user-session")

    client.put("/api/notes/42", json={"title": "Milk", "content": "buy milk"})
    assert not stub.UpdateNote.await_args.args[0].HasField("expected"), "a sidebar edit"

    body = {"title": "Milk", "content": "buy milk",
            "expected": {"title": " Milk ", "content": "buy oat milk\n"}}
    assert client.put("/api/notes/42", json=body).status_code == 200
    sent = stub.UpdateNote.await_args.args[0].expected
    assert (sent.title, sent.content) == (" Milk ", "buy oat milk\n"), "compared as stored"

    stub.UpdateNote = AsyncMock(side_effect=Failure(
        grpc.StatusCode.FAILED_PRECONDITION, "It was changed since, so it was not undone."))
    stale = client.put("/api/notes/42", json=body)
    assert (stale.status_code, stale.json()["detail"]) == (
        409, "It was changed since, so it was not undone.")
