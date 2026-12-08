from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.orchestrator.notes import router


def notes_client():
    stub = SimpleNamespace(
        DeleteNote=AsyncMock(return_value=SimpleNamespace(success=True))
    )
    app = FastAPI()
    app.state.grpc_stub = stub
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
    assert stub.DeleteNote.await_args.kwargs["metadata"] == (
        ("session-token", "user-session"),
    )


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
