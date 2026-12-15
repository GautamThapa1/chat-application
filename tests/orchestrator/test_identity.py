"""The web app asks auth who the user is, then calls services as that user."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.orchestrator import auth
from backend.orchestrator.notes import router as notes_router
from tests.orchestrator.fake_auth import FakeAuth


def _client(fake_auth):
    # Notes live in records (plan 2b); chat only forgets graph states after a delete.
    stub = SimpleNamespace(DeleteNote=AsyncMock(return_value=SimpleNamespace(success=True)))
    app = FastAPI()
    app.state.records_stub = SimpleNamespace(DeleteItem=stub.DeleteNote)
    app.state.grpc_stub = SimpleNamespace(ForgetUnparked=AsyncMock())
    app.state.auth_stub = fake_auth
    app.include_router(notes_router)
    app.include_router(auth.router)
    return TestClient(app), stub


def test_requests_extend_and_frames_do_not(monkeypatch):
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "orchestrator-test-token")
    fake = FakeAuth(user_id=7, timezone="Asia/Kathmandu")
    client, stub = _client(fake)
    client.cookies.set("session", "tok")

    assert client.delete("/api/notes/42").status_code == 200
    assert fake.authenticated == ["tok"]  # activity: AuthenticateSession
    metadata = dict(stub.DeleteNote.await_args.kwargs["metadata"])
    assert metadata["x-internal-token"] == "orchestrator-test-token"
    assert (metadata["x-user-id"], metadata["x-user-tz"]) == ("7", "Asia/Kathmandu")
    assert "session-token" not in metadata  # services never see a session token

    assert client.get("/api/me").json() == {"user_id": 7, "username": "tester"}
    ws = SimpleNamespace(headers={}, cookies={"session": "tok"},
                         app=SimpleNamespace(state=SimpleNamespace(auth_stub=fake)))
    assert asyncio.run(auth.authenticate_websocket(ws)) == 7
    assert fake.authenticated == ["tok"] and fake.validated == ["tok", "tok"]


def test_chat_with_auth_down_is_503_then_recovers():
    fake = FakeAuth()
    client, stub = _client(fake)
    client.cookies.set("session", "tok")
    fake.unavailable = True

    assert client.delete("/api/notes/42").status_code == 503
    stub.DeleteNote.assert_not_awaited()

    fake.unavailable = False
    assert client.delete("/api/notes/42").status_code == 200


def test_timezone_goes_to_auth_for_the_signed_in_user():
    from backend.orchestrator.reminders import router as reminders_router

    fake = FakeAuth(user_id=7)
    app = FastAPI()
    app.state.grpc_stub = SimpleNamespace()
    app.state.auth_stub = fake
    app.state.vapid_public_key = ""
    app.include_router(reminders_router)
    client = TestClient(app)
    client.cookies.set("session", "tok")

    assert client.post("/api/timezone", json={"timezone": "Asia/Kathmandu"}).status_code == 200
    assert fake.timezones == [(7, "Asia/Kathmandu")]
