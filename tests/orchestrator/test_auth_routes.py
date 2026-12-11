"""Sign-in end to end: the web app, the auth service and the chat service, over gRPC."""

import asyncio
import socket

import grpc
import httpx
import pytest

from backend.auth import server as auth_server
from backend.auth import store as auth_store
from backend.chat import chat_service, db
from backend.generated import auth_pb2_grpc, chat_pb2_grpc
from backend.orchestrator import main
from backend.orchestrator.rate_limit import limiter


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def databases(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "flow-test-key")
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "flow-internal-token")
    monkeypatch.setattr(auth_store, "DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "app.db"))
    auth_store.init_db()
    db.init_db()
    limiter.reset()


def test_login_message_logout_round_trip(databases):
    async def scenario():
        auth_port, chat_port = _port(), _port()
        auth = auth_server.create_server(port=auth_port, host="127.0.0.1")
        chat = chat_service.create_server(port=chat_port, host="127.0.0.1")
        await auth.start()
        await chat.start()
        auth_channel = grpc.aio.insecure_channel(f"127.0.0.1:{auth_port}")
        chat_channel = grpc.aio.insecure_channel(f"127.0.0.1:{chat_port}")
        main.app.state.auth_stub = auth_pb2_grpc.AuthServiceStub(auth_channel)
        main.app.state.grpc_stub = chat_pb2_grpc.ChatServiceStub(chat_channel)
        transport = httpx.ASGITransport(app=main.app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as web:
                assert (await web.post("/api/register", json={
                    "username": "anna", "password": "correct-horse"})).status_code == 201
                login = await web.post("/api/login", json={
                    "username": "anna", "password": "correct-horse"})
                assert login.status_code == 200
                assert (await web.get("/api/me")).json()["username"] == "anna"

                created = await web.post("/api/conversations", json={"title": "Plans"})
                assert created.status_code == 201
                listed = (await web.get("/api/conversations")).json()
                assert [c["title"] for c in listed["conversations"]] == ["Plans"]

                assert (await web.post("/api/logout")).status_code == 200
                web.cookies.set("session", login.cookies["session"])  # the old cookie
                assert (await web.get("/api/conversations")).status_code == 401
        finally:
            await auth_channel.close()
            await chat_channel.close()
            await chat.stop(None)
            await auth.stop(None)

    asyncio.run(scenario())
