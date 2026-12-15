"""The chat service trusts only the orchestrator's internal token and identity."""

import socket

import grpc
import pytest
import pytest_asyncio

from backend.chat import chat_service, db, local_users
from backend.chat.grpc_test_support import internal_metadata
from backend.generated import chat_pb2, chat_pb2_grpc


@pytest_asyncio.fixture
async def chat_stub(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setenv("DATABASE_KEY", "identity-test-key")
    db.init_db()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = chat_service.create_server(port=port, host="127.0.0.1")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    try:
        yield chat_pb2_grpc.ChatServiceStub(channel)
    finally:
        await channel.close()
        await server.stop(None)


def _note():  # any call that needs a user
    return chat_pb2.CreateConversationRequest(title="Boiler")


async def _code(call):
    try:
        await call
    except grpc.aio.AioRpcError as exc:
        return exc.code()
    return grpc.StatusCode.OK


@pytest.mark.asyncio
async def test_chat_refuses_calls_without_the_internal_token(chat_stub):
    assert await _code(chat_stub.CreateConversation(_note())) == grpc.StatusCode.UNAUTHENTICATED
    wrong = (("x-internal-token", "wrong"), ("x-user-id", "5"))
    assert await _code(chat_stub.CreateConversation(_note(), metadata=wrong)) \
        == grpc.StatusCode.UNAUTHENTICATED
    session_only = (("session-token", "a-real-looking-session"),)
    assert await _code(chat_stub.CreateConversation(_note(), metadata=session_only)) \
        == grpc.StatusCode.UNAUTHENTICATED
    saved = await chat_stub.CreateConversation(_note(), metadata=internal_metadata(5))
    assert saved.conversation.conversation_id > 0


@pytest.mark.asyncio
async def test_a_new_user_from_auth_can_start_a_conversation(chat_stub):
    # Chat has never seen user 99: its local row is made on first contact.
    saved = await chat_stub.CreateConversation(_note(), metadata=internal_metadata(99, "Asia/Kathmandu"))
    assert saved.conversation.conversation_id > 0
    assert db.get_user_timezone(99) == "Asia/Kathmandu"
    await chat_stub.CreateConversation(_note(), metadata=internal_metadata(99, "Europe/London"))
    assert db.get_user_timezone(99) == "Europe/London"


def test_ensure_inserts_a_new_user_and_refreshes_the_timezone(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setenv("DATABASE_KEY", "identity-test-key")
    db.init_db()
    local_users.ensure(41, "UTC")
    local_users.ensure(41, "Asia/Tokyo")
    assert db.get_user_timezone(41) == "Asia/Tokyo"


def test_first_contact_from_parallel_requests_never_fails(tmp_path, monkeypatch):
    import threading

    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setenv("DATABASE_KEY", "identity-test-key")
    db.init_db()
    errors = []

    def first_contact(user_id):
        try:
            local_users.ensure(user_id, "UTC")
        except Exception as exc:
            errors.append(type(exc).__name__)

    for user_id in range(100, 105):
        local_users.forget_cache()
        threads = [threading.Thread(target=first_contact, args=(user_id,)) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert errors == []
