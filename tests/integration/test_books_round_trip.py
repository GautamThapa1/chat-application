"""The round trip (Task 9): a message proposes a book, the user saves the card,
records holds it, and a later question gets the exact answer.

Chat and records run as real gRPC servers on random ports, and chat reaches
records through its real client over the network. Gemini is a scripted fake.
Today is pinned to 2026-12-11 for both services.
"""

import json
import socket
from datetime import date, datetime
from types import SimpleNamespace

import grpc
import pytest

from backend.chat.test_chat_stream_integration import _TurnStub
from google.genai import types

import asyncio

from backend.chat import db
from backend.orchestrator import proposals, records_client
from backend.orchestrator.grpc_session import Identity
from backend.chat.chat_service import create_server as chat_server
from backend.chat.grpc_test_support import ThreadedServer, internal_metadata, make_user
from backend.generated import chat_pb2, chat_pb2_grpc, records_pb2, records_pb2_grpc
from backend.llm import journal_tools
from backend.llm.fake_async import as_async_client
from backend.llm.graph import book_question
from backend.records import dates as records_dates
from backend.records import server as records_server
from backend.records import store as records_store

TODAY = date(2026, 12, 11)
EXPECTED = ("📚 1 book finished in 1–11 December 2026:\n"
            "- *Dune* by Frank Herbert (10 December 2026)")


def _response(*parts):
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=list(parts)),
                                    finish_reason=None)],
        text="".join(p.text or "" for p in parts))


def _call(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


class _Models:
    """Answers every streamed call from a script, in order."""

    def __init__(self):
        self.script = []

    def count_tokens(self, **_):
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, *, model, contents, config):
        yield self.script.pop(0)

    def generate_content(self, **_):
        raise AssertionError("Unexpected non-streaming Gemini call")


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def services(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "round-trip-key")
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "1")
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setattr(records_store, "DB_PATH", str(tmp_path / "records.db"))
    monkeypatch.setattr(records_dates, "_now", lambda zone: datetime(2026, 12, 11, 12, tzinfo=zone))
    monkeypatch.setattr(journal_tools, "today_for", lambda user_id: TODAY)
    monkeypatch.setattr(book_question, "today_for", lambda user_id: TODAY)
    book_question._cache.clear()
    db.init_db()
    records_store.init_db()

    records_port, chat_port = _port(), _port()
    records = ThreadedServer(lambda: records_server.create_server(
        port=records_port, host="127.0.0.1"))
    records_channel = grpc.insecure_channel(f"127.0.0.1:{records_port}")
    records_client.use(records_client.RecordsClient(
        records_pb2_grpc.RecordsServiceStub(records_channel)))
    gemini = SimpleNamespace(models=_Models())
    chat = ThreadedServer(lambda: chat_server(port=chat_port, host="127.0.0.1"))
    chat_channel = grpc.insecure_channel(f"127.0.0.1:{chat_port}")
    grpc.channel_ready_future(chat_channel).result(timeout=5)
    user = make_user("reader", "correct-horse")
    # Card answers run in the web app (plan 2b), over chat's RPCs.
    proposals.use(proposals.ChatBackend(chat_pb2_grpc.ChatServiceStub(chat_channel)))
    yield SimpleNamespace(
        user=user, meta=internal_metadata(user), script=gemini.models.script,
        # Turns run in the orchestrator (plan 3), against this chat server.
        chat=_TurnStub(chat_pb2_grpc.ChatServiceStub(chat_channel), gemini, chat_port),
        records=records_pb2_grpc.RecordsServiceStub(records_channel))
    chat_channel.close()
    records_channel.close()
    chat.stop()
    records.stop()
    book_question._cache.clear()


def _send(env, conversation_id, message, request_id):
    events = list(env.chat.StreamMessage(chat_pb2.ChatTurnRequest(
        conversation_id=conversation_id, message=message, request_id=request_id),
        metadata=env.meta, timeout=10))
    assert events[-1].WhichOneof("payload") == "completed", events[-1]
    return events[-1].completed.full_text


def _books(env):
    found = env.records.ListBooks(records_pb2.ListBooksRequest(), metadata=env.meta)
    return [(b.fields.title, b.fields.author, b.fields.finished_on) for b in found.books]


def _who(env):
    return Identity(user_id=env.user, timezone="UTC")


def _resolve(env, conversation_id, proposal_id):
    return asyncio.run(proposals.resolve(_who(env), conversation_id, proposal_id, "save",
                                         None))


def test_message_confirm_saved_asked_exact_answer(services):
    env = services
    conversation_id = db.create_conversation(env.user, "Books")["id"]

    # 1. A finished book makes one proposal and saves nothing.
    env.script.extend([
        _response(_call("transfer_to_books", instruction="Dune by Frank Herbert, yesterday")),
        _response(_call("propose_book_record", title="Dune", author="Frank Herbert",
                        date="yesterday")),
        _response(types.Part(text="📚 Book draft ready. Press Save on the card to keep it.")),
    ])
    _send(env, conversation_id, "I finished Dune by Frank Herbert yesterday", "r1")
    [card] = asyncio.run(proposals.list_pending(_who(env), conversation_id))
    assert card["type"] == "book"
    assert _books(env) == []

    # 2. Save: records holds exactly that book.
    saved = _resolve(env, conversation_id, card["proposal_id"])
    assert saved["status"] == "saved"
    assert _books(env) == [("Dune", "Frank Herbert", "2026-12-10")]

    # 3. A later question gets the exact answer, with no model call after the router.
    env.script.append(_response(_call(
        "transfer_to_book_question", instruction="books this month", period="this_month")))
    reply = _send(env, conversation_id, "Which books did I finish this month?", "r2")
    assert reply == EXPECTED
    assert env.script == []

    # 4. The same Save again: the card is gone and still one book.
    again = _resolve(env, conversation_id, card["proposal_id"])
    assert again["status"] == "refused" and again["message"] == "This draft is no longer pending."
    assert _books(env) == [("Dune", "Frank Herbert", "2026-12-10")]
