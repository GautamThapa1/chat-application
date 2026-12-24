"""A new chat is named by Gemini after its first real reply, in the background."""

import asyncio
import json
from types import SimpleNamespace

import grpc
import pytest

from backend.chat import db, usage_store
from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2, chat_pb2_grpc
from backend.llm import chat_title
from backend.llm.fake_async import as_async_client
from backend.orchestrator import turns, websocket
from backend.orchestrator.grpc_session import Identity
from backend.chat.test_chat_stream_integration import _chunk
from tests.orchestrator.test_turns import chat  # noqa: F401
from tests.records_inprocess import records_stubs


class Gemini:
    """Answers the chat with `reply` and the naming call with `named`."""

    def __init__(self, named='{"title": "Weekly budget plan"}', reply="Here is a plan."):
        self.models, self.named, self.reply, self.naming = self, named, reply, []

    def count_tokens(self, **_):
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, *, model, contents, config):
        if config is chat_title.CONFIG:
            self.naming.append(json.loads(contents[0].parts[0].text))
            if isinstance(self.named, Exception):
                raise self.named
            return iter([_chunk(self.named)])
        return iter([_chunk(self.reply)])


def send(chat, gemini, conversation, message, request_id="r1", **fields):  # noqa: F811
    user_id, _, port, sync_stub = chat
    told = []

    async def on_title(user, conversation_id, title):
        told.append((user, conversation_id, title))

    async def go():
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            runner = turns.TurnRunner(
                chat_aio=chat_pb2_grpc.ChatServiceStub(channel), chat_sync=sync_stub,
                gemini_client=gemini, gemini_aio=as_async_client(gemini), model="m",
                on_title=on_title, **records_stubs())
            events = [e.WhichOneof("payload") async for e in runner.stream(
                chat_pb2.ChatTurnRequest(conversation_id=conversation, message=message,
                                         request_id=request_id, **fields),
                Identity(user_id=user_id, timezone="UTC"))]
            await runner.drain()
            return events
    return asyncio.run(go()), told


def title(user_id, conversation):
    return db.get_conversation(user_id, conversation)["title"]


def test_a_new_chat_is_named_after_its_first_reply(chat, caplog):  # noqa: F811
    user_id = chat[0]
    new = db.create_conversation(user_id)["id"]
    gemini = Gemini()
    caplog.set_level("INFO")
    events, told = send(chat, gemini, new, "hey can you help me sort out my money SECRET-MARKER")
    assert events[-1] == "completed"
    assert title(user_id, new) == "Weekly budget plan"
    assert told == [(user_id, new, "Weekly budget plan")]
    assert gemini.naming == [{"message": "hey can you help me sort out my money SECRET-MARKER",
                              "reply": "Here is a plan."}]
    assert "SECRET-MARKER" not in caplog.text and "Weekly budget" not in caplog.text
    # Named once: the next message makes no naming call. Both turns' calls are counted.
    send(chat, gemini, new, "and next month?", "r2")
    assert len(gemini.naming) == 1 and title(user_id, new) == "Weekly budget plan"
    [row] = [u for u in usage_store.report(1)["users"] if u["user_id"] == user_id]
    assert row["model_calls"] == 3


def test_a_greeting_waits_for_a_real_message(chat):  # noqa: F811
    user_id = chat[0]
    new = db.create_conversation(user_id)["id"]
    gemini = Gemini()
    send(chat, gemini, new, "hello!")
    assert gemini.naming == [] and title(user_id, new) == "Hello"
    send(chat, gemini, new, "plan my budget", "r2")
    assert title(user_id, new) == "Weekly budget plan"


@pytest.mark.parametrize("named", [
    RuntimeError("SECRET-MARKER"), "not json", '{"title": ""}', '{"title": 5}', '["x"]'])
def test_a_failed_naming_keeps_the_first_title_and_the_reply(chat, named, caplog):  # noqa: F811
    user_id = chat[0]
    new = db.create_conversation(user_id)["id"]
    events, told = send(chat, Gemini(named), new, "plan my budget")
    assert events[-1] == "completed" and told == []
    assert title(user_id, new) == "Plan my budget"
    assert "SECRET-MARKER" not in caplog.text


def test_a_chat_that_never_finds_a_topic_stops_asking(chat):  # noqa: F811
    new = db.create_conversation(chat[0])["id"]
    gemini = Gemini('{"title": ""}')
    for n in range(6):
        send(chat, gemini, new, f"hmm {n}", f"r{n}")
    assert len(gemini.naming) == turns.NAMING_TRIES


def test_a_chat_named_before_keeps_its_title(chat):  # noqa: F811
    user_id, conversation, _, _ = chat  # created as "Chat"
    gemini = Gemini()
    send(chat, gemini, conversation, "plan my budget")
    assert gemini.naming == [] and title(user_id, conversation) == "Chat"


def test_only_the_owner_can_name_a_chat_and_only_once(chat):  # noqa: F811
    user_id, _, _, stub = chat
    from backend.orchestrator.grpc_session import internal_metadata

    new = db.create_conversation(user_id)["id"]
    db.save_conversation(user_id, new, "plan", "ok", "r")
    other = make_user("other_namer", "x")

    def name(who, value):
        return stub.NameConversation(
            chat_pb2.NameConversationRequest(conversation_id=new, title=value),
            metadata=internal_metadata(who, "UTC")).applied

    assert name(other, "Stolen") is False
    with pytest.raises(grpc.RpcError) as error:
        name(user_id, "  ")
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert name(user_id, "Mine") is True and name(user_id, "Again") is False
    assert title(user_id, new) == "Mine"


def test_an_old_database_keeps_its_titles(chat):  # noqa: F811
    user_id = chat[0]
    conn = db.get_connection()
    with conn:
        conn.execute("ALTER TABLE conversations DROP COLUMN title_pending")
    conn.close()
    db.init_db()
    old = db.create_conversation(user_id, "Old one")["id"]
    assert db.name_conversation(user_id, old, "New name") is False


@pytest.mark.parametrize("raw, clean", [
    ('  "Trip to Pokhara."  ', "Trip to Pokhara"), ("**Budget** `plan`", "Budget plan"),
    ("Two\nlines", "Two lines"), ("C# and .NET 9", "C# and .NET 9"), ("a\u202eb\x00", "ab"),
    ("word " * 30, "word word word word word word word word word…"), ("...", ""),
])
def test_a_title_is_one_short_plain_line(raw, clean):
    assert chat_title.cleaned(raw) == clean


def test_the_browser_is_told_the_title(monkeypatch):
    sent = []

    async def broadcast(user_id, event):
        sent.append((user_id, event))

    monkeypatch.setattr(websocket.hub, "broadcast", broadcast)
    asyncio.run(websocket.announce_title(7, 3, "Budget"))
    assert sent == [(7, {"type": "title", "conversation_id": 3, "title": "Budget"})]
