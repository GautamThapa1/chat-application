"""A turn run by the orchestrator (backend/orchestrator/turns.py) against a real
chat server: the same events StreamMessage sent, and the turn saved in chat."""

from tests import records_data
import asyncio
import json
import socket

import grpc
import pytest

from backend.chat import db
from backend.chat.chat_service import create_server
from backend.chat.grpc_test_support import ThreadedServer, make_user
from backend.chat.test_chat_stream_integration import (
    _chunk, _Client, _text_response, _tool_call,
)
from backend.generated import chat_pb2, chat_pb2_grpc, records_pb2_grpc
from backend.llm.fake_async import as_async_client
from backend.orchestrator import turns
from tests.records_inprocess import records_stubs
from backend.orchestrator.grpc_session import Identity

from backend.orchestrator import records_client as _records_client

# Captured at import, before the test setup lets helpers call records freely.
_REAL_RECORDS_METADATA = _records_client._metadata


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setenv("DATABASE_KEY", "turns-test-key")
    db.init_db()
    user_id = make_user("turn_user", "x")
    conversation = db.create_conversation(user_id, "Chat")["id"]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = ThreadedServer(lambda: create_server(port=port, host="127.0.0.1"))
    sync_channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    grpc.channel_ready_future(sync_channel).result(timeout=5)
    yield user_id, conversation, port, chat_pb2_grpc.ChatServiceStub(sync_channel)
    sync_channel.close()
    server.stop()


def run_turn(chat, client, records=None, **fields):
    user_id, conversation, port, sync_stub = chat
    request = chat_pb2.ChatTurnRequest(conversation_id=fields.pop("conversation_id", conversation), message=fields.pop("message", "Hello"),
                                       request_id=fields.pop("request_id", "req-1"), **fields)

    async def go():
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel, \
                grpc.aio.insecure_channel(
                    f"127.0.0.1:{records.port if records else port}") as records_channel:
            runner = turns.TurnRunner(
                chat_aio=chat_pb2_grpc.ChatServiceStub(channel), chat_sync=sync_stub,
                gemini_client=client, gemini_aio=as_async_client(client), model="test-model",
                **({"records_aio": records_pb2_grpc.RecordsServiceStub(records_channel),
                    "records_sync": records} if records else records_stubs()))
            return [event async for event in runner.stream(
                request, Identity(user_id=user_id, timezone="UTC"))]

    return asyncio.run(go())


def _messages(user_id, conversation):
    return [(m["role"], m["content"]) for m in db.get_conversation_messages(user_id, conversation)]


def test_a_turn_runs_in_the_orchestrator_and_saves_through_chat(chat):
    user_id, conversation, _, _ = chat
    events = run_turn(chat, _Client([_chunk("Hello "), _chunk("there.")]))
    assert [e.WhichOneof("payload") for e in events] == ["started", "chunk", "chunk", "completed"]
    assert [(e.chunk.content, e.chunk.offset) for e in events[1:3]] == [("Hello ", 0),
                                                                       ("there.", 6)]
    assert events[-1].completed.full_text == "Hello there."
    assert _messages(user_id, conversation) == [("user", "Hello"), ("assistant", "Hello there.")]


def test_a_missing_conversation_is_rejected_as_not_found(chat):
    with pytest.raises(turns.TurnRejected) as error:
        run_turn(chat, _Client([_chunk("x")]), conversation_id=999)
    assert error.value.code() == grpc.StatusCode.NOT_FOUND


def test_a_failed_turn_saves_nothing_and_ends_with_an_error(chat):
    user_id, conversation, _, _ = chat
    events = run_turn(chat, _Client([]))  # no text at all
    assert events[-1].WhichOneof("payload") in ("error", "completed")
    if events[-1].WhichOneof("payload") == "error":
        assert _messages(user_id, conversation) == []


def test_turns_beyond_the_limit_are_refused_as_resource_exhausted(chat):
    user_id, conversation, port, sync_stub = chat

    async def go():
        runner = turns.TurnRunner(chat_aio=None, chat_sync=sync_stub, gemini_client=None,
                                  gemini_aio=None, model="m", max_concurrent_turns=1)
        await runner._slots.acquire()  # one turn is running
        request = chat_pb2.ChatTurnRequest(conversation_id=conversation, message="hi",
                                           request_id="r")
        with pytest.raises(turns.TurnRejected) as error:
            [e async for e in runner.stream(request, Identity(user_id=user_id,
                                                              timezone="UTC"))]
        return error.value.code()

    assert asyncio.run(go()) == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert turns.MAX_CONCURRENT_TURNS == 40


def test_a_turn_reaches_records_through_the_web_apps_own_port(chat, monkeypatch):
    """In production the library's records port is RecordsAdapter, which takes
    the user from the running turn; it must work inside a real turn."""
    from backend.llm import ports
    from backend.llm.graph import book_question
    from backend.orchestrator import records_client
    from backend.orchestrator.llm_ports import RecordsAdapter

    user_id, _, _, _ = chat
    asked = []
    real = _REAL_RECORDS_METADATA  # enforces the turn's identity
    monkeypatch.setattr(records_client.RecordsClient, "books_enabled",
                        lambda self, user: (real(user), asked.append(user))[1] or False)
    monkeypatch.setattr(ports, "_records", RecordsAdapter())
    book_question._cache.clear()

    events = run_turn(chat, _Client([_chunk("Hi.")]), request_id="records-req")

    assert events[-1].WhichOneof("payload") == "completed"
    assert asked == [user_id]


# --------------------------------------------------------------------------- #
# Plan 2b: items live in records, and so do a saved reply's Undo cards.
# --------------------------------------------------------------------------- #
def _fixed_events(monkeypatch, events):
    async def fake_turn(*args, **kwargs):
        for event in events:
            yield event
    monkeypatch.setattr(turns.runner, "run_turn_async", fake_turn)


def _note_card(note_id):
    return {"tool": "update_note", "result": {
        "note_id": note_id, "status": "📝 Note updated",
        "undo": {"before": {"title": "Boiler", "content": "May"},
                 "after": {"title": "Boiler", "content": "June"}}}}


def _changed_note(user_id, n=1):
    from backend.records import items
    note = items.save("note", user_id, "Boiler", "May", f"s{n}")
    items.update("note", user_id, note["id"], "Boiler", "June", f"u{n}")
    return note["id"]


def _assistant_ids(user_id, conversation):
    return [m["id"] for m in db.get_conversation_messages(user_id, conversation)
            if m["role"] == "assistant"]


def test_a_tool_call_writes_to_records(chat, records_runtime):
    from backend.records import items
    user_id, _, _, _ = chat
    client = _Client([_tool_call("save_note", {"title": "Plan", "content": "Ship chat"})],
                     generated=[_text_response("I saved the plan.")])
    events = run_turn(chat, client, records=records_runtime, request_id="note-req")
    results = [e.tool_result for e in events if e.WhichOneof("payload") == "tool_result"]
    assert [r.tool for r in results] == ["save_note"]
    assert json.loads(results[0].result_json)["title"] == "Plan"
    assert events[-1].completed.full_text == 'I saved the plan.\n\n- Note "Plan" added'
    assert [n["title"] for n in items.search("note", user_id, "")] == ["Plan"]


def test_a_status_is_sent_but_not_part_of_the_reply(chat, monkeypatch):
    user_id, conversation, _, _ = chat
    _fixed_events(monkeypatch, [("status", "reading", 4), ("chunk", "Done.")])
    events = run_turn(chat, _Client([]))
    assert [(e.status.step, e.status.count) for e in events
            if e.WhichOneof("payload") == "status"] == [("reading", 4)]
    assert events[-1].completed.full_text == "Done."
    assert db.get_conversation_messages(user_id, conversation)[-1]["content"] == "Done."


def test_a_saved_reply_keeps_its_cards_after_reload(chat, records_runtime, monkeypatch):
    from backend.records import turn_creates
    user_id, conversation, _, _ = chat
    note_id = _changed_note(user_id)
    _fixed_events(monkeypatch, [("tool_result", "update_note", _note_card(note_id)["result"]),
                                ("chunk", "Changed it.")])
    events = run_turn(chat, _Client([]), records=records_runtime)
    assert events[-1].WhichOneof("payload") == "completed"
    reply = _assistant_ids(user_id, conversation)[-1]
    assert turn_creates.list_reply_changes(user_id, conversation) == {
        reply: [_note_card(note_id)]}


def test_edit_moves_cards_and_regenerate_drops_removed_replies_cards(
        chat, records_runtime, monkeypatch):
    from backend.records import turn_creates
    user_id, conversation, _, _ = chat
    note_id = _changed_note(user_id)
    _fixed_events(monkeypatch, [("tool_result", "update_note", _note_card(note_id)["result"]),
                                ("chunk", "First.")])
    run_turn(chat, _Client([]), records=records_runtime, request_id="r1")
    _fixed_events(monkeypatch, [("chunk", "Second.")])
    run_turn(chat, _Client([]), records=records_runtime, request_id="r2", message="Again")
    first_user = [m["id"] for m in db.get_conversation_messages(user_id, conversation)
                  if m["role"] == "user"][0]

    # Editing the first message removes both replies: its cards move to the new one.
    _fixed_events(monkeypatch, [("chunk", "Edited.")])
    run_turn(chat, _Client([]), records=records_runtime, request_id="r3", mode="edit",
             message="Hello again", message_id=first_user)
    reply = _assistant_ids(user_id, conversation)[-1]
    assert turn_creates.list_reply_changes(user_id, conversation) == {
        reply: [_note_card(note_id)]}

    # A regenerate of an earlier reply drops the cards of the replies it removes.
    other_id = _changed_note(user_id, 2)
    _fixed_events(monkeypatch, [("tool_result", "update_note", _note_card(other_id)["result"]),
                                ("chunk", "Third.")])
    run_turn(chat, _Client([]), records=records_runtime, request_id="r4", message="More")
    assert len(turn_creates.list_reply_changes(user_id, conversation)) == 2
    first_reply = _assistant_ids(user_id, conversation)[0]
    _fixed_events(monkeypatch, [("chunk", "Regenerated.")])
    run_turn(chat, _Client([]), records=records_runtime, request_id="r5", mode="regenerate",
             assistant_message_id=first_reply)
    assert turn_creates.list_reply_changes(user_id, conversation) == {
        first_reply: [_note_card(note_id)]}


def test_a_turns_model_calls_are_counted_for_the_user(chat):
    from backend.chat import usage_store

    user_id = chat[0]
    run_turn(chat, _Client([_chunk("Hi.")]))
    [mine] = usage_store.report(1)["users"]
    assert (mine["user_id"], mine["messages"], mine["model_calls"]) == (user_id, 1, 1)


def test_a_message_over_the_daily_limit_is_refused_before_the_model(chat, monkeypatch):
    monkeypatch.setenv("DAILY_MESSAGE_LIMIT", "1")
    monkeypatch.setenv("ADMIN_USER_IDS", "")  # .env must not decide who is admin here
    user_id, conversation = chat[0], chat[1]
    client = _Client([_chunk("Hi.")])
    run_turn(chat, client)
    with pytest.raises(turns.TurnRejected) as refused:
        run_turn(chat, _Client(), request_id="req-2", message="Again")
    assert refused.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    assert "1 message" in refused.value.details()
    assert [text for _, text in _messages(user_id, conversation)] == ["Hello", "Hi."]
    # An admin is not limited.
    monkeypatch.setenv("ADMIN_USER_IDS", str(user_id))
    run_turn(chat, _Client([_chunk("Yes.")]), request_id="req-3", message="Once more")


def test_a_blocked_user_cannot_use_the_assistant(chat):
    from backend.chat import usage_store

    usage_store.set_blocked(chat[0], True)
    with pytest.raises(turns.TurnRejected) as refused:
        run_turn(chat, _Client())
    assert "blocked" in refused.value.details()
    assert _messages(chat[0], chat[1]) == []


def test_running_turns_are_counted(chat, monkeypatch):
    seen = []

    async def fake_turn(*args, **kwargs):
        seen.append(runners[0].active_turns)
        yield ("chunk", "Hi.")

    runners, real = [], turns.TurnRunner.__init__

    def noting(self, **kwargs):
        runners.append(self)
        real(self, **kwargs)

    monkeypatch.setattr(turns.TurnRunner, "__init__", noting)
    monkeypatch.setattr(turns.runner, "run_turn_async", fake_turn)
    run_turn(chat, _Client())
    assert seen == [1] and runners[0].active_turns == 0
