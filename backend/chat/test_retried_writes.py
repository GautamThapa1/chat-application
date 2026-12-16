"""Resending or editing a request must not create the same item twice."""

from tests import records_data
from tests import records_inprocess as rec
import pytest
from google.genai import types

from backend.chat.grpc_test_support import make_user
from backend.chat import db
from backend.llm.gemini_chat import dispatch_tool_call
from backend.chat.test_chat_stream import (  # noqa: F401 - fixture
    _chunk, _Context, _GeminiClient, _request, chat_setup,
)
from backend.llm.turn_control import TurnControl

CREATES = {
    "save_note": {"title": "Milk", "content": "Buy milk"},
    "save_memory": {"title": "Style", "content": "Short answers"},
    "create_task": {"title": "Report", "due_at_local": "2099-01-01"},
}


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "retry.db"))
    monkeypatch.setenv("DATABASE_KEY", "retry-test-key")
    db.init_db()
    return make_user("retry_user", "correct-horse")


def call(user_id, name, args, anchor, conversation=1, request="r1", control=None):
    return dispatch_tool_call(
        name, args, user_id,
        user_message="m", history=[], confirmation_token="t",
        idempotency_key=f"{request}:0:0",
        control=control or TurnControl(conversation_id=conversation, turn_anchor=anchor),
    ).response


def count(user_id, name):
    if name == "save_note":
        return len(records_data.search_notes(user_id, ""))
    if name == "save_memory":
        return records_data.list_memories(user_id)[1]
    return len(records_data.get_tasks(user_id))


@pytest.mark.parametrize("name", CREATES)
def test_a_retry_returns_the_first_result_and_creates_nothing(user, name):
    first = call(user, name, CREATES[name], anchor=4, request="first")
    again = call(user, name, CREATES[name], anchor=4, request="second")
    assert again == first or again["title"] == first["title"]
    assert count(user, name) == 1


@pytest.mark.parametrize("name", CREATES)
@pytest.mark.parametrize("change", [
    {"anchor": 6}, {"conversation": 2},
], ids=["history moved on", "other conversation"])
def test_a_new_turn_creates_again(user, name, change):
    call(user, name, CREATES[name], anchor=4)
    call(user, name, CREATES[name], **{"anchor": 4, "request": "r2", **change})
    assert count(user, name) == 2


def test_different_arguments_in_one_turn_create_separate_items(user):
    turn = TurnControl(conversation_id=1, turn_anchor=4)
    call(user, "save_note", {"title": "Milk", "content": "Buy milk"}, anchor=4, control=turn)
    call(user, "save_note", {"title": "Eggs", "content": "Buy eggs"}, anchor=4, control=turn)
    assert count(user, "save_note") == 2


def delete_all(user_id, name):
    if name == "save_note":
        assert records_data.delete_note(user_id, records_data.search_notes(user_id, "")[0]["id"])
    elif name == "save_memory":
        assert records_data.delete_memory(user_id, records_data.list_memories(user_id)[0][0]["id"])
    else:
        assert records_data.delete_task(user_id, records_data.get_tasks(user_id)[0]["id"])


@pytest.mark.parametrize("name", CREATES)
def test_a_retry_after_the_item_was_deleted_creates_it_again(user, name):
    call(user, name, CREATES[name], anchor=4)
    delete_all(user, name)
    call(user, name, CREATES[name], anchor=4, request="r2")
    assert count(user, name) == 1


@pytest.mark.parametrize("name", ["save_note", "create_task"], ids=["notes", "tasks"])
def test_a_retry_after_clearing_creates_again(user, name):
    call(user, name, CREATES[name], anchor=4)
    if name == "save_note":
        records_data._items().clear("note", user, "clear-key")
    else:
        records_data._tasks().clear(user, "clear-key")
    call(user, name, CREATES[name], anchor=4, request="r2")
    assert count(user, name) == 1


def test_turn_anchor_is_the_last_saved_message_before_the_prompt(user):
    chat = db.create_conversation(user, "Anchor")["id"]
    assert db.turn_anchor(user, chat) == 0
    db.save_conversation(user, chat, "one", "answer one")
    db.save_conversation(user, chat, "two", "answer two")
    ids = [m["id"] for m in db.get_conversation_messages(user, chat)]
    assert db.turn_anchor(user, chat) == ids[3]
    # Editing the second prompt branches from the same point as sending it did.
    assert db.turn_anchor(user, chat, before_message_id=ids[2]) == ids[1]
    assert db.turn_anchor(user, chat, before_message_id=ids[0]) == 0


def _save_note_call():
    part = types.Part.from_function_call(name="save_note", args=CREATES["save_note"])
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))]
    )


def test_resending_after_a_failed_reply_saves_the_note_once(chat_setup):
    user_id, token, chat, handler_for = chat_setup

    def send(request_id, second_reply):
        client = _GeminiClient([], calls=[[_save_note_call()], second_reply])
        events = list(handler_for(client).unary_stream(
            _request(chat, message="note: milk", request_id=request_id, mode="message"),
            _Context(token)))
        return events[-1].WhichOneof("payload")

    assert send("first", []) == "error"  # empty reply after the tool
    assert send("second", [_chunk("Saved.")]) == "completed"
    assert len(rec.notes(user_id)) == 1
