"""A reply keeps the Undo cards of what it changed, until the item changes."""

import json

import pytest

from backend.llm import runner as llm_runner

from backend.chat.grpc_test_support import make_user
from backend.chat import chat_service, db, memory_store, text_items
from backend.chat.test_chat_stream import (  # noqa: F401 (the fixture)
    _Context,
    _GeminiClient,
    _request,
    chat_setup,
)


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "changes.db"))
    monkeypatch.setenv("DATABASE_KEY", "changes-test-key")
    db.init_db()
    user = make_user("changes_user", "correct-horse")
    return user, db.create_conversation(user, "Changes")["id"]


def note_card(note_id, before=("Milk", "buy milk"), after=("Milk", "buy oat milk")):
    return {"tool": "update_note", "result": {
        "note_id": note_id, "title": after[0], "status": "📝 Note updated",
        "undo": {"before": {"title": before[0], "content": before[1]},
                 "after": {"title": after[0], "content": after[1]}},
    }}


UNDO_TASK_FIELDS = ("title", "due_at_utc", "legacy_due_date", "timezone")


def task_card(user, task_id):
    """An update card whose `after` is the task as it is now."""
    [task] = [t for t in db.get_tasks(user) if t["id"] == task_id]
    return {"tool": "update_task", "result": {
        "task_id": task_id, "title": task["title"], "status": "📅 Task deadline updated",
        "undo": {"before": {"title": task["title"], "due_at_utc": "", "legacy_due_date": "",
                            "timezone": "UTC"},
                 "after": {field: task[field] for field in UNDO_TASK_FIELDS}},
    }}


def deadline_task(user, title="Call Sam"):
    task_id = db.create_task(user, title)
    db.update_task_deadline(user, task_id, "2030-01-01 09:00")
    return task_id


def assistant_id(user, conversation):
    return [m for m in db.get_conversation_messages(user, conversation)
            if m["role"] == "assistant"][-1]["id"]


def saved_note(chat):
    user, conversation = chat
    note_id = db.save_note(user, "Milk", "buy oat milk")
    db.save_conversation(user, conversation, "change it", "Changed.", "r1",
                         changes=[note_card(note_id)])
    return note_id


def test_a_saved_reply_keeps_its_update_card(chat):
    user, conversation = chat
    note_id = saved_note(chat)
    reply = assistant_id(user, conversation)
    assert db.list_reply_changes(user, conversation) == {reply: [note_card(note_id)]}


def test_another_user_lists_no_cards(chat):
    user, conversation = chat
    saved_note(chat)
    other = make_user("other_user", "correct-horse")
    assert db.list_reply_changes(other, conversation) == {}


def test_a_sidebar_edit_drops_the_card(chat):
    user, conversation = chat
    note_id = saved_note(chat)
    db.update_note_idempotent(user, note_id, "Milk", "buy soy milk", "edit-1")
    assert db.list_reply_changes(user, conversation) == {}


def test_undo_drops_the_card(chat):
    user, conversation = chat
    note_id = saved_note(chat)
    # The card's Undo is the same PUT, with the old values.
    db.update_note_idempotent(user, note_id, "Milk", "buy milk", "undo-1")
    assert db.list_reply_changes(user, conversation) == {}


def test_deleting_the_item_drops_the_card(chat):
    user, conversation = chat
    note_id = saved_note(chat)
    db.delete_note(user, note_id)
    assert db.list_reply_changes(user, conversation) == {}


def test_a_memory_edit_drops_its_card_only(chat):
    user, conversation = chat
    note_id = db.save_note(user, "Milk", "buy oat milk")
    memory_id = memory_store.save_memory(user, "Diet", "vegan")
    memory_card = {"tool": "update_memory", "result": {
        "memory_id": memory_id, "status": "🧠 Memory updated",
        "undo": {"before": {"title": "Diet", "content": "vegetarian"},
                 "after": {"title": "Diet", "content": "vegan"}}}}
    db.save_conversation(user, conversation, "q", "a", "r1",
                         changes=[note_card(note_id), memory_card])
    memory_store.update_memory(user, memory_id, "Diet", "omnivore")
    reply = assistant_id(user, conversation)
    assert db.list_reply_changes(user, conversation) == {reply: [note_card(note_id)]}


def test_ticking_a_task_drops_its_card(chat):
    user, conversation = chat
    task_id = deadline_task(user)
    db.save_conversation(user, conversation, "q", "a", "r1", changes=[task_card(user, task_id)])
    assert db.list_reply_changes(user, conversation)
    db.complete_task_idempotent(user, task_id, "tick-1")
    assert db.list_reply_changes(user, conversation) == {}


@pytest.mark.parametrize("write", ["edit", "reopen", "delete", "clear"])
def test_every_task_write_drops_its_card(chat, write):
    user, conversation = chat
    task_id = deadline_task(user)
    db.save_conversation(user, conversation, "q", "a", "r1", changes=[task_card(user, task_id)])
    assert db.list_reply_changes(user, conversation)
    {
        "edit": lambda: db.edit_task_idempotent(user, task_id, "Call Kim", None, "k"),
        "reopen": lambda: db.reopen_task_idempotent(user, task_id, "k"),
        "delete": lambda: db.delete_task_idempotent(user, task_id, "k"),
        "clear": lambda: db.clear_tasks_idempotent(user, "k"),
    }[write]()
    assert db.list_reply_changes(user, conversation) == {}


def test_clearing_notes_drops_their_cards(chat):
    user, conversation = chat
    note_id = saved_note(chat)
    task_id = deadline_task(user)
    db.save_conversation(user, conversation, "q2", "a2", "r2", changes=[task_card(user, task_id)])
    db.clear_notes(user)
    reply = assistant_id(user, conversation)
    # The task's card stays: only notes were cleared.
    assert db.list_reply_changes(user, conversation) == {reply: [task_card(user, task_id)]}
    assert note_id


def test_one_item_keeps_only_its_newest_card(chat):
    user, conversation = chat
    note_id = db.save_note(user, "Milk", "buy rice milk")
    first = note_card(note_id)
    second = note_card(note_id, before=("Milk", "buy oat milk"), after=("Milk", "buy rice milk"))
    db.save_conversation(user, conversation, "q", "a", "r1", changes=[first, second])
    reply = assistant_id(user, conversation)
    assert db.list_reply_changes(user, conversation) == {reply: [second]}


def test_a_regenerated_reply_takes_over_the_cards(chat):
    user, conversation = chat
    note_id = saved_note(chat)
    first_reply = assistant_id(user, conversation)
    assert db.replace_assistant_response(user, conversation, first_reply, "A2", "r2")
    reply = assistant_id(user, conversation)
    assert db.list_reply_changes(user, conversation) == {reply: [note_card(note_id)]}


def test_a_regenerated_reply_adds_its_own_cards(chat):
    user, conversation = chat
    note_id = saved_note(chat)
    task_id = deadline_task(user)
    first_reply = assistant_id(user, conversation)
    assert db.replace_assistant_response(
        user, conversation, first_reply, "A2", "r2", changes=[task_card(user, task_id)])
    reply = assistant_id(user, conversation)
    assert db.list_reply_changes(user, conversation) == {
        reply: [note_card(note_id), task_card(user, task_id)]}


def test_an_edited_turn_stores_its_cards(chat):
    user, conversation = chat
    db.save_conversation(user, conversation, "q", "a", "r1")
    question = db.get_conversation_messages(user, conversation)[0]["id"]
    note_id = db.save_note(user, "Milk", "buy oat milk")
    assert db.replace_edited_turn(user, conversation, question, "q2", "a2", "r2",
                                  changes=[note_card(note_id)])
    reply = assistant_id(user, conversation)
    assert db.list_reply_changes(user, conversation) == {reply: [note_card(note_id)]}


def test_deleting_the_conversation_drops_the_cards(chat):
    user, conversation = chat
    saved_note(chat)
    db.delete_conversation(user, conversation)
    conn = db.get_connection()
    try:
        assert conn.execute("SELECT COUNT(*) FROM reply_changes").fetchone()[0] == 0
    finally:
        conn.close()


def test_existing_database_gets_the_table(chat):
    user, conversation = chat
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("DROP TABLE reply_changes")
    finally:
        conn.close()
    db.init_db()
    note_id = saved_note(chat)
    assert list(db.list_reply_changes(user, conversation).values()) == [[note_card(note_id)]]


# --------------------------------------------------------------------------- #
# The stream collects the turn's changes and saves them with the reply.
# --------------------------------------------------------------------------- #
def _turn(events, failure=None):
    async def run_turn_async(*args, **kwargs):
        for event in events:
            yield event
        if failure is not None:
            raise failure
    return run_turn_async


def _stream(chat_setup, monkeypatch, events, failure=None, **request):
    user_id, token, conversation_id, handler_for = chat_setup
    monkeypatch.setattr(llm_runner, "run_turn_async", _turn(events, failure))
    handler = handler_for(_GeminiClient([]))
    return list(handler.unary_stream(
        _request(conversation_id, mode="message", **request), _Context(token)))


def test_a_completed_reply_stores_the_turns_update_cards(chat_setup, monkeypatch):
    # Plan 2b: the web app stores them in records, next to the items.
    from backend.records import items, store, tasks, turn_creates

    user_id, _, conversation_id, _ = chat_setup
    store.init_db()
    note_id = items.save("note", user_id, "Milk", "buy oat milk", "n1")["id"]
    card = note_card(note_id)
    task = tasks.create(user_id, "Call Sam", "2030-01-01T09:00", "UTC", "t1")
    task_id = task["id"]
    undo = {"before": {"title": "Call Sam", "due_at_utc": "", "legacy_due_date": "",
                       "timezone": "UTC"},
            "after": {field: task[field] for field in UNDO_TASK_FIELDS}}
    bulk_entry = {"position": 2, "task_id": task_id, "title": "Call Sam",
                  "due_at_utc": "2030-01-01T09:00:00Z", "timezone": "UTC", "undo": undo}
    events = _stream(chat_setup, monkeypatch, [
        ("tool_result", "update_note", card["result"]),
        ("tool_result", "save_note", {"note_id": 3, "status": "📝 Note added"}),
        # A repeat of an item the user changed since: no Undo, never stored.
        ("tool_result", "save_memory", {"memory_id": 4, "changed_since": True}),
        ("tool_result", "create_tasks", {"added": [], "updated": [
            {"position": 1, "task_id": 6, "title": "Unchanged"}, bulk_entry]}),
        ("final", "Done."),
    ])
    assert events[-1].WhichOneof("payload") == "completed"
    reply = assistant_id(user_id, conversation_id)
    # A bulk revision is stored as a single update card of that one task.
    bulk_card = {"tool": "update_task", "result": {
        "task_id": task_id, "title": "Call Sam", "due_at_utc": "2030-01-01T09:00:00Z",
        "timezone": "UTC", "status": "📅 Task deadline updated", "undo": undo}}
    assert turn_creates.list_reply_changes(user_id, conversation_id) == {
        reply: [card, bulk_card]}
    assert db.list_reply_changes(user_id, conversation_id) == {}  # chat stores none
    json.dumps(bulk_card)


def test_a_stopped_or_failed_reply_stores_nothing(chat_setup, monkeypatch):
    user_id, token, conversation_id, handler_for = chat_setup
    note_id = db.save_note(user_id, "Milk", "buy oat milk")
    card = note_card(note_id)
    events = _stream(chat_setup, monkeypatch, [
        ("tool_result", "update_note", card["result"]), ("chunk", "Partial")],
        failure=RuntimeError("model unavailable"))
    assert events[-1].WhichOneof("payload") == "error"
    assert db.list_reply_changes(user_id, conversation_id) == {}

    # Stop: the stream ends quietly and the orchestrator saves the partial text.
    monkeypatch.setattr(llm_runner, "run_turn_async", _turn([
        ("tool_result", "update_note", card["result"]), ("chunk", "Partial"),
        ("chunk", "more")]))
    context = _Context(token)
    stream = handler_for(_GeminiClient([])).unary_stream(
        _request(conversation_id, mode="message", request_id="stop-1"), context)
    assert next(stream).WhichOneof("payload") == "started"
    assert next(stream).WhichOneof("payload") == "tool_result"
    context.cancel()
    assert list(stream) == []
    db.save_conversation(user_id, conversation_id, "Hello", "Partial", "stop-1",
                         stop_save=True)
    assert db.list_reply_changes(user_id, conversation_id) == {}


# --------------------------------------------------------------------------- #
# A card is stored only if the item still holds what the change wrote.
# --------------------------------------------------------------------------- #
def test_a_sidebar_edit_during_the_turn_stores_no_card(chat):
    user, conversation = chat
    note_id = db.save_note(user, "Milk", "buy milk")
    db.update_note_idempotent(user, note_id, "Milk", "buy oat milk", "tool-1")  # the tool
    db.update_note_idempotent(user, note_id, "Milk", "buy soy milk", "edit-1")  # the user
    db.save_conversation(user, conversation, "q", "a", "r1", changes=[note_card(note_id)])
    assert db.list_reply_changes(user, conversation) == {}


def test_a_task_changed_then_ticked_in_one_turn_stores_no_card(chat):
    user, conversation = chat
    task_id = db.create_task(user, "Call Sam")
    changed = db.update_task_deadline_idempotent(user, task_id, "2030-01-01 09:00", "t-1")
    card = {"tool": "update_task", "result": {
        "task_id": task_id, "title": "Call Sam", "status": "📅 Task deadline updated",
        "undo": {"before": {"title": "Call Sam", "due_at_utc": "", "legacy_due_date": "",
                            "timezone": "UTC"},
                 "after": {field: changed[field] for field in
                           ("title", "due_at_utc", "legacy_due_date", "timezone")}}}}
    db.complete_task_idempotent(user, task_id, "tick-1")
    db.save_conversation(user, conversation, "q", "a", "r1", changes=[card])
    assert db.list_reply_changes(user, conversation) == {}


def test_a_task_still_as_changed_keeps_its_card(chat):
    user, conversation = chat
    task_id = db.create_task(user, "Call Sam")
    changed = db.update_task_deadline_idempotent(user, task_id, "2030-01-01 09:00", "t-1")
    card = {"tool": "update_task", "result": {
        "task_id": task_id, "title": "Call Sam", "status": "📅 Task deadline updated",
        "undo": {"before": {"title": "Call Sam", "due_at_utc": "", "legacy_due_date": "",
                            "timezone": "UTC"},
                 "after": {field: changed[field] for field in
                           ("title", "due_at_utc", "legacy_due_date", "timezone")}}}}
    db.save_conversation(user, conversation, "q", "a", "r1", changes=[card])
    assert list(db.list_reply_changes(user, conversation).values()) == [[card]]


def test_get_conversation_lists_the_cards_with_the_messages(chat, monkeypatch):
    import asyncio

    user, conversation = chat
    note_id = saved_note(chat)
    reply = assistant_id(user, conversation)
    monkeypatch.setattr(chat_service, "current_user_id", lambda: user)
    servicer = chat_service.ChatServicer()

    response = asyncio.run(servicer.GetConversation(
        chat_service.chat_pb2.GetConversationRequest(conversation_id=conversation),
        None,
    ))

    cards = {m.message_id: [json.loads(c) for c in m.change_cards_json]
             for m in response.messages}
    assert cards == {
        next(m.message_id for m in response.messages if m.role == "user"): [],
        reply: [note_card(note_id)],
    }


def test_a_corrupt_card_row_is_skipped_with_a_warning(chat, caplog):
    user, conversation = chat
    note_id = saved_note(chat)
    second = db.save_note(user, "Bread", "rye")
    db.save_conversation(user, conversation, "more", "Done.", "r2",
                         changes=[note_card(second, ("Bread", "white"), ("Bread", "rye"))])
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("UPDATE reply_changes SET card_json = '{not json' WHERE item_id = ?",
                         (note_id,))
    finally:
        conn.close()
    with caplog.at_level("WARNING", logger="backend.chat.db"):
        cards = db.list_reply_changes(user, conversation)
    assert [card["result"]["note_id"] for found in cards.values() for card in found] == [second]
    [record] = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "JSONDecodeError" in record.getMessage()
    assert "not json" not in record.getMessage()


def test_an_edit_moves_the_standing_cards_of_removed_replies_to_the_new_reply(chat):
    user, conversation = chat
    db.save_conversation(user, conversation, "q", "a", "r0")
    question = db.get_conversation_messages(user, conversation)[0]["id"]
    note_id = saved_note(chat)  # a later turn, which the edit removes
    task_id = deadline_task(user)
    assert db.replace_edited_turn(user, conversation, question, "q2", "a2", "r3",
                                  changes=[task_card(user, task_id)])
    reply = assistant_id(user, conversation)
    assert db.list_reply_changes(user, conversation) == {
        reply: [note_card(note_id), task_card(user, task_id)]}


def test_an_edit_keeps_its_own_newer_card_for_a_moved_item(chat):
    user, conversation = chat
    db.save_conversation(user, conversation, "q", "a", "r0")
    question = db.get_conversation_messages(user, conversation)[0]["id"]
    note_id = saved_note(chat)
    db.update_note(user, note_id, "Milk", "buy goat milk")
    newer = note_card(note_id, ("Milk", "buy oat milk"), ("Milk", "buy goat milk"))
    assert db.replace_edited_turn(user, conversation, question, "q2", "a2", "r3",
                                  changes=[newer])
    reply = assistant_id(user, conversation)
    assert db.list_reply_changes(user, conversation) == {reply: [newer]}


# --------------------------------------------------------------------------- #
# Undo is compare-and-set: it carries the card's `undo.after` as `expected`.
# --------------------------------------------------------------------------- #
def test_an_undo_with_the_expected_text_writes_back(chat):
    user, _ = chat
    note_id = db.save_note(user, "Milk", "buy oat milk")
    result = db.update_note_idempotent(user, note_id, "Milk", "buy milk", "",
                                       expected={"title": "Milk", "content": "buy oat milk"})
    assert result["found"] and result["content"] == "buy milk"


def test_an_undo_refuses_a_note_changed_since(chat):
    user, conversation = chat
    note_id = saved_note(chat)
    db.update_note(user, note_id, "Milk", "my own text")
    with pytest.raises(db.StaleVersion) as error:
        db.update_note_idempotent(user, note_id, "Milk", "buy milk", "undo-1",
                                  expected={"title": "Milk", "content": "buy oat milk"})
    assert str(error.value) == db.CHANGED_SINCE
    [note] = [n for n in db.search_notes(user, "") if n["id"] == note_id]
    assert note["content"] == "my own text"


def test_an_undo_refuses_a_memory_changed_since(chat):
    user, _ = chat
    memory_id = memory_store.save_memory(user, "Style", "short answers")
    memory_store.update_memory(user, memory_id, "Style", "long answers")
    with pytest.raises(db.StaleVersion):
        memory_store.update_memory_idempotent(
            user, memory_id, "Style", "medium", "",
            expected={"title": "Style", "content": "short answers"})
    assert memory_store.update_memory_idempotent(
        user, memory_id, "Style", "medium", "",
        expected={"title": "Style", "content": "long answers"})["found"]


def test_a_sidebar_edit_without_expected_still_wins(chat):
    user, _ = chat
    note_id = db.save_note(user, "Milk", "buy oat milk")
    db.update_note(user, note_id, "Milk", "changed")
    assert db.update_note_idempotent(user, note_id, "Milk", "mine", "")["found"]


def _expected_task(user, task_id):
    [task] = [t for t in db.get_tasks(user) if t["id"] == task_id]
    return {field: task[field] for field in UNDO_TASK_FIELDS}


def test_an_undo_with_the_expected_task_writes_back(chat):
    user, _ = chat
    task_id = deadline_task(user)
    result = db.edit_task_idempotent(user, task_id, "Call Sam", "", "undo-1",
                                     expected=_expected_task(user, task_id))
    assert result["found"] and not result["due_at_utc"]


def test_an_undo_with_no_deadline_expected_matches_a_task_without_one(chat):
    user, _ = chat
    task_id = db.create_task(user, "Call Sam")
    expected = {"title": "Call Sam", "due_at_utc": "", "legacy_due_date": ""}
    assert db.edit_task_idempotent(user, task_id, "Call Bo", None, "u1",
                                   expected=expected)["found"]


def test_an_undo_refuses_a_task_changed_since(chat):
    user, _ = chat
    task_id = deadline_task(user)
    expected = _expected_task(user, task_id)
    db.update_task_deadline(user, task_id, "2031-05-05 10:00")
    with pytest.raises(db.StaleVersion):
        db.edit_task_idempotent(user, task_id, "Call Sam", "", "undo-1", expected=expected)
    assert _expected_task(user, task_id)["due_at_utc"].startswith("2031")


def test_an_undo_refuses_a_task_done_since(chat):
    user, _ = chat
    task_id = deadline_task(user)
    expected = _expected_task(user, task_id)
    db.complete_task(user, task_id)
    with pytest.raises(db.StaleVersion):
        db.edit_task_idempotent(user, task_id, "Call Sam", "", "undo-1", expected=expected)
    assert _expected_task(user, task_id)["due_at_utc"]


def test_a_refused_undo_writes_nothing_and_frees_its_key(chat):
    """A refusal rolls back: nothing is written, the retry key stays free."""
    user, _ = chat
    note_id = db.save_note(user, "Milk", "changed")
    with pytest.raises(db.StaleVersion):
        db.update_note_idempotent(user, note_id, "Milk", "old", "undo-k",
                                  expected={"title": "Milk", "content": "buy oat milk"})
    assert db.update_note_idempotent(user, note_id, "Milk", "old", "undo-k",
                                     expected={"title": "Milk", "content": "changed"})["found"]
