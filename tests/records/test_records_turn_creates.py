"""Turn-keyed creates and lasting Undo cards in records (plan 2b, task 3)."""

import json

import grpc
import pytest

from backend.generated import records_pb2
from backend.records import items, store, tasks, turn_creates
from tests.records.conftest import code_of

USER, OTHER = 7, 8
ZONE = "UTC"
CHAT, REPLY, LATER = 3, 41, 43


def create(kind="note", key="turn:abc:1", claimed=(), **fields):
    fields = fields or ({"title": "Plan", "content": "Ship chat"} if kind != "task"
                        else {"title": "Pay rent", "due_at_local": "2030-01-15"})
    return turn_creates.turn_create(USER, kind, key, fields, [list(c) for c in claimed], ZONE)


def test_same_slot_same_values_returns_item(records_db):
    first = create()
    again = create()
    assert first["outcome"] == "created" and again["outcome"] == "repeated"
    assert again["item"]["id"] == first["item"]["id"]
    assert items.list_page("note", USER)[1] == 1


def test_changed_since_returns_current_values(records_db):
    first = create()
    items.update("note", USER, first["item"]["id"], "Plan", "edited by the user", "u")
    again = create()
    assert again["item"]["content"] == "edited by the user" and again["item"]["changed_since"]


def test_reworded_rerun_revises_with_undo(records_db):
    first = create()
    revised = create(title="Plan", content="Ship chat on Friday")
    assert revised["outcome"] == "revised" and revised["item"]["id"] == first["item"]["id"]
    assert revised["item"]["before"] == {"title": "Plan", "content": "Ship chat"}


def test_claimed_item_is_not_returned_twice(records_db):
    # Same values on another slot of the turn: the item this turn already
    # returned is not returned again (identical calls reuse one slot instead).
    first = create()
    second = create(key="turn:abc:2", claimed=first["claimed"])
    assert second["outcome"] == "created" and second["item"]["id"] != first["item"]["id"]


def test_deleted_item_drops_its_turn_keys(records_db):
    first = create()
    items.delete("note", USER, first["item"]["id"], "d")
    again = create()
    assert again["outcome"] == "created" and again["item"]["id"] != first["item"]["id"]


def test_a_task_create_reads_the_timezone(records_db):
    made = turn_creates.turn_create(USER, "task", "turn:t:1",
                                    {"title": "Pay rent", "due_at_local": "2030-01-15"},
                                    [], "Asia/Kathmandu")
    assert made["item"]["due_at_utc"] == "2030-01-15T03:15:00Z"


def test_bad_turn_keys_and_kinds_are_refused(records_db):
    for key in ("sidebar:1", "turn:abc:x", "turn:abc"):
        with pytest.raises(store.InvalidInput):
            create(key=key)
    with pytest.raises(store.InvalidInput):
        turn_creates.turn_create(USER, "journal", "turn:a:1", {}, [], ZONE)
    with pytest.raises(store.InvalidInput):
        create(claimed=[[1, 2, 3]])


# --- Lasting cards --------------------------------------------------------------

def _note_card(note_id, before, after):
    return {"tool": "update_note", "result": {
        "note_id": note_id, "status": "📝 Note updated",
        "undo": {"before": before, "after": after}}}


def _task_card(task):
    after = {k: task[k] for k in ("title", "due_at_utc", "legacy_due_date")}
    return {"tool": "update_task", "result": {
        "task_id": task["id"], "undo": {"before": after, "after": after}}}


def _cards():
    return turn_creates.list_reply_changes(USER, CHAT)


def _note_with_card(n=1):
    note = items.save("note", USER, "Boiler", "May", f"s{n}")
    items.update("note", USER, note["id"], "Boiler", "June", f"u{n}")
    turn_creates.store_reply_changes(USER, CHAT, REPLY, [_note_card(
        note["id"], {"title": "Boiler", "content": "May"},
        {"title": "Boiler", "content": "June"})], f"cards:r{n}")
    assert len(_cards()[REPLY]) == 1
    return note


@pytest.mark.parametrize("write", ["update", "delete", "clear"])
def test_item_write_drops_its_cards_in_the_same_transaction(records_db, write):
    note = _note_with_card()
    if write == "update":
        items.update("note", USER, note["id"], "Boiler", "July", "u2")
    elif write == "delete":
        items.delete("note", USER, note["id"], "d")
    else:
        items.clear("note", USER, "c")
    assert _cards() == {}


@pytest.mark.parametrize("write", ["edit", "complete", "reopen", "delete", "clear"])
def test_task_writes_drop_their_cards(records_db, write):
    task = tasks.create(USER, "Pay rent", "2030-01-15", ZONE, "c")
    if write == "reopen":
        tasks.complete(USER, task["id"], "done")
        task = tasks.get(USER, task["id"])
        tasks.reopen(USER, task["id"], "r0")
        task = tasks.get(USER, task["id"])
    turn_creates.store_reply_changes(USER, CHAT, REPLY, [_task_card(task)], f"cards:{write}")
    assert len(_cards()[REPLY]) == 1
    {"edit": lambda: tasks.edit(USER, task["id"], "Pay", None, ZONE, "e"),
     "complete": lambda: tasks.complete(USER, task["id"], "x"),
     "reopen": lambda: (tasks.complete(USER, task["id"], "x"),
                        tasks.reopen(USER, task["id"], "y")),
     "delete": lambda: tasks.delete(USER, task["id"], "d"),
     "clear": lambda: tasks.clear(USER, "cl")}[write]()
    assert _cards() == {}


def test_store_reply_changes_retry_stores_once_and_newest_wins(records_db):
    note = items.save("note", USER, "Boiler", "May", "s")
    items.update("note", USER, note["id"], "Boiler", "June", "u")
    card = _note_card(note["id"], {"title": "Boiler", "content": "May"},
                      {"title": "Boiler", "content": "June"})
    turn_creates.store_reply_changes(USER, CHAT, REPLY, [card], "cards:r1")
    turn_creates.store_reply_changes(USER, CHAT, REPLY, [card], "cards:r1")
    assert len(_cards()[REPLY]) == 1
    turn_creates.store_reply_changes(USER, CHAT, LATER, [card], "cards:r2")
    assert list(_cards()) == [LATER]  # one card per item: the newest
    stale = _note_card(note["id"], {}, {"title": "Boiler", "content": "something else"})
    turn_creates.store_reply_changes(USER, CHAT, LATER, [stale], "cards:r3")
    assert _cards() == {}  # not kept: the item no longer holds what it wrote


def test_move_and_drop_reply_changes(records_db):
    _note_with_card()
    assert turn_creates.move_reply_changes(USER, CHAT, [REPLY], LATER) == 1
    assert list(_cards()) == [LATER]
    assert turn_creates.drop_conversation_changes(USER, CHAT, [LATER]) == 1
    _note_with_card(2)
    assert turn_creates.drop_conversation_changes(OTHER, CHAT) == 0
    assert turn_creates.drop_conversation_changes(USER, CHAT) == 1


def test_card_and_turn_rpcs(run_records):
    async def scenario(stub, meta):
        made = await stub.TurnCreate(records_pb2.TurnCreateRequest(
            kind="note", key="turn:abc:1",
            fields_json=json.dumps({"title": "Plan", "content": "Ship"})), metadata=meta(USER))
        assert made.outcome == "created" and json.loads(made.item_json)["title"] == "Plan"
        assert await code_of(stub.TurnCreate(records_pb2.TurnCreateRequest(
            kind="note", key="nope", fields_json="{}"),
            metadata=meta(USER))) == grpc.StatusCode.INVALID_ARGUMENT
        listed = await stub.ListReplyChanges(records_pb2.ConversationRef(conversation_id=CHAT),
                                             metadata=meta(USER))
        assert json.loads(listed.cards_json) == {}
        await stub.DropReplyChanges(records_pb2.DropReplyChangesRequest(
            conversation_id=CHAT, all=True), metadata=meta(USER))

    run_records(scenario)
