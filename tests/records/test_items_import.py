"""The one-time copy of chat's notes, memories and tasks into records (plan 2b, task 4).

The chat file is built with chat's own init_db and written through chat's own
functions, so the import meets the real schema."""

from datetime import datetime, timedelta, timezone

import pytest

from backend.chat import db as chat_db
from backend.chat import text_items
from backend.chat.grpc_test_support import make_user
from backend.records import items, legacy_import, store, tasks, turn_creates
from backend.records import search as text_search

DIMS = 768
ENDPOINT = "https://fcm.googleapis.com/push/token-1"


@pytest.fixture
def chat_file(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "import-key")
    path = str(tmp_path / "app.db")
    monkeypatch.setattr(chat_db, "DB_PATH", path)
    chat_db.init_db()
    user = make_user("importer", "x")
    note = chat_db.save_note_idempotent(user, "Boiler", "service in May", "k-note")
    chat_db.update_note_idempotent(user, note["id"], "Boiler", "service in June", "k-upd")
    memory = text_items.save_idempotent(text_items.MEMORY, user, "Likes", "tea", "k-mem")
    text_items.upsert_embedding(text_items.NOTE, user, note["id"], [0.25] * DIMS, "m",
                                text_search.content_hash("Boiler", "service in June"))
    due = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M")
    task = chat_db.create_task_idempotent(user, "Submit", due, "k-task")
    chat_db.save_push_subscription(user, ENDPOINT, "key", "auth")
    turn_note = chat_db.run_turn_create(
        user, "turn:abc:1", *text_items.save_request(text_items.NOTE, user, "Plan", "Ship"),
        set())[1]
    conversation = chat_db.create_conversation(user, "Chat")["id"]
    card = {"tool": "update_note", "result": {
        "note_id": note["id"], "undo": {"before": {"title": "Boiler", "content": "service in May"},
                                        "after": {"title": "Boiler",
                                                  "content": "service in June"}}}}
    chat_db.save_conversation(user, conversation, "q", "a", "r1", changes=[card])
    reply_id = chat_db.get_conversation_messages(user, conversation)[1]["id"]
    return {"path": path, "user": user, "note": note["id"], "memory": memory["id"],
            "task": task["id"], "turn_note": turn_note["id"], "conversation": conversation,
            "reply": reply_id}


@pytest.fixture
def records_file(tmp_path, monkeypatch):
    path = str(tmp_path / "records.db")
    monkeypatch.setattr(store, "DB_PATH", path)
    return path


def test_import_keeps_ids_and_vectors(chat_file, records_file):
    counts = legacy_import.migrate_items(chat_file["path"], records_file)
    assert counts["items"] == 3 and counts["tasks"] == 1 and counts["push_subscriptions"] == 1
    assert counts["vectors"] == 1 and counts["reply_changes"] == 1
    user = chat_file["user"]
    assert items.get("note", user, chat_file["note"])["content"] == "service in June"
    assert items.get("memory", user, chat_file["memory"])["title"] == "Likes"
    assert tasks.get(user, chat_file["task"])["title"] == "Submit"
    found = items.search("note", user, "nothing alike", query_vector=[0.25] * DIMS, model="m")
    assert [n["id"] for n in found] == [chat_file["note"]]
    assert tasks.get_push_subscriptions(user)[0]["endpoint"] == ENDPOINT
    cards = turn_creates.list_reply_changes(user, chat_file["conversation"])
    assert list(cards) == [chat_file["reply"]]
    # A retried sidebar write still gets its first answer; new ids follow the copied ones.
    assert items.stored_answer(user, "k-note")["id"] == chat_file["note"]
    assert items.save("note", user, "New", "text", "k-new")["id"] > chat_file["turn_note"]
    assert tasks.create(user, "New", "", "UTC", "k-new-task")["id"] > chat_file["task"]


def test_second_import_is_refused(chat_file, records_file):
    legacy_import.migrate_items(chat_file["path"], records_file)
    with pytest.raises(legacy_import.AlreadyDone):
        legacy_import.migrate_items(chat_file["path"], records_file)


def test_due_reminder_imported_is_sent_once(chat_file, records_file):
    # Chat's worker had claimed it (leased) when the switch happened.
    assert chat_db.claim_due_task_reminders(10, lease_owner="old-worker")
    legacy_import.migrate_items(chat_file["path"], records_file)
    claimed = tasks.claim_due_task_reminders(10, lease_owner="new-worker")
    assert [j["task_id"] for j in claimed] == [chat_file["task"]]
    assert tasks.mark_task_reminder_sent(chat_file["task"], "new-worker")
    assert tasks.claim_due_task_reminders(10, lease_owner="new-worker") == []


def test_regenerate_after_import_returns_the_same_items(chat_file, records_file):
    legacy_import.migrate_items(chat_file["path"], records_file)
    again = turn_creates.turn_create(chat_file["user"], "note", "turn:abc:1",
                                     {"title": "Plan", "content": "Ship"}, [], "UTC")
    assert again["outcome"] == "repeated" and again["item"]["id"] == chat_file["turn_note"]


def test_import_runs_even_after_the_journal_batch(chat_file, records_file):
    legacy_import.migrate(chat_file["path"], records_file)  # the journal batch, done before
    assert legacy_import.import_from_chat_db(chat_file["path"])["items"] == 3
    assert legacy_import.import_from_chat_db(chat_file["path"]) is None  # both done
