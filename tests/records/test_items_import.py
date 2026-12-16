"""The one-time copy of chat's notes, memories and tasks into records (plan 2b, task 4).

Chat no longer has code for these tables (plan 2b, task 7), only the tables,
made by its init_db. The rows are written by records' own functions in a
scratch database and copied into chat's tables, so they have the shape the
same writes had in chat (they shared the code until the move)."""

from datetime import datetime, timedelta, timezone

import pytest

from backend import sqlcipher
from backend.chat import db as chat_db
from backend.chat.grpc_test_support import make_user
from backend.records import items, legacy_import, store, tasks, turn_creates
from backend.records import search as text_search

DIMS = 768
ENDPOINT = "https://fcm.googleapis.com/push/token-1"
_COPIED = ("items", "item_vectors", "tasks", "task_reminders", "push_subscriptions",
           "api_idempotency")


def _copy_rows(source_path: str, target_path: str) -> None:
    source, target = sqlcipher.connect(source_path), sqlcipher.connect(target_path)
    try:
        with target:
            for table in _COPIED:
                wanted = {r[1] for r in target.execute(f"PRAGMA table_info({table})")}
                for row in source.execute(f"SELECT * FROM {table}"):
                    names = [n for n in row.keys() if n in wanted]
                    target.execute(
                        f"INSERT INTO {table} ({', '.join(names)}) "
                        f"VALUES ({', '.join('?' for _ in names)})",
                        [row[n] for n in names])
    finally:
        source.close()
        target.close()


@pytest.fixture
def chat_file(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "import-key")
    path = str(tmp_path / "app.db")
    monkeypatch.setattr(chat_db, "DB_PATH", path)
    chat_db.init_db()
    user = make_user("importer", "x")
    scratch = str(tmp_path / "scratch.db")
    monkeypatch.setattr(store, "DB_PATH", scratch)
    store.init_db()
    note = items.save("note", user, "Boiler", "service in May", "k-note")
    items.update("note", user, note["id"], "Boiler", "service in June", "k-upd")
    memory = items.save("memory", user, "Likes", "tea", "k-mem")
    items.store_embedding("note", user, note["id"], [0.25] * DIMS, "m",
                          text_search.content_hash("Boiler", "service in June"))
    due = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M")
    task = tasks.create(user, "Submit", due, "UTC", "k-task")
    tasks.save_push_subscription(user, ENDPOINT, "key", "auth")
    turn_note = turn_creates.turn_create(user, "note", "turn:abc:1",
                                         {"title": "Plan", "content": "Ship"}, [], "UTC")["item"]
    _copy_rows(scratch, path)
    conversation = chat_db.create_conversation(user, "Chat")["id"]
    chat_db.save_conversation(user, conversation, "q", "a", "r1")
    reply_id = chat_db.get_conversation_messages(user, conversation)[1]["id"]
    card = {"tool": "update_note", "result": {
        "note_id": note["id"], "undo": {"before": {"title": "Boiler", "content": "service in May"},
                                        "after": {"title": "Boiler",
                                                  "content": "service in June"}}}}
    conn = chat_db.get_connection()
    with conn:
        conn.execute("""INSERT INTO reply_changes (user_id, conversation_id, message_id, kind,
                            item_id, card_json) VALUES (?, ?, ?, 'note', ?, ?)""",
                     (user, conversation, reply_id, note["id"], __import__("json").dumps(card)))
    conn.close()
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
    conn = chat_db.get_connection()
    with conn:
        conn.execute("UPDATE task_reminders SET status = 'sending', lease_owner = 'old-worker',"
                     " lease_until = ?", (int(datetime.now(timezone.utc).timestamp()) + 60,))
    conn.close()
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
