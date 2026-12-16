"""Database tests for user-owned data and legacy-data migration."""

import sqlite3

import pytest

from backend.chat.grpc_test_support import make_user
import backend.chat.db as db


@pytest.fixture
def owners_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    db.init_db()
    user_a = make_user("alice", "correct-horse")
    user_b = make_user("bob", "another-horse")
    return user_a, user_b


def test_edit_message_updates_and_deletes_later_messages(owners_db):
    user_a, user_b = owners_db
    conversation = db.create_conversation(user_a, "Edit test")
    db.save_conversation(user_a, conversation["id"], "First", "First answer")
    db.save_conversation(user_a, conversation["id"], "Second", "Second answer")

    messages = db.get_conversation_messages(user_a, conversation["id"])
    first_user = next(row for row in messages if row["role"] == "user")

    success, content = db.edit_conversation_message(
        user_a,
        conversation["id"],
        first_user["id"],
        "Edited first",
    )
    assert success
    assert content == "Edited first"
    remaining = db.get_conversation_messages(user_a, conversation["id"])
    assert [row["content"] for row in remaining] == ["Edited first"]

    assert not db.edit_conversation_message(
        user_b,
        conversation["id"],
        first_user["id"],
        "Private edit",
    )[0]


def test_saving_after_an_edit_does_not_duplicate_the_user_message(owners_db):
    user_a, _ = owners_db
    conversation = db.create_conversation(user_a, "Edit save")
    db.save_conversation(user_a, conversation["id"], "Hi", "Hello", "r1")
    first_user = db.get_conversation_messages(user_a, conversation["id"])[0]

    # The websocket does exactly this: edit first, then save the new answer.
    db.edit_conversation_message(user_a, conversation["id"], first_user["id"], "Hi there")
    db.save_conversation(user_a, conversation["id"], "Hi there", "New answer", "r2")

    rows = db.get_conversation_messages(user_a, conversation["id"])
    assert [(row["role"], row["content"]) for row in rows] == [
        ("user", "Hi there"),
        ("assistant", "New answer"),
    ]


def test_saving_the_same_text_after_an_answered_turn_still_adds_a_pair(owners_db):
    user_a, _ = owners_db
    conversation = db.create_conversation(user_a, "Repeat")
    db.save_conversation(user_a, conversation["id"], "Hi", "Hello", "r1")
    db.save_conversation(user_a, conversation["id"], "Hi", "Hello again", "r2")

    rows = db.get_conversation_messages(user_a, conversation["id"])
    assert [row["role"] for row in rows] == [
        "user", "assistant", "user", "assistant",
    ]


def test_regenerate_context_and_assistant_replacement(owners_db):
    user_a, _ = owners_db
    conversation = db.create_conversation(user_a, "Regenerate test")
    db.save_conversation(user_a, conversation["id"], "Question", "Old answer")
    db.save_conversation(user_a, conversation["id"], "Later", "Later answer")

    messages = db.get_conversation_messages(user_a, conversation["id"])
    first_assistant = next(row for row in messages if row["role"] == "assistant")

    success, user_content, history = db.get_regeneration_context(
        user_a,
        conversation["id"],
        first_assistant["id"],
    )
    assert success
    assert user_content == "Question"
    assert history == []

    assert db.replace_assistant_response(
        user_a,
        conversation["id"],
        first_assistant["id"],
        "New answer",
        "regenerate-request",
    )
    remaining = db.get_conversation_messages(user_a, conversation["id"])
    assert [row["content"] for row in remaining] == ["Question", "New answer"]

    # The same request ID does not create or replace the response twice.
    assert db.replace_assistant_response(
        user_a,
        conversation["id"],
        first_assistant["id"],
        "Should not replace",
        "regenerate-request",
    )
    remaining = db.get_conversation_messages(user_a, conversation["id"])
    assert remaining[-1]["content"] == "New answer"


def test_first_user_message_sets_a_short_relevant_conversation_title(owners_db):
    user_a, _ = owners_db
    conversation = db.create_conversation(user_a)

    db.save_conversation(
        user_a,
        conversation["id"],
        "Could you help me plan a weekend trip to Pokhara? Include hiking.",
        "Sure, let's plan it.",
    )
    db.save_conversation(
        user_a,
        conversation["id"],
        "Also suggest restaurants.",
        "Here are some options.",
    )

    rows, _ = db.list_conversations(user_a)
    assert rows[0]["title"] == "Plan a weekend trip to Pokhara"


def _reminder(task_id):
    conn = db.get_connection()
    try:
        return conn.execute(
            "SELECT scheduled_at, status FROM task_reminders WHERE task_id = ?",
            (task_id,),
        ).fetchone()
    finally:
        conn.close()


def test_conversations_messages_and_deletion_are_owner_scoped(owners_db):
    user_a, user_b = owners_db

    conversation_a = db.create_conversation(user_a)
    conversation_a2 = db.create_conversation(user_a)
    conversation_a3 = db.create_conversation(user_a)
    conversation_b = db.create_conversation(user_b)

    db.save_conversation(user_a, conversation_a["id"], "hello A", "reply A")
    db.save_conversation(user_a, conversation_a2["id"], "hello A2", "reply A2")
    db.save_conversation(user_a, conversation_a3["id"], "hello A3", "reply A3")
    db.save_conversation(user_b, conversation_b["id"], "hello B", "reply B")

    # First page: newest 2 conversations
    page_1, total_a = db.list_conversations(
        user_a, limit=2, offset=0
    )

    assert [row["id"] for row in page_1] == [
        conversation_a3["id"],
        conversation_a2["id"],
    ]
    assert total_a == 3

    # Second page: remaining conversation
    page_2, total_a = db.list_conversations(
        user_a, limit=2, offset=2
    )

    assert [row["id"] for row in page_2] == [
        conversation_a["id"]
    ]
    assert total_a == 3

    # User B must only see their own conversations
    page_b, total_b = db.list_conversations(
        user_b, limit=20, offset=0
    )

    assert [row["id"] for row in page_b] == [
        conversation_b["id"]
    ]
    assert total_b == 1

    # Offset beyond available records returns an empty page
    empty_page, total = db.list_conversations(
        user_a, limit=2, offset=10
    )

    assert empty_page == []
    assert total == 3

    # Existing ownership checks
    assert db.get_conversation(user_b, conversation_a["id"]) is None
    assert db.get_conversation_messages(user_b, conversation_a["id"]) == []
    assert db.delete_conversation(user_b, conversation_a["id"]) is False

    assert len(db.get_conversation_messages(user_a, conversation_a["id"])) == 2
    assert db.delete_conversation(user_a, conversation_a["id"]) is True
    assert db.get_conversation_messages(user_a, conversation_a["id"]) == []
    assert db.get_conversation(user_b, conversation_b["id"]) is not None


def test_unowned_legacy_records_are_preserved_without_assignment(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    monkeypatch.setattr(db, "DB_PATH", str(path))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE notes (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE tasks (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            due_date TEXT,
            completed INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        INSERT INTO messages (role, content) VALUES ('user', 'old message');
        INSERT INTO notes (title, content) VALUES ('old note', 'old content');
        INSERT INTO tasks (title) VALUES ('old task');
    """)
    conn.close()

    db.init_db()
    db.init_db()

    conn = db.get_connection()
    try:
        assert {
            row[1] for row in conn.execute("PRAGMA table_info(conversations)")
        } >= {"conversation_id", "user_id", "title", "created_at", "updated_at"}
        assert {
            row[1] for row in conn.execute("PRAGMA table_info(messages)")
        } >= {"message_id", "conversation_id", "user_id", "role", "content", "created_at"}
        assert {"user_id", "kind"} <= {
            row[1] for row in conn.execute("PRAGMA table_info(items)")
        }
        assert "user_id" in {
            row[1] for row in conn.execute("PRAGMA table_info(tasks)")
        }
        assert conn.execute("SELECT content FROM legacy_messages").fetchone()[0] == "old message"
        assert conn.execute("SELECT title FROM legacy_notes").fetchone()[0] == "old note"
        assert conn.execute("SELECT title FROM legacy_tasks").fetchone()[0] == "old task"
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    finally:
        conn.close()


def test_migration_refuses_to_overwrite_an_existing_legacy_table(tmp_path, monkeypatch):
    path = tmp_path / "conflict.db"
    monkeypatch.setattr(db, "DB_PATH", str(path))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT);
        CREATE TABLE legacy_messages (id INTEGER PRIMARY KEY, content TEXT);
    """)
    conn.close()

    with pytest.raises(RuntimeError, match="legacy_messages already exists"):
        db.init_db()

    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='messages'"
        ).fetchone()
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='legacy_messages'"
        ).fetchone()
    finally:
        conn.close()


def test_plaintext_database_is_encrypted_and_data_is_preserved(
    tmp_path, monkeypatch,
):
    path = tmp_path / "plaintext.db"
    monkeypatch.setattr(db, "DB_PATH", str(path))
    monkeypatch.setenv("DATABASE_KEY", "test's-database-key")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE private_data (content TEXT)")
    conn.execute("INSERT INTO private_data VALUES ('preserved')")
    conn.commit()
    conn.close()

    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT content FROM private_data"
        ).fetchone()["content"] == "preserved"
    finally:
        conn.close()

    with pytest.raises(sqlite3.DatabaseError):
        sqlite3.connect(path).execute("SELECT * FROM sqlite_master").fetchall()


def test_encrypted_database_rejects_a_different_key(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "encrypted.db"))
    monkeypatch.setenv("DATABASE_KEY", "original-database-key")
    db.init_db()
    monkeypatch.setenv("DATABASE_KEY", "different-database-key")

    with pytest.raises(RuntimeError, match="Could not open the database"):
        db.get_connection()


def test_database_requires_a_key(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "missing-key.db"))
    monkeypatch.setattr(db, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv("DATABASE_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Set DATABASE_KEY"):
        db.get_connection()


def test_list_conversations_rejects_invalid_limit(owners_db):
    user_a, _ = owners_db

    with pytest.raises(ValueError):
        db.list_conversations(user_a, limit=0)

    with pytest.raises(ValueError):
        db.list_conversations(user_a, limit=101)


def test_list_conversations_rejects_negative_offset(owners_db):
    user_a, _ = owners_db

    with pytest.raises(ValueError):
        db.list_conversations(user_a, limit=20, offset=-1)


def test_confirmation_is_scoped_single_use_and_expires(owners_db):
    user_a, user_b = owners_db
    cid = db.create_conversation(user_a)["id"]
    db.create_pending_confirmation(user_a, cid, "clear_notes", "tok")

    def use(user, action, token):
        conn = db.get_connection()
        try:
            with conn:
                return db._consume_confirmation(conn, user, action, (cid, token))
        finally:
            conn.close()

    with pytest.raises(db.ConfirmationInvalid):
        use(user_b, "clear_notes", "tok")  # another user
    with pytest.raises(db.ConfirmationInvalid):
        use(user_a, "clear_tasks", "tok")  # another action
    assert use(user_a, "clear_notes", "tok") == ""
    with pytest.raises(db.ConfirmationInvalid):
        use(user_a, "clear_notes", "tok")  # single use
    db.create_pending_confirmation(user_a, cid, "clear_notes", "late", ttl_seconds=-1)
    with pytest.raises(db.ConfirmationInvalid):
        use(user_a, "clear_notes", "late")  # expired


def test_old_requests_table_gains_user_message_id(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "old_requests.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    db.init_db()
    user = make_user("old_requests", "correct-horse")
    cid = db.create_conversation(user, "Old")["id"]
    conn = db.get_connection()
    with conn:
        conn.execute("DROP TABLE conversation_response_requests")
        conn.execute("""
            CREATE TABLE conversation_response_requests (
                conversation_id INTEGER NOT NULL,
                user_id         INTEGER NOT NULL,
                request_id      TEXT NOT NULL,
                kind            TEXT NOT NULL DEFAULT 'reply',
                PRIMARY KEY (conversation_id, user_id, request_id),
                FOREIGN KEY (conversation_id, user_id)
                    REFERENCES conversations(conversation_id, user_id)
                    ON DELETE CASCADE
            )""")
        conn.execute(
            """INSERT INTO conversation_response_requests
               (conversation_id, user_id, request_id, kind)
               VALUES (?, ?, 'old', 'stopped')""", (cid, user))
    conn.close()

    db.init_db()

    conn = db.get_connection()
    try:
        row = conn.execute(
            "SELECT kind, user_message_id FROM conversation_response_requests").fetchone()
    finally:
        conn.close()
    assert row["kind"] == "stopped" and row["user_message_id"] is None


def test_old_turn_seeds_table_gains_create_anchor(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "old_seeds.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    db.init_db()
    user = make_user("old_seeds", "correct-horse")
    cid = db.create_conversation(user, "Old")["id"]
    conn = db.get_connection()
    with conn:
        conn.execute("DROP TABLE turn_seeds")
        conn.execute("""
            CREATE TABLE turn_seeds (
                user_id         INTEGER NOT NULL,
                conversation_id INTEGER NOT NULL,
                anchor          INTEGER NOT NULL,
                seed            TEXT NOT NULL,
                PRIMARY KEY (user_id, conversation_id, anchor),
                FOREIGN KEY (conversation_id, user_id)
                    REFERENCES conversations(conversation_id, user_id)
                    ON DELETE CASCADE
            )""")
        conn.execute(
            "INSERT INTO turn_seeds VALUES (?, ?, 3, 'old-seed')", (user, cid))
    conn.close()

    db.init_db()

    assert db.turn_keys(user, cid, 3, "x", [], "regenerate") == ("old-seed", 3)


def test_the_retry_runner_answers_a_retry_once_and_refuses_other_payloads(owners_db):
    """Chat's runner still guards attachment writes (attachments.py)."""
    user_a, user_b = owners_db
    runs = []

    def execute(conn):
        runs.append(1)
        return {"n": len(runs)}

    first = db.run_idempotent_request(user_a, "key", "op", {"a": 1}, execute)
    assert db.run_idempotent_request(user_a, "key", "op", {"a": 1}, execute) == first
    assert runs == [1]
    with pytest.raises(db.IdempotencyConflict):
        db.run_idempotent_request(user_a, "key", "op", {"a": 2}, execute)
    # The key is per user.
    assert db.run_idempotent_request(user_b, "key", "op", {"a": 1}, execute) == {"n": 2}


@pytest.mark.parametrize("message, title", [
    # Seen live: titles stopped mid-phrase ("..., we were", "... and add a").
    ("I dreamed about Gandhi last night, we were walking by a river",
     "I dreamed about Gandhi last night"),
    ("remind me to call mum tomorrow at 9am and add a task to pay rent by friday",
     "Remind me to call mum tomorrow at 9am"),
    ("I finished The Hobbit by Tolkien yesterday, 4 stars",
     "I finished The Hobbit by Tolkien yesterday"),
    # No break to cut at: whole words, no dangling small word, and "…".
    ("Today I finally finished the quarterly report at work, felt relieved",
     "Today I finally finished the quarterly report…"),
    ("write me a 600 word story about a lighthouse keeper and his dog",
     "Write me a 600 word story about a lighthouse…"),
    ("Spent 450 on lunch and ran 5 km in 28 min", "Spent 450 on lunch and ran 5 km in 28 min"),
])
def test_a_long_first_message_is_cut_where_a_phrase_ends(message, title):
    assert db.conversation_title_from_message(message) == title
