"""Moving notes and memories from their old tables into `items`."""

import json

import pytest

from backend.service import db, memory_store

# Pre-`items` DDL, copied from db.py and memory_store.py before the merge.
OLD_SCHEMA = """
CREATE TABLE notes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL,
    content    TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE note_embedding_index (
    note_id       INTEGER PRIMARY KEY REFERENCES notes(id) ON DELETE CASCADE,
    user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    model         TEXT NOT NULL,
    dimensions    INTEGER NOT NULL CHECK (dimensions > 0),
    collection    TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    updated_at    INTEGER NOT NULL
);
CREATE TABLE note_embedding_jobs (
    note_id         INTEGER PRIMARY KEY REFERENCES notes(id) ON DELETE CASCADE,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_at INTEGER NOT NULL DEFAULT 0,
    last_error      TEXT,
    lease_owner     TEXT,
    lease_until     INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE note_embedding_dedupe (
    note_id       INTEGER NOT NULL,
    content_hash  TEXT NOT NULL,
    model         TEXT NOT NULL,
    PRIMARY KEY (note_id, content_hash, model),
    FOREIGN KEY (note_id) REFERENCES notes(id) ON DELETE CASCADE
);
CREATE TABLE memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL,
    content    TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE memory_embedding_index (
    memory_id     INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    model         TEXT NOT NULL,
    dimensions    INTEGER NOT NULL CHECK (dimensions > 0),
    collection    TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    updated_at    INTEGER NOT NULL
);
CREATE TABLE memory_embedding_jobs (
    memory_id       INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_at INTEGER NOT NULL DEFAULT 0,
    last_error      TEXT,
    lease_owner     TEXT,
    lease_until     INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE memory_embedding_dedupe (
    memory_id     INTEGER NOT NULL,
    content_hash  TEXT NOT NULL,
    model         TEXT NOT NULL,
    PRIMARY KEY (memory_id, content_hash, model),
    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
);
"""

NEW_TABLES = (
    "item_embedding_dedupe",
    "item_embedding_jobs",
    "item_embedding_index",
    "items",
)


@pytest.fixture
def old_db(tmp_path, monkeypatch):
    """A database whose notes and memories still use the old tables."""
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "old.db"))
    monkeypatch.setenv("DATABASE_KEY", "migration-test-key")
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    monkeypatch.setenv(
        "QDRANT_COLLECTION_PREFIX", f"mig_{tmp_path.name.replace('-', '_')}"
    )
    db.init_db()
    user = db.register_user("alice", "correct-horse")
    conn = db.get_connection()
    try:
        for table in NEW_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.executescript(OLD_SCHEMA)
        conn.commit()
    finally:
        conn.close()
    return user


def _run(sql, params=()):
    conn = db.get_connection()
    try:
        with conn:
            return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _tables():
    return {
        row["name"]
        for row in _run("SELECT name FROM sqlite_master WHERE type = 'table'")
    }


def test_migration_keeps_note_ids(old_db):
    _run("INSERT INTO notes (id, user_id, title, content) VALUES (7, ?, 'Seven', 'x')", (old_db,))
    db.init_db()
    rows = _run("SELECT id, kind, title FROM items")
    assert [tuple(row) for row in rows] == [(7, "note", "Seven")]
    assert [row["id"] for row in db.search_notes(old_db, "seven")] == [7]


def test_migration_remaps_colliding_ids(old_db):
    _run("INSERT INTO notes (id, user_id, title, content) VALUES (5, ?, 'Note five', 'n')", (old_db,))
    _run("INSERT INTO memories (id, user_id, title, content) VALUES (5, ?, 'Memory five', 'm')", (old_db,))
    db.init_db()

    notes = db.search_notes(old_db, "")
    memories, total = memory_store.list_memories(old_db)
    assert [(n["id"], n["title"]) for n in notes] == [(5, "Note five")]
    assert total == 1 and memories[0]["title"] == "Memory five"
    memory_id = memories[0]["id"]
    assert memory_id != 5

    assert not memory_store.delete_memory(old_db, 5)
    assert db.search_notes(old_db, "five")[0]["id"] == 5
    assert memory_store.delete_memory(old_db, memory_id)
    assert memory_store.list_memories(old_db)[1] == 0


def test_migration_drops_memory_idempotency_records(old_db):
    now = 1_900_000_000
    for key, op in [("m1", "save_memory"), ("m2", "update_memory"), ("m3", "delete_memory"), ("n1", "save_note")]:
        _run(
            """INSERT INTO api_idempotency
                   (user_id, idempotency_key, operation, payload_hash, status,
                    response_json, created_at, updated_at)
               VALUES (?, ?, ?, 'h', 'completed', ?, ?, ?)""",
            (old_db, key, op, json.dumps({"id": 1}), now, now),
        )
    db.init_db()
    ops = sorted(row["operation"] for row in _run("SELECT operation FROM api_idempotency"))
    assert ops == ["save_note"]


def test_migration_queues_all_items_for_embedding(old_db):
    _run("INSERT INTO notes (user_id, title, content) VALUES (?, 'a', 'b')", (old_db,))
    _run("INSERT INTO memories (user_id, title, content) VALUES (?, 'c', 'd')", (old_db,))
    db.init_db()
    items = {row["id"] for row in _run("SELECT id FROM items")}
    jobs = {row["item_id"] for row in _run("SELECT item_id FROM item_embedding_jobs")}
    assert len(items) == 2 and jobs == items


def test_migration_is_idempotent(old_db):
    _run("INSERT INTO notes (user_id, title, content) VALUES (?, 'a', 'b')", (old_db,))
    _run("INSERT INTO memories (user_id, title, content) VALUES (?, 'c', 'd')", (old_db,))
    db.init_db()
    db.init_db()
    assert _run("SELECT COUNT(*) AS n FROM items")[0]["n"] == 2


def test_migration_with_only_notes_table(old_db):
    for table in ("memory_embedding_dedupe", "memory_embedding_jobs", "memory_embedding_index", "memories"):
        _run(f"DROP TABLE {table}")
    _run("INSERT INTO notes (user_id, title, content) VALUES (?, 'only', 'notes')", (old_db,))
    db.init_db()
    assert [row["kind"] for row in _run("SELECT kind FROM items")] == ["note"]


def test_migration_removes_old_tables(old_db):
    db.init_db()
    old = {
        "notes", "memories",
        "note_embedding_index", "note_embedding_jobs", "note_embedding_dedupe",
        "memory_embedding_index", "memory_embedding_jobs", "memory_embedding_dedupe",
    }
    assert not (old & _tables())
    assert set(NEW_TABLES) <= _tables()


def test_new_ids_do_not_reuse_migrated_note_ids(old_db):
    _run("INSERT INTO notes (id, user_id, title, content) VALUES (40, ?, 'old', 'x')", (old_db,))
    db.init_db()
    assert db.save_note(old_db, "new", "y") > 40


def test_fresh_database_has_no_legacy_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "fresh.db"))
    monkeypatch.setenv("DATABASE_KEY", "fresh-key")
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    db.init_db()
    tables = _tables()
    assert "items" in tables
    assert not {"notes", "memories"} & tables


def test_new_memory_ids_never_reuse_an_old_memory_id(old_db):
    # A browser tab open across the deploy may still send an old memory id.
    # It must not land on a different memory.
    _run("INSERT INTO notes (id, user_id, title, content) VALUES (1, ?, 'n', 'x')", (old_db,))
    _run("INSERT INTO memories (id, user_id, title, content) VALUES (2, ?, 'first', 'a')", (old_db,))
    _run("INSERT INTO memories (id, user_id, title, content) VALUES (3, ?, 'second', 'b')", (old_db,))
    db.init_db()
    new_ids = {row["id"] for row in _run("SELECT id FROM items WHERE kind = 'memory'")}
    assert new_ids and min(new_ids) > 3
