"""Chat's items table after journals moved out: old databases still upgrade.
(Journal entry storage is tested in tests/records.)"""

import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import db


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "journal.db"))
    monkeypatch.setenv("DATABASE_KEY", "journal-test-key")
    db.init_db()
    return make_user("journal_user", "correct-horse")


def query(sql, *args):
    conn = db.get_connection()
    try:
        with conn:
            return [tuple(row) for row in conn.execute(sql, args).fetchall()]
    finally:
        conn.close()


def test_old_database_keeps_notes_memories_ids_and_vectors(user):
    note = db.save_note(user, "N", "body")
    gone = db.save_note(user, "gone", "body")
    db.delete_note(user, gone)
    # Put the table back the way it was before journals.
    conn = db.get_connection()
    conn.execute("PRAGMA foreign_keys = OFF")
    with conn:
        conn.execute("""CREATE TABLE old (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            kind TEXT NOT NULL CHECK (kind IN ('note', 'memory')),
            title TEXT NOT NULL, content TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("INSERT INTO old SELECT * FROM items")
        conn.execute("DROP TABLE items")
        conn.execute("ALTER TABLE old RENAME TO items")
        conn.execute("UPDATE sqlite_sequence SET seq = ? WHERE name = 'items'", (gone,))
        conn.execute(
            "INSERT INTO item_vectors VALUES (?, 'm', 1, 'h', x'00000000')", (note,))
    conn.close()

    db.init_db()
    db.init_db()

    assert [n["id"] for n in db.search_notes(user, "")] == [note]
    assert query("SELECT item_id FROM item_vectors") == [(note,)]
    assert query("SELECT item_id FROM item_embedding_jobs") == [(note,)]
    assert db.save_note(user, "new", "body") > gone  # a used id is never reused
    assert query("PRAGMA foreign_key_check") == []
    db.delete_note(user, note)
    assert query("SELECT item_id FROM item_vectors") == []  # cascade still works
