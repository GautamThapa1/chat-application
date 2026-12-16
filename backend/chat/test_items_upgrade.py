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
    """Chat runs no item code any more (plan 2b), but its init_db still
    upgrades an old items table, so records' one-time import can read it."""
    conn = db.get_connection()
    conn.execute("PRAGMA foreign_keys = OFF")
    with conn:  # the table as it was before journals
        conn.execute("DROP TABLE items")
        conn.execute("""CREATE TABLE items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            kind TEXT NOT NULL CHECK (kind IN ('note', 'memory')),
            title TEXT NOT NULL, content TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("INSERT INTO items (id, user_id, kind, title, content) "
                     "VALUES (1, ?, 'note', 'N', 'body')", (user,))
        conn.execute("INSERT INTO items (id, user_id, kind, title, content) "
                     "VALUES (2, ?, 'note', 'gone', 'body')", (user,))
        conn.execute("DELETE FROM items WHERE id = 2")
        conn.execute("INSERT INTO item_vectors VALUES (1, 'm', 1, 'h', x'00000000')")
    conn.close()

    db.init_db()
    db.init_db()

    assert query("SELECT id, title FROM items") == [(1, "N")]
    assert query("SELECT item_id FROM item_vectors") == [(1,)]
    assert query("SELECT seq FROM sqlite_sequence WHERE name = 'items'") == [(2,)]
    assert query("PRAGMA foreign_key_check") == []
    assert "journal" in query("SELECT sql FROM sqlite_master WHERE name = 'items'")[0][0]
