"""The schema for notes and memories on a fresh database."""

from backend.chat.grpc_test_support import make_user
from backend.chat import db


def test_fresh_database_has_items_and_no_old_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "fresh.db"))
    monkeypatch.setenv("DATABASE_KEY", "fresh-key")
    db.init_db()
    conn = db.get_connection()
    try:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    finally:
        conn.close()
    assert {"items", "item_vectors", "item_embedding_jobs", "item_embedding_dedupe"} <= tables
    assert not {"notes", "memories", "note_embedding_index", "memory_embedding_index", "item_embedding_index"} & tables


def test_chat_embedding_tables_are_not_created_and_old_ones_are_dropped(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chats.db"))
    monkeypatch.setenv("DATABASE_KEY", "chats-key")
    db.init_db()
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("CREATE TABLE conversation_embedding_index (x)")
            conn.execute("CREATE TABLE conversation_embedding_jobs (x)")
    finally:
        conn.close()
    db.init_db()
    user = make_user("chatter", "correct-horse")
    chat = db.create_conversation(user, "Hello")
    db.save_conversation(user, chat["id"], "hi", "hello")
    conn = db.get_connection()
    try:
        names = [
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        ]
    finally:
        conn.close()
    assert not [name for name in names if name.startswith("conversation_embedding")]
