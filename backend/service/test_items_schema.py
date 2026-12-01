"""The schema for notes and memories on a fresh database."""

from backend.service import db


def test_fresh_database_has_items_and_no_old_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "fresh.db"))
    monkeypatch.setenv("DATABASE_KEY", "fresh-key")
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    db.init_db()
    conn = db.get_connection()
    try:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    finally:
        conn.close()
    assert {"items", "item_embedding_index", "item_embedding_jobs", "item_embedding_dedupe"} <= tables
    assert not {"notes", "memories", "note_embedding_index", "memory_embedding_index"} & tables
