"""Note and memory vectors live in SQLite beside the text they describe."""

import pytest

from backend.chat.grpc_test_support import make_user
from backend.llm.embeddings import note_content_hash
from backend.chat import db, memory_store

MODEL = "test-model"


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "vectors.db"))
    monkeypatch.setenv("DATABASE_KEY", "vector-test-key")
    db.init_db()
    return make_user("vector_user", "correct-horse")


def note(user_id, title, vector, content="body"):
    note_id = db.save_note(user_id, title, content)
    assert db.upsert_note_embedding(
        user_id, note_id, vector, MODEL, note_content_hash(title, content)
    )
    return note_id


def vector_ids():
    conn = db.get_connection()
    try:
        return [r["item_id"] for r in conn.execute("SELECT item_id FROM item_vectors ORDER BY item_id")]
    finally:
        conn.close()


def titles(rows):
    return [row["title"] for row in rows]


def test_upsert_stores_the_vector_and_finishes_the_job(user):
    note_id = note(user, "Garden", [1.0, 0.0])
    assert vector_ids() == [note_id]
    assert db.get_pending_note_embeddings() == []


@pytest.mark.parametrize("remove", [
    lambda u, i: db.delete_note(u, i),
    lambda u, i: db.clear_notes(u),
    lambda u, i: db.update_note(u, i, "Garden", "new body"),
], ids=["delete", "clear", "update"])
def test_changing_or_removing_an_item_removes_its_vector(user, remove):
    note_id = note(user, "Garden", [1.0, 0.0])
    assert remove(user, note_id)
    assert vector_ids() == []


def test_a_rolled_back_delete_keeps_the_vector(user, monkeypatch):
    note_id = note(user, "Garden", [1.0, 0.0])

    def fail(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(db, "_forget_stored_text", fail)
    with pytest.raises(RuntimeError):
        db.delete_note(user, note_id)
    assert vector_ids() == [note_id]


def test_search_orders_by_cosine_similarity_not_length(user):
    note(user, "far", [0.0, 9.0])
    note(user, "close", [0.5, 0.05])
    note(user, "middle", [3.0, 3.0])
    found = db.search_notes_hybrid(user, "", [1.0, 0.0], MODEL, limit=2)
    assert titles(found) == ["close", "middle"]


def test_search_never_returns_another_user_or_kind(user):
    other = make_user("someone_else", "correct-horse")
    note(user, "mine", [1.0, 0.0])
    note(other, "theirs", [1.0, 0.0])
    memory_id = memory_store.save_memory(user, "memory", "body")
    assert memory_store.upsert_memory_embedding(
        user, memory_id, [1.0, 0.0], MODEL, note_content_hash("memory", "body")
    )
    assert titles(db.search_notes_hybrid(user, "", [1.0, 0.0], MODEL)) == ["mine"]


def test_vectors_from_another_model_or_size_are_ignored(user):
    note(user, "Garden", [1.0, 0.0])
    assert db.search_notes_hybrid(user, "", [1.0, 0.0], "other-model") == []
    assert db.search_notes_hybrid(user, "", [1.0, 0.0, 0.0], MODEL) == []


def test_a_zero_vector_does_not_break_search(user):
    note(user, "zero", [0.0, 0.0])
    note(user, "real", [1.0, 0.0])
    assert titles(db.search_notes_hybrid(user, "", [1.0, 0.0], MODEL)) == ["real", "zero"]
    assert len(db.search_notes_hybrid(user, "", [0.0, 0.0], MODEL)) == 2


def test_stale_or_missing_items_are_not_indexed(user):
    note_id = db.save_note(user, "Garden", "old")
    stale = note_content_hash("Garden", "old")
    assert db.update_note(user, note_id, "Garden", "new")
    assert not db.upsert_note_embedding(user, note_id, [1.0, 0.0], MODEL, stale)
    assert db.delete_note(user, note_id)
    assert not db.upsert_note_embedding(user, note_id, [1.0, 0.0], MODEL, stale)
    assert vector_ids() == []


def test_old_index_table_is_dropped_and_items_are_queued_again(user):
    note_id = note(user, "Garden", [1.0, 0.0])
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("DROP TABLE item_vectors")
            conn.execute("CREATE TABLE item_embedding_index (item_id, collection)")
    finally:
        conn.close()
    db.init_db()
    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'item_embedding_index'"
        ).fetchone() is None
    finally:
        conn.close()
    assert [job["id"] for job in db.get_pending_note_embeddings()] == [note_id]
