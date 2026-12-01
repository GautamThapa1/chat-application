"""Shared behavior of notes and memories, run once for each kind."""

import json
from types import SimpleNamespace

import pytest

from backend.embeddings import note_content_hash
from backend.service import db, memory_store

MODEL = "test-model"


@pytest.fixture
def users(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "items.db"))
    monkeypatch.setenv("DATABASE_KEY", "items-test-key")
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    monkeypatch.setenv(
        "QDRANT_COLLECTION_PREFIX", f"items_{tmp_path.name.replace('-', '_')}"
    )
    db.init_db()
    return db.register_user("alice", "correct-horse"), db.register_user(
        "bob", "another-horse"
    )


def _note_api():
    return SimpleNamespace(
        save=lambda u, t, c, key: db.save_note_idempotent(u, t, c, key),
        update=lambda u, i, t, c: db.update_note(u, i, t, c),
        delete=db.delete_note,
        search=db.search_notes,
        hybrid=lambda u, kw, vec: db.search_notes_hybrid(u, kw, vec, MODEL),
        pending=lambda: db.get_pending_note_embeddings(),
        upsert=lambda u, i, vec, h: db.upsert_note_embedding(u, i, vec, MODEL, h),
        fail=db.record_note_embedding_failure,
        write_ops=("save_note", "update_note"),
    )


def _memory_api():
    return SimpleNamespace(
        save=lambda u, t, c, key: memory_store.save_memory_idempotent(u, t, c, key),
        update=lambda u, i, t, c: memory_store.update_memory(u, i, t, c),
        delete=memory_store.delete_memory,
        search=memory_store.search_memories,
        hybrid=lambda u, kw, vec: memory_store.search_memories_hybrid(
            u, kw, vec, MODEL
        ),
        pending=lambda: memory_store.get_pending_memory_embeddings(),
        upsert=lambda u, i, vec, h: memory_store.upsert_memory_embedding(
            u, i, vec, MODEL, h
        ),
        fail=memory_store.record_memory_embedding_failure,
        write_ops=("save_memory", "update_memory"),
    )


@pytest.fixture(params=["note", "memory"])
def kind_api(request):
    return _note_api() if request.param == "note" else _memory_api()


def _ids(rows):
    return [row["id"] for row in rows]


def test_save_then_search_finds_item(users, kind_api):
    user, _ = users
    saved = kind_api.save(user, "Paris trip", "Book the train", "k1")
    assert _ids(kind_api.search(user, "paris")) == [saved["id"]]


def test_update_changes_text_and_requeues_embedding(users, kind_api):
    user, _ = users
    item_id = kind_api.save(user, "Draft", "old", "k1")["id"]
    assert kind_api.upsert(user, item_id, [1.0, 0.0], note_content_hash("Draft", "old"))
    assert item_id not in _ids(kind_api.pending())

    assert kind_api.update(user, item_id, "Final", "new words")
    assert _ids(kind_api.search(user, "new words")) == [item_id]
    assert item_id in _ids(kind_api.pending())


def test_delete_removes_item_and_blanks_idempotency_text(users, kind_api):
    user, _ = users
    item_id = kind_api.save(user, "Secret", "private text", "k1")["id"]
    assert kind_api.delete(user, item_id)
    assert kind_api.search(user, "private") == []

    conn = db.get_connection()
    try:
        rows = conn.execute(
            "SELECT operation, response_json FROM api_idempotency WHERE user_id = ?",
            (user,),
        ).fetchall()
    finally:
        conn.close()
    stored = [json.loads(r["response_json"]) for r in rows if r["operation"] in kind_api.write_ops]
    assert stored and all(s["title"] == "" and s["content"] == "" for s in stored)


def test_other_user_cannot_see_update_or_delete(users, kind_api):
    owner, other = users
    item_id = kind_api.save(owner, "Mine", "owner only", "k1")["id"]
    assert kind_api.search(other, "owner") == []
    assert not kind_api.update(other, item_id, "Stolen", "x")
    assert not kind_api.delete(other, item_id)
    assert _ids(kind_api.search(owner, "owner")) == [item_id]


def test_kinds_are_isolated(users):
    user, _ = users
    note_id = db.save_note(user, "alpha", "shared word")
    memory_id = memory_store.save_memory(user, "alpha", "shared word")
    assert _ids(db.search_notes(user, "alpha")) == [note_id]
    assert _ids(memory_store.search_memories(user, "alpha")) == [memory_id]
    # Deleting by the other kind's id must not touch this kind.
    if note_id != memory_id:
        assert not db.delete_note(user, memory_id)
        assert not memory_store.delete_memory(user, note_id)
    assert _ids(db.search_notes(user, "alpha")) == [note_id]
    assert _ids(memory_store.search_memories(user, "alpha")) == [memory_id]


def test_hybrid_rejects_stale_vector(users, kind_api):
    user, _ = users
    item_id = kind_api.save(user, "Garden", "tomatoes", "k1")["id"]
    assert kind_api.upsert(user, item_id, [1.0, 0.0], note_content_hash("Garden", "tomatoes"))
    assert _ids(kind_api.hybrid(user, "", [1.0, 0.0])) == [item_id]

    assert kind_api.update(user, item_id, "Garden", "peppers")
    # The vector is now stale, and the blank keyword matches nothing.
    assert kind_api.hybrid(user, "", [1.0, 0.0]) == []
    assert _ids(kind_api.hybrid(user, "peppers", [1.0, 0.0])) == [item_id]


def test_hybrid_search_keyword_fallback_before_reindex(users, kind_api):
    user, _ = users
    item_id = kind_api.save(user, "Backend", "Uses FastAPI", "k1")["id"]
    assert _ids(kind_api.hybrid(user, "fastapi", [0.0, 1.0])) == [item_id]


def test_idempotent_save_replays(users, kind_api):
    user, _ = users
    first = kind_api.save(user, "Once", "only once", "same-key")
    second = kind_api.save(user, "Once", "only once", "same-key")
    assert first["id"] == second["id"]
    assert _ids(kind_api.search(user, "once")) == [first["id"]]


def test_record_failure_backs_off(users, kind_api):
    user, _ = users
    item_id = kind_api.save(user, "Retry", "later", "k1")["id"]
    assert item_id in _ids(kind_api.pending())
    kind_api.fail(item_id, "temporary")
    assert item_id not in _ids(kind_api.pending())
