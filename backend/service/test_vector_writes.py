"""Qdrant is never called while the SQLite write lock is held.

A slow Qdrant call inside a write transaction blocks every other writer, which
gives up after the 5 s busy timeout ("database is locked"), including the save
of a finished chat reply. Vector deletes therefore run after the commit, and
embedding upserts run before a short transaction that re-checks the content.
"""

import pytest

from backend.conversation_chunks import chunk_conversation, conversation_snapshot_hash
from backend.embeddings import note_content_hash
from backend.service import db, memory_store

MODEL = "test-model"


def write_lock_held() -> bool:
    """True if another connection cannot start a write transaction right now."""
    probe = db.get_connection()
    try:
        probe.execute("PRAGMA busy_timeout = 0")
        probe.execute("BEGIN IMMEDIATE")
        probe.rollback()
        return False
    except Exception as exc:
        if "locked" in str(exc) or "busy" in str(exc):
            return True
        raise
    finally:
        probe.close()


class FakeQdrant:
    """Records every vector call and whether the write lock was held."""

    def __init__(self):
        self.calls = []

    def upsert(self, *, record_id, user_id, vector, model, content_hash, entity="items", kind=None):
        self.calls.append(("upsert", entity, record_id, write_lock_held()))
        return f"collection-{entity}"

    def delete_points(self, collection, point_ids):
        self.calls.append(("delete", collection, list(point_ids), write_lock_held()))

    def deletes(self):
        return [(c, ids) for kind, c, ids, _ in self.calls if kind == "delete"]

    def under_lock(self):
        return [call for call in self.calls if call[-1]]


@pytest.fixture
def qdrant(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "vectors.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    db.init_db()
    fake = FakeQdrant()
    monkeypatch.setattr(db.note_vector_index, "upsert", fake.upsert)
    monkeypatch.setattr(db.note_vector_index, "delete_points", fake.delete_points)
    return fake


@pytest.fixture
def user():
    return db.register_user("vector_user", "correct-horse")


def indexed_note(user_id, title="Project", content="A stable context"):
    note_id = db.save_note(user_id, title, content)
    assert db.upsert_note_embedding(
        user_id, note_id, [1.0, 0.0], MODEL, note_content_hash(title, content)
    )
    return note_id


def indexed_memory(user_id, title="Style", content="Prefers short answers"):
    memory_id = memory_store.save_memory(user_id, title, content)
    assert memory_store.upsert_memory_embedding(
        user_id, memory_id, [1.0, 0.0], MODEL, note_content_hash(title, content)
    )
    return memory_id


def index_conversation(user_id, conversation_id):
    messages = db.get_conversation_messages(user_id, conversation_id)
    chunks = chunk_conversation(conversation_id, messages)
    return db.upsert_conversation_embeddings(
        user_id, conversation_id, chunks,
        {chunk["chunk_id"]: [1.0, 0.0] for chunk in chunks},
        MODEL, conversation_snapshot_hash(messages),
    )


def indexed_conversation(user_id):
    conversation_id = db.create_conversation(user_id, "Chat")["id"]
    db.save_conversation(user_id, conversation_id, "Question", "Answer", "seed")
    assert index_conversation(user_id, conversation_id)
    return conversation_id


def messages(user_id, conversation_id):
    return db.get_conversation_messages(user_id, conversation_id)


# ---- every write path that touches Qdrant --------------------------------- #
def update_note(u):
    assert db.update_note(u, indexed_note(u), "Project", "Changed")


def update_note_idempotent(u):
    assert db.update_note_idempotent(u, indexed_note(u), "Project", "Changed", "k")["found"]


def delete_note(u):
    assert db.delete_note(u, indexed_note(u))


def clear_notes(u):
    indexed_note(u)
    assert db.clear_notes(u) == 1


def clear_notes_idempotent(u):
    indexed_note(u)
    assert db.clear_notes_idempotent(u, "k") == {"deleted_count": 1}


def update_memory_idempotent(u):
    result = memory_store.update_memory_idempotent(u, indexed_memory(u), "Style", "Long", "k")
    assert result["found"]


def delete_memory(u):
    assert memory_store.delete_memory(u, indexed_memory(u))


def delete_memory_idempotent(u):
    assert memory_store.delete_memory_idempotent(u, indexed_memory(u), "k")["success"]


def edit_message(u):
    cid = indexed_conversation(u)
    assert db.edit_conversation_message(u, cid, messages(u, cid)[0]["id"], "Edited")[0]


def replace_edited_turn(u):
    cid = indexed_conversation(u)
    assert db.replace_edited_turn(u, cid, messages(u, cid)[0]["id"], "Edited", "New", "r")


def regenerate(u):
    cid = indexed_conversation(u)
    assert db.replace_assistant_response(u, cid, messages(u, cid)[1]["id"], "New", "r")


def delete_conversation(u):
    assert db.delete_conversation(u, indexed_conversation(u))


def reindex_conversation(u):
    cid = indexed_conversation(u)
    db.save_conversation(u, cid, "More", "Reply", "second")
    assert index_conversation(u, cid)


WRITES = [
    update_note, update_note_idempotent, delete_note, clear_notes,
    clear_notes_idempotent, update_memory_idempotent, delete_memory,
    delete_memory_idempotent, edit_message, replace_edited_turn, regenerate,
    delete_conversation, reindex_conversation,
]


@pytest.mark.parametrize("write", WRITES, ids=lambda write: write.__name__)
def test_qdrant_is_never_called_under_the_write_lock(qdrant, user, write):
    write(user)

    assert qdrant.calls, "the scenario should reach Qdrant"
    assert qdrant.under_lock() == []


@pytest.mark.parametrize("write", [w for w in WRITES if w is not reindex_conversation],
                         ids=lambda write: write.__name__)
def test_writes_still_remove_the_old_vectors(qdrant, user, write):
    write(user)

    assert qdrant.deletes(), "the old vector should be removed"


# ---- deletes are sent only after a successful commit ---------------------- #
def test_a_rolled_back_delete_leaves_the_vector(qdrant, user, monkeypatch):
    note_id = indexed_note(user)

    def fail(*args, **kwargs):
        raise RuntimeError("injected after the delete was planned")

    monkeypatch.setattr(db, "_forget_stored_text", fail)
    with pytest.raises(RuntimeError):
        db.delete_note(user, note_id)

    assert qdrant.deletes() == []
    assert db.search_notes(user, "stable")[0]["id"] == note_id


def test_a_failed_idempotent_write_sends_no_delete(qdrant, user, monkeypatch):
    note_id = indexed_note(user)
    real_execute = db.run_idempotent_request

    def not_a_dict(user_id, key, operation, payload, execute):
        return real_execute(user_id, key, operation, payload,
                            lambda conn: (execute(conn), "not a dict")[1])

    monkeypatch.setattr(db, "run_idempotent_request", not_a_dict)
    with pytest.raises(TypeError):
        db.update_note_idempotent(user, note_id, "Project", "Changed", "k")

    assert qdrant.deletes() == []


# ---- upserts re-check the content before they are recorded ---------------- #
def test_note_changed_during_the_upsert_is_not_recorded(qdrant, user, monkeypatch):
    note_id = db.save_note(user, "Project", "Old text")
    upsert = qdrant.upsert

    def change_note_meanwhile(**kwargs):
        db.update_note(user, note_id, "Project", "New text")
        return upsert(**kwargs)

    monkeypatch.setattr(db.note_vector_index, "upsert", change_note_meanwhile)
    assert not db.upsert_note_embedding(
        user, note_id, [1.0, 0.0], MODEL, note_content_hash("Project", "Old text")
    )
    # Not indexed, and the update queued a job that re-embeds the new text.
    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT 1 FROM item_embedding_index WHERE item_id = ?", (note_id,)
        ).fetchone() is None
        assert conn.execute(
            "SELECT 1 FROM item_embedding_jobs WHERE item_id = ?", (note_id,)
        ).fetchone() is not None
    finally:
        conn.close()


def test_note_deleted_during_the_upsert_has_its_new_vector_removed(qdrant, user, monkeypatch):
    note_id = db.save_note(user, "Project", "Text")
    upsert = qdrant.upsert

    def delete_note_meanwhile(**kwargs):
        db.delete_note(user, note_id)
        return upsert(**kwargs)

    monkeypatch.setattr(db.note_vector_index, "upsert", delete_note_meanwhile)
    assert not db.upsert_note_embedding(
        user, note_id, [1.0, 0.0], MODEL, note_content_hash("Project", "Text")
    )

    assert ("collection-items", [note_id]) in qdrant.deletes()


def test_memory_deleted_during_the_upsert_has_its_new_vector_removed(qdrant, user, monkeypatch):
    memory_id = memory_store.save_memory(user, "Style", "Short")
    upsert = qdrant.upsert

    def delete_memory_meanwhile(**kwargs):
        memory_store.delete_memory(user, memory_id)
        return upsert(**kwargs)

    monkeypatch.setattr(db.note_vector_index, "upsert", delete_memory_meanwhile)
    assert not memory_store.upsert_memory_embedding(
        user, memory_id, [1.0, 0.0], MODEL, note_content_hash("Style", "Short")
    )

    assert ("collection-items", [memory_id]) in qdrant.deletes()


def test_conversation_changed_during_the_upsert_is_not_recorded(qdrant, user, monkeypatch):
    cid = db.create_conversation(user, "Chat")["id"]
    db.save_conversation(user, cid, "Question", "Answer", "seed")
    old = messages(user, cid)
    chunks = chunk_conversation(cid, old)
    upsert = qdrant.upsert

    def reply_meanwhile(**kwargs):
        db.save_conversation(user, cid, "More", "Reply", f"late-{len(qdrant.calls)}")
        return upsert(**kwargs)

    monkeypatch.setattr(db.note_vector_index, "upsert", reply_meanwhile)
    assert not db.upsert_conversation_embeddings(
        user, cid, chunks, {c["chunk_id"]: [1.0, 0.0] for c in chunks},
        MODEL, conversation_snapshot_hash(old),
    )
    assert db.get_conversation_embedding_index(user, cid) == []


def test_reused_chunk_vector_removed_meanwhile_keeps_the_job(qdrant, user, monkeypatch):
    # The same text is saved again (e.g. a regeneration with identical output):
    # its chunk vector is deleted, so it may no longer be reused.
    cid = indexed_conversation(user)
    db.save_conversation(user, cid, "More", "Reply", "second")
    current = messages(user, cid)
    chunks = chunk_conversation(cid, current)
    upsert = qdrant.upsert

    def regenerate_same_text_meanwhile(**kwargs):
        db.replace_assistant_response(user, cid, current[1]["id"], "Answer", "regen")
        return upsert(**kwargs)

    monkeypatch.setattr(db.note_vector_index, "upsert", regenerate_same_text_meanwhile)
    result = db.upsert_conversation_embeddings(
        user, cid, chunks, {c["chunk_id"]: [1.0, 0.0] for c in chunks},
        MODEL, conversation_snapshot_hash(current),
    )

    assert not result
    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT 1 FROM conversation_embedding_jobs WHERE conversation_id = ?", (cid,)
        ).fetchone() is not None
    finally:
        conn.close()


def test_vector_search_filters_by_kind(tmp_path, monkeypatch):
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    monkeypatch.setenv("QDRANT_COLLECTION_PREFIX", f"kind_{tmp_path.name.replace('-', '_')}")
    index = db.note_vector_index
    for record_id, kind in [(1, "note"), (2, "memory")]:
        index.upsert(
            record_id=record_id, user_id=9, vector=[1.0, 0.0], model=MODEL,
            content_hash="h", entity="items", kind=kind,
        )
    found = index.search(user_id=9, vector=[1.0, 0.0], model=MODEL, limit=5,
                         entity="items", kind="memory")
    assert [point_id for point_id, _ in found] == [2]


def test_notes_and_memories_share_one_collection(monkeypatch):
    monkeypatch.setenv("QDRANT_COLLECTION_PREFIX", "app")
    monkeypatch.delenv("QDRANT_ITEM_COLLECTION_PREFIX", raising=False)
    name = db.note_vector_index.collection_name(MODEL, 2, "items")
    assert name.startswith("app_items_")


def test_conversation_collection_name_unchanged(monkeypatch):
    monkeypatch.setenv("QDRANT_COLLECTION_PREFIX", "app")
    monkeypatch.delenv("QDRANT_CONVERSATION_COLLECTION_PREFIX", raising=False)
    monkeypatch.delenv("QDRANT_MEMORY_COLLECTION_PREFIX", raising=False)
    import hashlib

    suffix = hashlib.sha256(f"{MODEL}:2".encode()).hexdigest()[:12]
    assert db.note_vector_index.collection_name(MODEL, 2, "conversations") == (
        f"app_conversations_{suffix}"
    )


def test_item_and_conversation_prefixes_must_differ(monkeypatch):
    monkeypatch.setenv("QDRANT_ITEM_COLLECTION_PREFIX", "same")
    monkeypatch.setenv("QDRANT_CONVERSATION_COLLECTION_PREFIX", "same")
    with pytest.raises(ValueError):
        db.note_vector_index.collection_name(MODEL, 2, "conversations")
