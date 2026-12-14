from backend.chat.grpc_test_support import make_user
import backend.chat.db as db
from backend.chat import embedding_worker, memory_store, text_items


def _setup_database(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    db.init_db()
    return make_user("alice", "correct-horse")


def test_worker_indexes_queued_note_with_existing_note_id(tmp_path, monkeypatch):
    user_id = _setup_database(tmp_path, monkeypatch)
    note_id = db.save_note(user_id, "Plan", "launch checklist")
    worker = embedding_worker.NoteEmbeddingWorker()
    original_upsert = text_items.upsert_embedding

    def upsert_and_stop(*args):
        indexed = original_upsert(*args)
        worker._stop_event.set()
        return indexed

    monkeypatch.setattr(
        embedding_worker,
        "embed_text",
        lambda *args, **kwargs: [1.0, 0.0],
    )
    monkeypatch.setattr(text_items, "upsert_embedding", upsert_and_stop)

    worker._process_jobs(object())

    results = db.search_notes_hybrid(user_id, "", [1.0, 0.0], "gemini-embedding-001")
    assert [note["id"] for note in results] == [note_id]
    assert results[0]["title"] == "Plan"


def test_worker_indexes_queued_memory_in_its_own_collection(tmp_path, monkeypatch):
    user_id = _setup_database(tmp_path, monkeypatch)
    memory_id = memory_store.save_memory(
        user_id, "Answer style", "Prefers concise answers"
    )
    worker = embedding_worker.EmbeddingWorker()
    original_upsert = text_items.upsert_embedding

    def upsert_and_stop(*args):
        indexed = original_upsert(*args)
        worker._stop_event.set()
        return indexed

    monkeypatch.setattr(
        embedding_worker,
        "embed_text",
        lambda *args, **kwargs: [1.0, 0.0],
    )
    monkeypatch.setattr(text_items, "upsert_embedding", upsert_and_stop)

    worker._process_jobs(object())

    results = memory_store.search_memories_hybrid(
        user_id,
        "",
        [1.0, 0.0],
        "gemini-embedding-001",
    )
    assert [memory["id"] for memory in results] == [memory_id]


def test_worker_retries_a_failed_memory_embedding(tmp_path, monkeypatch):
    user_id = _setup_database(tmp_path, monkeypatch)
    memory_id = memory_store.save_memory(
        user_id, "Answer style", "Prefers concise answers"
    )
    worker = embedding_worker.EmbeddingWorker()
    original_record_failure = text_items.record_failure

    def record_failure_and_stop(failed_id, error):
        original_record_failure(failed_id, error)
        worker._stop_event.set()

    def fail_embedding(*args, **kwargs):
        raise RuntimeError("temporary embedding failure")

    monkeypatch.setattr(embedding_worker, "embed_text", fail_embedding)
    monkeypatch.setattr(text_items, "record_failure", record_failure_and_stop)

    worker._process_jobs(object())

    assert memory_store.search_memories(user_id, "concise")[0]["id"] == memory_id
    conn = db.get_connection()
    try:
        job = conn.execute(
            """SELECT attempts, last_error FROM item_embedding_jobs
                 WHERE item_id = ?""",
            (memory_id,),
        ).fetchone()
        assert job["attempts"] == 1
        assert job["last_error"] == "temporary embedding failure"
    finally:
        conn.close()


def test_worker_records_embedding_failure_and_keeps_note(tmp_path, monkeypatch):
    user_id = _setup_database(tmp_path, monkeypatch)
    note_id = db.save_note(user_id, "Plan", "launch checklist")
    worker = embedding_worker.NoteEmbeddingWorker()
    original_record_failure = text_items.record_failure

    def record_failure_and_stop(failed_note_id, error):
        original_record_failure(failed_note_id, error)
        worker._stop_event.set()

    def fail_embedding(*args, **kwargs):
        raise RuntimeError("temporary embedding failure")

    monkeypatch.setattr(embedding_worker, "embed_text", fail_embedding)
    monkeypatch.setattr(text_items, "record_failure", record_failure_and_stop)

    worker._process_jobs(object())

    assert db.search_notes(user_id, "launch checklist")[0]["id"] == note_id
    assert db.get_pending_note_embeddings() == []
    conn = db.get_connection()
    try:
        job = conn.execute(
            "SELECT attempts, last_error FROM item_embedding_jobs WHERE item_id = ?",
            (note_id,),
        ).fetchone()
        assert job["attempts"] == 1
        assert job["last_error"] == "temporary embedding failure"
    finally:
        conn.close()


def test_worker_restart_reclaims_expired_embedding_job(tmp_path, monkeypatch):
    user_id = _setup_database(tmp_path, monkeypatch)
    db.save_note(user_id, "Restart", "worker lease")
    first = embedding_worker.NoteEmbeddingWorker()
    second = embedding_worker.NoteEmbeddingWorker()

    first_jobs = db.get_pending_note_embeddings(
        20, lease_owner=first._lease_owner
    )
    second_jobs = db.get_pending_note_embeddings(
        20, lease_owner=second._lease_owner
    )
    assert len(first_jobs) == 1
    assert second_jobs == []

    conn = db.get_connection()
    try:
        with conn:
            conn.execute(
                "UPDATE item_embedding_jobs SET lease_until = 0"
            )
    finally:
        conn.close()

    reclaimed = db.get_pending_note_embeddings(
        20, lease_owner=second._lease_owner
    )
    assert [job["id"] for job in reclaimed] == [first_jobs[0]["id"]]


def test_journal_entries_without_a_vector_get_one_from_the_worker(tmp_path, monkeypatch):
    """The worker asks records which journal entries need a vector, embeds them
    and hands the vectors back (records calls no outside API). Seen in the
    container: a missing import made this path fail on every poll."""
    from backend.chat import embedding_worker as worker_module
    from backend.chat.proposal_testing import add_journal_entry
    from backend.records import store as records_store

    _setup_database(tmp_path, monkeypatch)
    user_id = make_user("journal_vectors", "correct-horse")
    entry_id = add_journal_entry(user_id, {
        "title": "Hike", "content": "Up the hill", "event_date": "2026-12-01",
        "category": "personal", "tags": []})
    monkeypatch.setattr(worker_module, "embed_text", lambda *a, **k: [0.1, 0.2, 0.3])

    worker = worker_module.EmbeddingWorker(batch_size=5, poll_interval=0)
    assert worker._index_journal(client=None) is True

    conn = records_store.get_connection()
    try:
        stored = conn.execute("SELECT entry_id, dimensions FROM journal_vectors").fetchall()
    finally:
        conn.close()
    assert [tuple(row) for row in stored] == [(entry_id, 3)]
    assert worker._index_journal(client=None) is False  # nothing left to do
