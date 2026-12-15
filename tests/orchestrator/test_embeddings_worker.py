"""The orchestrator's embedding worker: records' item jobs (plan 2b, task 5)."""

from backend.llm.embeddings import EMBEDDING_DIMENSIONS
from backend.orchestrator.embeddings_worker import EmbeddingWorker
from backend.orchestrator.grpc_session import Identity
from backend.orchestrator.llm_ports import RemoteData
from backend.records import items, store

USER = 7


def _vector_count():
    return store.read(lambda conn: conn.execute(
        "SELECT COUNT(*) FROM item_vectors").fetchone()[0])


def _worker(records, embed):
    return EmbeddingWorker(records_stub=records, embed=embed, model="test-embed")


def test_saved_note_gets_a_vector_from_the_orchestrator_worker(records_runtime):
    items.save("note", USER, "Boiler", "service in May", "k1")
    embedded = []

    def embed(text):
        embedded.append(text)
        return [0.25] * EMBEDDING_DIMENSIONS

    worker = _worker(records_runtime, embed)
    assert worker.run_once() is True
    assert len(embedded) == 1 and _vector_count() == 1
    assert worker.run_once() is False  # nothing left


def test_a_failed_embedding_is_retried_later(records_runtime):
    items.save("note", USER, "Later", "text", "k1")

    def broken(text):
        raise TimeoutError("slow")

    worker = _worker(records_runtime, broken)
    worker.run_once()
    assert _vector_count() == 0
    assert worker.run_once() is False  # waiting for its retry time


def test_search_passes_the_query_vector(records_runtime):
    items.save("note", USER, "Boiler", "service in May", "k1")
    _worker(records_runtime, lambda text: [0.25] * EMBEDDING_DIMENSIONS).run_once()
    found = RemoteData(None, Identity(user_id=USER, timezone="UTC"),
                       records=records_runtime).search_notes_hybrid(
        USER, "unrelated words", [0.25] * EMBEDDING_DIMENSIONS, "test-embed")
    assert [n["title"] for n in found] == ["Boiler"]
