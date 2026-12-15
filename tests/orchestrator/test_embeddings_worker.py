"""The orchestrator's embedding worker (plan 3, task 3)."""

from backend.chat import db
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.llm.embeddings import EMBEDDING_DIMENSIONS
from backend.orchestrator.embeddings_worker import EmbeddingWorker
from backend.orchestrator.grpc_session import Identity
from backend.orchestrator.llm_ports import RemoteData


class _NoRecords:
    def JournalVectorsNeeded(self, request, metadata=None, timeout=None):
        return type("R", (), {"jobs": []})()


def _vector_count():
    conn = db.get_connection()
    try:
        return conn.execute("SELECT COUNT(*) FROM item_vectors").fetchone()[0]
    finally:
        conn.close()


def test_saved_note_gets_a_vector_from_the_orchestrator_worker(grpc_runtime):
    user_id, _, _, _, start_server = grpc_runtime
    stub = start_server(_Client())
    db.save_note(user_id, "Boiler", "service in May")
    embedded = []

    def embed(text):
        embedded.append(text)
        return [0.25] * EMBEDDING_DIMENSIONS

    worker = EmbeddingWorker(chat_stub=stub, records_stub=_NoRecords(), embed=embed,
                             model="test-embed")
    assert worker.run_once() is True
    assert len(embedded) == 1 and _vector_count() == 1
    assert worker.run_once() is False  # nothing left


def test_a_failed_embedding_is_retried_later(grpc_runtime):
    user_id, _, _, _, start_server = grpc_runtime
    stub = start_server(_Client())
    db.save_note(user_id, "Later", "text")

    def broken(text):
        raise TimeoutError("slow")

    worker = EmbeddingWorker(chat_stub=stub, records_stub=_NoRecords(), embed=broken,
                             model="test-embed")
    worker.run_once()
    assert _vector_count() == 0
    assert worker.run_once() is False  # waiting for its retry time


def test_search_passes_the_query_vector(grpc_runtime):
    user_id, _, _, _, start_server = grpc_runtime
    stub = start_server(_Client())
    db.save_note(user_id, "Boiler", "service in May")
    EmbeddingWorker(chat_stub=stub, records_stub=_NoRecords(),
                    embed=lambda text: [0.25] * EMBEDDING_DIMENSIONS,
                    model="test-embed").run_once()
    found = RemoteData(stub, Identity(user_id=user_id, timezone="UTC")).search_notes_hybrid(
        user_id, "unrelated words", [0.25] * EMBEDDING_DIMENSIONS, "test-embed")
    assert [n["title"] for n in found] == ["Boiler"]
