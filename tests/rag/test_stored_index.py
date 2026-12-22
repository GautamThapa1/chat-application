"""QDRANT_URL=:memory: searches the vectors rag.db keeps, with no Qdrant."""

import subprocess
import sys

import pytest

from backend.rag import documents, index, store
from backend.rag.search import search
from backend.rag.vector_index import VectorIndex
from backend.rag.worker import IndexWorker

pytestmark = pytest.mark.usefixtures("rag_db")


def embed(text):
    text = text.lower().replace("lodging cost", "rent")
    vector = [float(topic in text) for topic in ("rent", "garden")] + [0.0] * 766
    return vector if any(vector) else [0.0] * 767 + [1.0]


def add(user, name, text, stored, model="m"):
    doc = documents.add(user, name, text.encode())
    IndexWorker(stored, embed, model).run_once()
    return doc["id"]


def test_the_setting_chooses_the_index(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    assert isinstance(index.from_env("m"), index.StoredIndex)
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    assert isinstance(index.from_env("m"), VectorIndex)


def test_a_document_becomes_ready_and_is_found_by_meaning(monkeypatch):
    monkeypatch.setenv("DOCUMENT_MIN_SCORE", "0.5")
    stored = index.StoredIndex("m")
    lease = add(1, "a.txt", "The rent is due monthly.", stored)
    add(1, "b.txt", "The garden is watered daily.", stored)
    add(2, "c.txt", "Rent of another user.", stored)
    assert [d["status"] for d in documents.list_documents(1)[0]] == ["ready", "ready"]
    assert [p["text"] for p in search(1, "lodging cost", 0, 6, stored, embed)] \
        == ["The rent is due monthly."]
    garden = documents.list_documents(1)[0][0]["id"]
    assert search(1, "lodging cost", garden, 6, stored, embed) == []
    documents.delete(1, lease)
    assert search(1, "lodging cost", 0, 6, stored, embed) == []


def test_scores_order_limit_and_minimum():
    stored = index.StoredIndex("m")
    for name, text in (("a.txt", "rent"), ("b.txt", "rent garden"), ("c.txt", "garden")):
        add(1, name, text, stored)
    query = embed("rent")
    scores = [round(score, 3) for _, score in stored.search(1, query, 10)]
    assert scores == [1.0, 0.707, 0.0]
    assert len(stored.search(1, query, 2)) == 2
    assert len(stored.search(1, query, 10, 0.5)) == 2
    assert stored.search(3, query, 10) == []
    assert stored.search(1, [0.0] * 768, 10, 0.5) == []


def test_vectors_of_another_model_are_not_compared():
    add(1, "a.txt", "rent", index.StoredIndex("old"), "old")
    assert index.StoredIndex("new").search(1, embed("rent"), 10) == []


def test_a_restart_needs_no_new_embeddings():
    add(1, "a.txt", "rent", index.StoredIndex("m"))
    asked = []
    worker = IndexWorker(index.StoredIndex("m"), lambda text: asked.append(text), "m")
    worker.run_once()
    assert asked == []
    assert worker.last_success
    assert documents.list_documents(1)[0][0]["status"] == "ready"


def test_a_move_to_qdrant_fills_it_without_new_embeddings():
    from qdrant_client import QdrantClient
    add(1, "a.txt", "rent", index.StoredIndex("m"))
    real = VectorIndex(QdrantClient(":memory:"))
    IndexWorker(real, lambda text: pytest.fail("embedded again"), "m").run_once()
    assert len(real.point_ids()) == 1
    assert store.read(lambda c: c.execute("SELECT indexed FROM document_chunks").fetchone())[0] == 1


def test_the_qdrant_library_is_not_loaded():
    code = ("import os, sys; os.environ['QDRANT_URL'] = ':memory:'; import backend.rag.main; "
            "from backend.rag import index; index.from_env('m'); assert 'qdrant_client' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
