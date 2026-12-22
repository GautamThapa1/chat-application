"""The Qdrant side, on the client's in-memory mode."""

import uuid

import pytest
from qdrant_client import QdrantClient

from backend.rag.vector_index import VectorIndex, WrongSize


def vec(*head):
    return list(head) + [0.0] * (768 - len(head))


def point(user, doc, number, vector):
    return {"point_id": str(uuid.uuid4()), "user_id": user, "document_key": doc,
            "chunk_no": number, "vector": vector}


@pytest.fixture
def index():
    made = VectorIndex(QdrantClient(":memory:"))
    made.ensure()
    return made


def test_search_is_scoped_to_the_user_and_the_document(index):
    mine, other_doc, theirs = (point(1, "a", 0, vec(1, 0)), point(1, "b", 0, vec(1, 1)),
                               point(2, "c", 0, vec(1, 0)))
    index.upsert([mine, other_doc, theirs])
    assert [p for p, _ in index.search(1, vec(1, 0), 10)] == [mine["point_id"],
                                                             other_doc["point_id"]]
    assert [p for p, _ in index.search(2, vec(1, 0), 10)] == [theirs["point_id"]]
    assert index.search(3, vec(1, 0), 10) == []
    assert [p for p, _ in index.search(1, vec(1, 0), 10, document_key="b")] \
        == [other_doc["point_id"]]
    assert index.search(1, vec(1, 0), 10, document_key="c") == []  # not this user's
    assert [p for p, _ in index.search(1, vec(1, 0), 10, min_score=0.9)] == [mine["point_id"]]


def test_deleting(index):
    points = [point(1, "a", 0, vec(1)), point(1, "a", 1, vec(1)), point(1, "b", 0, vec(1))]
    index.upsert(points)
    index.delete_document("a")
    assert index.point_ids() == {points[2]["point_id"]}
    index.delete_points([points[2]["point_id"]])
    assert index.point_ids() == set()
    index.delete_points([])


def test_every_point_is_listed_past_one_page(index):
    points = [point(1, "a", n, vec(1, n)) for n in range(1100)]
    index.upsert(points)
    assert index.point_ids() == {p["point_id"] for p in points}


def test_the_payload_holds_no_text(index):
    index.upsert([point(1, "a", 0, vec(1)) | {"text": "secret", "title": "secret"}])
    stored = index.client.scroll("document_chunks", with_payload=True)[0][0]
    assert stored.payload == {"user_id": 1, "document_key": "a", "chunk_no": 0}


def test_ensure_can_run_twice_and_never_replaces_another_size():
    from qdrant_client import models

    client = QdrantClient(":memory:")
    VectorIndex(client).ensure()
    VectorIndex(client).ensure()
    other = QdrantClient(":memory:")
    other.create_collection("document_chunks", vectors_config=models.VectorParams(
        size=8, distance=models.Distance.COSINE))
    with pytest.raises(WrongSize):
        VectorIndex(other).ensure()
    assert other.collection_exists("document_chunks")
