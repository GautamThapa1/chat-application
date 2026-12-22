"""Hybrid search and reading, with a fake embedder and in-memory Qdrant."""

import logging
import time

import pytest
from qdrant_client import QdrantClient

from backend.generated import rag_pb2
from backend.rag import documents, store
from backend.rag import server as rag_server
from backend.rag.search import merge, search
from backend.rag.vector_index import VectorIndex
from backend.rag.worker import IndexWorker
from tests.rag.conftest import code_of
from tests.rag.pdfs import make_pdf

pytestmark = pytest.mark.usefixtures("rag_db")

TOPICS = ("rent", "garden", "engine")


def embed(text):
    """One axis per topic: the meaning of "lodging cost" is rent."""
    text = text.lower().replace("lodging cost", "rent")
    vector = [float(topic in text) for topic in TOPICS] + [0.0] * 765
    return vector if any(vector) else [0.0] * 767 + [1.0]


@pytest.fixture
def index(monkeypatch):
    monkeypatch.setenv("DOCUMENT_MIN_SCORE", "0.5")
    monkeypatch.setenv("DOCUMENT_MIN_KEYWORD", "0.5")
    return VectorIndex(QdrantClient(":memory:"))


def ready(index, user, name, text):
    doc = documents.add(user, name, text if isinstance(text, bytes) else text.encode())
    IndexWorker(index, embed, "m").run_once()
    assert documents.list_documents(user)[0][0]["status"] == "ready"
    return doc["id"]


def texts(found):
    return [p["text"] for p in found]


def test_merge_puts_a_passage_in_both_lists_first():
    assert merge(["a", "b"], ["c", "b"])[0] == "b"
    assert merge([], ["x", "y"]) == ["x", "y"]


def test_meaning_and_keywords_both_find(index):
    ready(index, 1, "a.txt", "The rent is due monthly.")
    ready(index, 1, "b.txt", "Invoice number 4471.")
    assert texts(search(1, "lodging cost", 0, 6, index, embed)) == ["The rent is due monthly."]
    assert texts(search(1, "4471", 0, 6, index, embed)) == ["Invoice number 4471."]


def test_a_failing_side_leaves_the_keywords(index, caplog):
    ready(index, 1, "a.txt", "The rent is due monthly.")
    asked = []

    def broken(_):
        raise ConnectionError("MARKER")

    class Down:
        def search(self, *_):
            raise ConnectionError("MARKER")

    assert texts(search(1, "rent monthly", 0, 6, index, broken)) == ["The rent is due monthly."]
    assert texts(search(1, "rent monthly", 0, 6, Down(), embed, lambda: asked.append(1))) \
        == ["The rent is due monthly."]
    assert asked == [1]
    assert "MARKER" not in caplog.text and "rent" not in caplog.text


def test_keywords_alone_are_judged_less_strictly(index):
    ready(index, 1, "a.txt", "The pond is deep.")
    question = "pond engine today"  # one word of three
    assert search(1, question, 0, 6, index, embed) == []
    assert texts(search(1, question, 0, 6, None, None)) == ["The pond is deep."]


def test_one_document_narrows_both_sides(index):
    first = ready(index, 1, "a.txt", "The rent is due monthly.")
    ready(index, 1, "b.txt", "The rent rose in May.")
    assert texts(search(1, "rent", first, 6, index, embed)) == ["The rent is due monthly."]
    with pytest.raises(store.NotFound):
        search(1, "rent", 999, 6, index, embed)


def test_weak_matches_are_dropped(index):
    ready(index, 1, "a.txt", "The garden has a pond.")
    assert search(1, "pond depth temperature", 0, 6, index, embed) == []  # one word of three
    assert search(1, "engine", 0, 6, index, embed) == []


def test_documents_still_indexing_are_counted_not_searched(index):
    ready(index, 1, "a.txt", "The garden has a pond.")
    waiting = documents.add(1, "b.txt", b"The rent is due.")["id"]
    assert search(1, "rent", 0, 6, index, embed) == []
    assert (documents.pending(1), documents.pending(1, waiting), documents.pending(2)) == (1, 1, 0)


def test_a_leftover_or_foreign_point_never_surfaces(index):
    ready(index, 1, "a.txt", "The rent is due monthly.")
    ready(index, 2, "b.txt", "My garden is large.")

    class Careless:
        def search(self, user_id, *args):
            return index.search(1, *args) + [("gone", 0.9)]

    assert search(2, "lodging cost", 0, 6, Careless(), embed) == []


def test_reading_goes_on_without_a_gap(index):
    doc = documents.add(1, "a.pdf", make_pdf(*[f"Page {n} " + "x" * 700 for n in range(1, 6)]))["id"]
    seen, start = [], 0
    while True:
        part = documents.read_in_order(1, doc, start, 1500)
        assert (part["pages"], part["total_chunks"], len(part["passages"]) > 0) == (5, 5, True)
        seen += [p["chunk_no"] for p in part["passages"]]
        start = seen[-1] + 1
        if start == 5:
            break
    assert seen == [0, 1, 2, 3, 4]
    assert len(documents.read_in_order(1, doc, 0, 1)["passages"]) == 1  # always one
    assert documents.read_in_order(1, doc, 99, 1500)["passages"] == []


def test_no_rpc_gives_a_user_anothers_text(index, run_rag, monkeypatch):
    doc = ready(index, 1, "a.txt", "The rent is due monthly.")
    real = rag_server.create_server
    monkeypatch.setattr(rag_server, "create_server",
                        lambda **kw: real(**kw, index=index, embed_query=embed))

    async def scenario(stub, meta):
        find = rag_pb2.SearchDocumentsRequest(query="rent")
        mine = await stub.SearchDocuments(find, metadata=meta(1))
        assert [p.text for p in mine.passages] == ["The rent is due monthly."]
        assert mine.passages[0].document_id == doc
        assert not (await stub.SearchDocuments(find, metadata=meta(2))).passages
        import grpc
        for call in (stub.SearchDocuments(rag_pb2.SearchDocumentsRequest(
                         query="rent", document_id=doc), metadata=meta(2)),
                     stub.ReadDocument(rag_pb2.ReadDocumentRequest(document_id=doc),
                                       metadata=meta(2))):
            assert await code_of(call) == grpc.StatusCode.NOT_FOUND
        assert await code_of(stub.SearchDocuments(rag_pb2.SearchDocumentsRequest(query=" "),
                                                  metadata=meta(1))) \
            == grpc.StatusCode.INVALID_ARGUMENT
        read = await stub.ReadDocument(rag_pb2.ReadDocumentRequest(document_id=doc),
                                       metadata=meta(1))
        assert (read.title, read.total_chunks, len(read.passages)) == ("a.txt", 1, 1)
        for user, expected in ((1, ["a.txt"]), (2, [])):
            has = await stub.HasDocuments(rag_pb2.HasDocumentsRequest(), metadata=meta(user))
            assert (has.any, list(has.titles)) == (bool(expected), expected)

    run_rag(scenario)


def test_questions_are_never_logged(index, caplog):
    caplog.set_level(logging.DEBUG)
    ready(index, 1, "a.txt", "words")
    search(1, "MARKERQUESTION", 0, 6, index, embed)
    assert "MARKER" not in caplog.text


# ---------- Counting the questions ----------
def _today():
    return documents.usage(documents.quota_day(time.time()), 1)


def test_a_question_is_counted_apart_from_indexing(index, monkeypatch):
    monkeypatch.setenv("DOCUMENT_USER_EMBEDS_PER_DAY", "2")
    ready(index, 1, "a.txt", "The rent is due monthly.")
    before = _today()["embeds_today"]
    for _ in range(3):
        search(1, "rent", 0, 6, index, embed)
    now = _today()
    assert (now["questions_today"], now["embeds_today"]) == (3, before)
    assert now["users"][0]["question_embeds"] == 3
    ready(index, 1, "b.txt", "The garden is watered daily.")  # questions leave indexing its limit


def test_a_failed_question_embedding_is_not_counted(index):
    ready(index, 1, "a.txt", "The rent is due monthly.")

    def broken(_):
        raise ConnectionError("no")

    assert texts(search(1, "rent monthly", 0, 6, index, broken))
    assert _today()["questions_today"] == 0


def test_a_failed_count_does_not_fail_the_search(index, monkeypatch, caplog):
    ready(index, 1, "a.txt", "The rent is due monthly.")

    def broken(*_):
        raise OSError("MARKER")

    monkeypatch.setattr(documents, "count_question", broken)
    assert texts(search(1, "lodging cost", 0, 6, index, embed)) == ["The rent is due monthly."]
    assert "MARKER" not in caplog.text


def test_titles_are_the_users_newest_first():
    for user, name in ((1, "old.txt"), (2, "theirs.txt"), (1, "new.txt")):
        documents.add(user, name, name.encode())
    assert documents.titles(1) == ["new.txt", "old.txt"]
    assert documents.titles(1, limit=1) == ["new.txt"]
    assert documents.titles(3) == []
