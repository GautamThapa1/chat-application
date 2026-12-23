"""Replacing a document: the old version answers until the new one is ready."""

import grpc
import pytest
from google.genai import errors
from qdrant_client import QdrantClient

from backend.generated import rag_pb2
from backend.rag import documents, files, index, search, store
from backend.rag.vector_index import VectorIndex
from backend.rag.worker import EMBED_INTERVAL, IndexWorker
from tests.rag.pdfs import make_pdf

pytestmark = pytest.mark.usefixtures("rag_db")

REPLACED = "This document was replaced by a newer version."


class Env:
    def __init__(self, stored):
        self.now, self.texts, self.failure = 1_790_000_000, [], None
        self.index = index.StoredIndex("m") if stored else VectorIndex(QdrantClient(":memory:"))
        self.worker = IndexWorker(self.index, self.embed, "m", clock=lambda: self.now)

    def embed(self, text):
        if self.failure:
            raise self.failure
        self.texts.append(text)
        return [1.0, float(len(self.texts))] + [0.0] * 766

    def passes(self, n=1):
        for _ in range(n):
            self.worker.run_once()
            self.now += EMBED_INTERVAL

    def find(self, query, user=1):
        return [p["text"] for p in search.search(user, query, 0, 20, self.index, lambda _: [1.0] + [0.0] * 767)]


@pytest.fixture(params=[True, False], ids=["stored", "qdrant"])
def env(request):
    return Env(request.param)


def listed(user=1):
    return documents.list_documents(user)[0]


def replace(doc, data, user=1, name="new.txt"):
    return documents.replace(user, doc["id"], name, data)[0]


def ready(env, data=b"Notice is thirty days.", name="Lease"):
    doc = documents.add(1, "a.txt", data)
    env.passes()
    documents.rename(1, doc["id"], name)
    assert listed()[0]["status"] == "ready"
    return doc


def test_the_old_version_answers_until_the_new_one_is_ready(env):
    old = ready(env)
    shown = replace(old, b"Notice is forty-five days.")
    assert (shown["id"], shown["status"]) == (old["id"], "ready")
    assert shown["replacement"] | {"id": 0} == {"id": 0, "status": "uploaded", "chunks": 1, "chunks_done": 0}
    assert env.find("notice days") == ["Notice is thirty days."]
    assert (documents.titles(1), documents.pending(1), len(listed())) == (["Lease"], 0, 1)
    env.passes()
    assert env.find("notice days") == ["Notice is forty-five days."]
    [new] = listed()
    assert (new["title"], new["status"], new["replacement"]) == ("Lease", "ready", None)
    assert new["id"] != old["id"]
    kept = {row[0] for row in store.read(lambda c: c.execute("SELECT point_id FROM document_chunks").fetchall())}
    assert env.index.point_ids() == kept and len(kept) == 1
    for call in (lambda: documents.passage(1, old["id"], 0), lambda: documents.file_ref(1, old["id"]),
                 lambda: documents.read_in_order(1, old["id"], 0, 100)):
        with pytest.raises(store.NotFound, match=REPLACED):
            call()
    with pytest.raises(store.NotFound, match="Document not found."):
        documents.passage(2, old["id"], 0)


def test_unchanged_passages_are_not_embedded_again(env):
    pages = [f"Page {n} text." for n in range(1, 9)]
    old = documents.add(1, "a.pdf", make_pdf(*pages))
    env.passes()
    assert len(env.texts) == 8
    pages[3] = "Page 4 changed."
    replace(old, make_pdf(*pages), name="b.pdf")
    assert listed()[0]["replacement"]["chunks_done"] == 7
    env.passes()
    assert env.texts[8:] == ["b.pdf\n\nPage 4 changed."]
    [new] = listed()
    assert (new["status"], new["chunks"], new["chunks_done"], new["embed_calls"]) == ("ready", 8, 8, 1)


def test_a_half_embedded_version_never_reaches_a_search(env, monkeypatch):
    old = ready(env)
    monkeypatch.setenv("DOCUMENT_USER_EMBEDS_PER_DAY", "3")  # one is spent on the old version
    replace(old, make_pdf(*[f"Notice {n} new." for n in range(6)]))
    env.passes(3)
    assert listed()[0]["replacement"] | {"id": 0} \
        == {"id": 0, "status": "indexing", "chunks": 6, "chunks_done": 2}
    assert len(env.index.search(1, [1.0] + [0.0] * 767, 20)) == 1
    assert env.find("notice") == ["Notice is thirty days."]
    env.now += 86_400
    env.passes(2)
    env.now += 86_400
    env.passes(2)
    assert len(env.find("notice")) == 6 and "Notice is thirty days." not in env.find("notice")


def test_a_rename_meanwhile_is_kept(env):
    old = ready(env)
    replace(old, b"Other words.")
    documents.rename(1, old["id"], "Flat lease")
    env.passes()
    assert [d["title"] for d in listed()] == ["Flat lease"]


def test_a_file_name_title_becomes_the_new_files_name(env):
    # Seen live: garden.md was listed as juniper-house-handbook.pdf.
    old = ready(env, name="handbook.pdf")
    assert replace(old, b"Tomatoes go in bed four.", name="garden.md")["title"] == "handbook.pdf"
    env.passes()
    assert [d["title"] for d in listed()] == ["garden.md"]


def test_a_title_the_user_chose_is_kept(env):
    old = ready(env, name="House rules")
    replace(old, b"Tomatoes go in bed four.", name="garden.md")
    env.passes()
    assert [d["title"] for d in listed()] == ["House rules"]


def test_passages_are_embedded_with_the_title_the_user_chose(env):
    old = ready(env, name="House rules")
    before = len(env.texts)
    replace(old, b"Tomatoes go in bed four.", name="scan0023.txt")
    env.passes()
    assert env.texts[before:] == ["House rules\n\nTomatoes go in bed four."]


def test_a_file_name_renamed_meanwhile_keeps_the_users_title(env):
    old = ready(env, name="handbook.pdf")
    replace(old, b"Tomatoes go in bed four.", name="garden.md")
    documents.rename(1, old["id"], "House rules")
    env.passes()
    assert [d["title"] for d in listed()] == ["House rules"]


@pytest.mark.parametrize("data, message", [
    (b"Notice is thirty days.", "This is the same file."),
    (b"Another one.", "You already have this file in another document."),
    (b"   ", "No text was found in this file, so the current version was kept."),
    (make_pdf(""), "No text was found in this file, so the current version was kept."),
    (make_pdf("x", password="p"), "."),
])
def test_a_refused_file_changes_nothing(env, data, message):
    documents.add(1, "b.txt", b"Another one.")
    old = ready(env)
    before = listed()
    with pytest.raises(store.InvalidInput, match=message):
        replace(old, data)
    assert listed() == before


def test_limits_count_the_new_version_instead_of_the_old(env, monkeypatch):
    old = ready(env)
    monkeypatch.setenv("DOCUMENT_MAX_PER_USER", "1")
    monkeypatch.setenv("DOCUMENT_MAX_CHUNKS_PER_USER", "1")
    monkeypatch.setenv("DOCUMENT_MAX_TOTAL_CHUNKS", "1")
    replace(old, b"New words.")
    replace(old, b"Newer words.")
    with pytest.raises(store.InvalidInput, match="full"):
        replace(old, make_pdf("One.", "Two."))
    assert listed()[0]["replacement"]["chunks"] == 1  # the refused one did not drop it


def test_a_second_replace_drops_the_waiting_one(env):
    old = ready(env)
    first = replace(old, b"First new.")["replacement"]["id"]
    second = replace(old, b"Second new.")["replacement"]["id"]
    assert first != second
    assert replace(old, b"Second new.")["replacement"]["id"] == second  # a retried request
    env.passes(2)
    assert env.find("second new") == ["Second new."]
    assert store.read(lambda c: c.execute("SELECT COUNT(*) FROM documents").fetchone()[0]) == 1


def test_deleting_the_old_one_deletes_its_replacement(env):
    old = ready(env)
    replace(old, b"New words.")
    removed = documents.delete(1, old["id"])
    assert len(removed) == 2
    for key in removed:  # as the service does
        env.index.delete_document(key)
    env.passes(2)
    count = "SELECT (SELECT COUNT(*) FROM documents) + (SELECT COUNT(*) FROM document_chunks)"
    assert store.read(lambda c: c.execute(count).fetchone()[0]) == 0
    assert len(env.index.point_ids()) == 0


def test_a_failed_version_can_be_retried_or_dropped(env):
    old = ready(env)
    new = replace(old, b"New words.")["replacement"]["id"]
    env.failure = errors.ClientError(400, {"error": {"message": "x", "status": "INVALID_ARGUMENT"}})
    for _ in range(documents.MAX_ATTEMPTS):
        env.passes()
        env.now += 100
    assert (listed()[0]["status"], listed()[0]["replacement"]["status"]) == ("ready", "failed")
    assert env.find("notice days") == ["Notice is thirty days."]
    env.failure = None
    documents.retry(1, new)
    assert listed()[0]["replacement"]["status"] == "uploaded"
    documents.delete(1, new)  # Keep current version
    assert (listed()[0]["id"], listed()[0]["replacement"]) == (old["id"], None)
    replace(old, b"New words.")
    env.passes(2)
    assert env.find("new words") == ["New words."]


def test_a_document_that_does_not_answer_is_replaced_at_once(env):
    old = documents.add(1, "Scan.pdf", make_pdf(""))
    assert old["status"] == "no_text"
    new = replace(old, b"Real words.")
    assert (new["title"], new["status"], new["replacement"]) == ("new.txt", "uploaded", None)
    assert [d["id"] for d in listed()] == [new["id"]]


def test_after_two_replaces_the_first_id_says_replaced_until_the_document_is_deleted(env):
    first = ready(env)
    replace(first, b"Second words.")
    env.passes()
    replace(listed()[0], b"Third words.")
    env.passes()
    with pytest.raises(store.NotFound, match=REPLACED):
        documents.passage(1, first["id"], 0)
    documents.delete(1, listed()[0]["id"])
    with pytest.raises(store.NotFound, match="Document not found."):
        documents.passage(1, first["id"], 0)


def test_uploading_a_file_that_waits_as_a_new_version_is_refused(env):
    old = ready(env)
    replace(old, b"New words.")
    with pytest.raises(store.InvalidInput, match="already being added as a new version"):
        documents.add(1, "x.txt", b"New words.")


def test_another_users_document_is_not_found(env):
    old = ready(env)
    with pytest.raises(store.NotFound, match="Document not found."):
        replace(old, b"New words.", user=2)
    assert listed()[0]["replacement"] is None


def test_a_database_from_before_gains_the_column(rag_db):
    doc = documents.add(1, "a.txt", b"Old words.")

    def age(conn):
        conn.execute("DROP INDEX IF EXISTS documents_replaces")
        conn.execute("ALTER TABLE documents DROP COLUMN replaces")
        conn.execute("DROP TABLE replaced_documents")
    store.write(age)
    store.init_db()
    assert listed()[0] == doc


def test_files_follow_the_version(run_rag, monkeypatch):
    async def scenario(stub, meta):
        first, second = make_pdf("One."), make_pdf("Two.")
        monkeypatch.setenv("DOCUMENT_FILES_USER_BYTES", str(len(first) + 20))  # room for one
        doc = await stub.AddDocument(rag_pb2.AddDocumentRequest(filename="a.pdf", data=first), metadata=meta(1))
        env = Env(stored=True)
        env.passes()
        shown = await stub.ReplaceDocument(rag_pb2.ReplaceDocumentRequest(
            document_id=doc.id, filename="b.pdf", data=second), metadata=meta(1))
        assert (shown.id, shown.has_file, shown.replacement.chunks) == (doc.id, True, 1)
        ref = rag_pb2.DocumentRef
        assert (await stub.GetDocumentFile(ref(document_id=doc.id), metadata=meta(1))).data == first
        env.passes()
        [new] = (await stub.ListDocuments(rag_pb2.ListDocumentsRequest(), metadata=meta(1))).documents
        assert new.has_file and not new.HasField("replacement")
        assert (await stub.GetDocumentFile(ref(document_id=new.id), metadata=meta(1))).data == second
        assert files.kept(documents.keys()) == documents.keys()
        count = files.get_connection().execute("SELECT COUNT(*) FROM files").fetchone()[0]
        assert count == 1
        with pytest.raises(grpc.aio.AioRpcError, match=REPLACED):
            await stub.GetDocumentFile(ref(document_id=doc.id), metadata=meta(1))
    run_rag(scenario)
