"""Documents in rag.db: what is accepted, who sees it, and what a delete removes."""

from concurrent.futures import ThreadPoolExecutor

import grpc
import pytest

from backend.generated import rag_pb2
from backend.llm.chunking import split_text
from backend.rag import document_text, documents, passages, store
from backend.rag.blocks import Text
from tests.rag.conftest import code_of
from tests.rag.pdfs import make_pdf


def _count(table: str) -> int:
    return store.read(lambda c: c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def test_same_content_returns_the_existing_document(rag_db):
    a = documents.add(1, "a.txt", b"hello world")
    b = documents.add(1, "b.txt", b"hello world")
    assert a["id"] == b["id"] and a["status"] == "uploaded"
    assert (a["chunks"], a["chunks_done"], a["title"]) == (1, 0, "a.txt")
    assert documents.add(2, "a.txt", b"hello world")["id"] != a["id"]


def test_the_same_file_uploaded_twice_at_once_is_one_document(rag_db):
    with ThreadPoolExecutor(8) as pool:
        added = list(pool.map(lambda n: documents.add(1, f"{n}.txt", b"same words"), range(8)))
    assert len({doc["id"] for doc in added}) == 1
    assert documents.list_documents(1)[1] == 1 and _count("document_chunks") == 1


def test_another_user_cannot_see_or_change(rag_db):
    doc = documents.add(1, "a.txt", b"secret")
    assert documents.list_documents(2) == ([], 0)
    for call in (lambda: documents.passage(2, doc["id"], 0), lambda: documents.delete(2, doc["id"]),
                 lambda: documents.rename(2, doc["id"], "mine"),
                 lambda: documents.retry(2, doc["id"])):
        with pytest.raises(store.NotFound):
            call()
    assert documents.passage(1, doc["id"], 0)["text"] == "secret"


def test_delete_removes_the_chunks(rag_db):
    doc = documents.add(1, "a.txt", b"hello world")
    assert documents.delete(1, doc["id"])
    assert documents.list_documents(1) == ([], 0)
    assert _count("documents") == 0 and _count("document_chunks") == 0
    with pytest.raises(store.NotFound):
        documents.passage(1, doc["id"], 0)


@pytest.mark.parametrize("name,data", [("a.txt", b"\x00\x01"), ("a.txt", b"\xff\xfe\xfa"),
                                       ("a.pdf", b"%PDF-broken"), ("a.png", b"\x89PNG\r\n\x1a\n"),
                                       ("a.pdf", b"plain words"), ("noname", b"plain words")])
def test_unreadable_files_are_refused_and_store_nothing(rag_db, name, data):
    with pytest.raises(store.InvalidInput):
        documents.add(1, name, data)
    assert documents.list_documents(1)[1] == 0 and _count("document_chunks") == 0


def test_a_password_protected_pdf_says_so(rag_db):
    with pytest.raises(store.InvalidInput, match="This PDF is password protected."):
        documents.add(1, "a.pdf", make_pdf("hidden", password="pw"))


def test_a_pdf_keeps_its_page_numbers(rag_db):
    doc = documents.add(1, "lease.pdf", make_pdf("First page", "", "Third page"))
    assert (doc["kind"], doc["pages"], doc["chunks"]) == ("pdf", 3, 2)
    assert documents.passage(1, doc["id"], 1) == {
        "document_id": doc["id"], "chunk_no": 1, "page": 3, "title": "lease.pdf",
        "text": "Third page", "document_key": doc["document_key"]}


def test_a_pdf_is_told_by_its_content_not_its_name(rag_db):
    assert documents.add(1, "notes.txt", make_pdf("Words"))["kind"] == "pdf"


def test_a_scanned_pdf_has_no_text_and_no_chunks(rag_db):
    doc = documents.add(1, "scan.pdf", make_pdf("", ""))
    assert (doc["status"], doc["chunks"]) == ("no_text", 0) and _count("document_chunks") == 0


def test_text_the_database_cannot_hold_is_cleaned(rag_db, monkeypatch):
    monkeypatch.setattr(document_text, "_pdf_pages", lambda data: [(1, [Text("bad \ud800 text\x00 here")])])
    doc = documents.add(1, "a.pdf", b"%PDF-1.7")
    assert documents.passage(1, doc["id"], 0)["text"] == "bad  text here"


def test_every_passage_of_a_markdown_table_keeps_the_column_names(rag_db):
    rows = "".join(f"| Item {i} | {i * 3} | {i % 7} |\n" for i in range(120))
    doc = documents.add(1, "stock.md", f"| Item | Price | Stock |\n|---|---|---|\n{rows}".encode())
    found = [documents.passage(1, doc["id"], n)["text"] for n in range(doc["chunks"])]
    assert len(found) > 1 and all("| Item | Price | Stock |" in text for text in found)


def test_a_table_padded_with_spaces_is_not_too_long(rag_db):
    rows = "".join(f"| {i:<50} | {'ok':<50} | {i * 3:<50} |\n" for i in range(3000))
    data = f"| Item | State | Price |\n|---|---|---|\n{rows}".encode()
    assert len(data) > 300 * 1500  # longer than all passages together may be
    doc = documents.add(1, "stock.md", data)
    assert 0 < doc["chunks"] <= 300


def _dense_table(rows: int) -> str:
    """A table whose names, repeated in each passage, take most of it."""
    names = " | ".join(f"{'long name ' * 12}{i}" for i in range(9))
    return f"| {names} |\n{'|---' * 9}|\n" + f"| {'| '.join(['1234 '] * 9)}|\n" * rows


def test_a_table_too_dense_for_its_names_is_kept_as_plain_text(rag_db, monkeypatch):
    monkeypatch.setenv("DOCUMENT_MAX_CHUNKS", "5")
    text = _dense_table(80)
    plain = split_text(text, 1500, 200)
    assert len(plain) <= 5 < len(passages.split([(0, passages.markdown_blocks(text))]))
    doc = documents.add(1, "dense.md", text.encode())
    assert doc["status"] == "uploaded"
    assert [documents.passage(1, doc["id"], n)["text"] for n in range(doc["chunks"])] == plain


def test_a_table_too_long_even_as_plain_text_is_refused(rag_db, monkeypatch):
    monkeypatch.setenv("DOCUMENT_MAX_CHUNKS", "5")
    with pytest.raises(store.InvalidInput, match="This document is too long."):
        documents.add(1, "dense.md", _dense_table(400).encode())
    assert _count("documents") == 0


@pytest.mark.parametrize("name,title", [
    ("../../etc/passwd.txt", "passwd.txt"), ("C:\\docs\\a.txt", "a.txt"),
    ("a\x00b\n\u202ec.txt", "abc.txt"), ("x" * 300 + ".txt", "x" * 120)])
def test_titles_are_safe(rag_db, name, title):
    assert documents.add(1, name, b"words")["title"] == title


@pytest.mark.parametrize("setting,value,files,message", [
    ("DOCUMENT_MAX_BYTES", "4", [b"hello"], "This file is too large."),
    ("DOCUMENT_MAX_PAGES", "1", [make_pdf("a", "b")], "This PDF has more than 1 pages."),
    ("DOCUMENT_MAX_CHUNKS", "2", [b"word " * 2000], "This document is too long."),
    ("DOCUMENT_MAX_PER_USER", "1", [b"one", b"two"], "You have reached the limit of 1 documents."),
    ("DOCUMENT_MAX_CHUNKS_PER_USER", "1", [b"one", b"two"],
     "Your document storage is full. Delete a document to add another."),
    ("DOCUMENT_MAX_TOTAL_CHUNKS", "1", [b"one", b"two"], "Document storage is full."),
])
def test_each_limit_is_refused_with_its_message(rag_db, monkeypatch, setting, value, files, message):
    monkeypatch.setenv(setting, value)
    for data in files[:-1]:
        documents.add(1, "a.txt", data)
    with pytest.raises(store.InvalidInput) as refused:
        documents.add(1, "a.txt", files[-1])
    assert str(refused.value) == message
    assert documents.list_documents(1)[1] == len(files) - 1


def test_one_full_user_does_not_stop_another(rag_db, monkeypatch):
    monkeypatch.setenv("DOCUMENT_MAX_CHUNKS_PER_USER", "1")
    documents.add(1, "a.txt", b"one")
    assert documents.add(2, "a.txt", b"two")["status"] == "uploaded"


def test_list_is_newest_first_paged_and_searched_by_title(rag_db):
    for name in ("Lease 100%.txt", "Boiler.txt", "lease old.txt"):
        documents.add(1, name, name.encode())
    found, total = documents.list_documents(1, limit=2)
    assert [d["title"] for d in found] == ["lease old.txt", "Boiler.txt"] and total == 3
    assert [d["title"] for d in documents.list_documents(1, limit=2, offset=2)[0]] \
        == ["Lease 100%.txt"]
    assert documents.list_documents(1, "LEASE")[1] == 2
    assert documents.list_documents(1, "%")[1] == 1


def test_rename_and_a_blank_title(rag_db):
    doc = documents.add(1, "a.txt", b"words")
    assert documents.rename(1, doc["id"], "  My  lease ")["title"] == "My lease"
    with pytest.raises(store.InvalidInput):
        documents.rename(1, doc["id"], " \n ")


def test_retry_queues_a_failed_document_again(rag_db):
    doc = documents.add(1, "a.txt", b"words")
    store.write(lambda c: c.execute("UPDATE documents SET status = 'failed'"))
    store.write(lambda c: c.execute("UPDATE document_chunks SET attempts = 5, next_attempt = 99"))
    assert documents.retry(1, doc["id"])["status"] == "uploaded"
    row = store.read(lambda c: c.execute("SELECT * FROM document_chunks").fetchone())
    assert (row["attempts"], row["next_attempt"]) == (0, 0)


def test_the_database_opens_twice(rag_db):
    documents.add(1, "a.txt", b"words")
    store.init_db()
    assert documents.list_documents(1)[1] == 1


def test_over_grpc(run_rag):
    async def scenario(stub, meta):
        token_only = meta(1)[:1]
        assert await code_of(stub.ListDocuments(
            rag_pb2.ListDocumentsRequest(), metadata=token_only)) == grpc.StatusCode.UNAUTHENTICATED
        doc = await stub.AddDocument(rag_pb2.AddDocumentRequest(
            filename="a.txt", data=b"hello"), metadata=meta(1))
        assert (doc.title, doc.status, doc.chunks, doc.size_bytes) == ("a.txt", "uploaded", 1, 5)
        ref = rag_pb2.DocumentRef(document_id=doc.id)
        passage = await stub.GetDocumentPassage(rag_pb2.GetDocumentPassageRequest(
            document_id=doc.id, chunk_no=0), metadata=meta(1))
        assert passage.text == "hello"
        renamed = await stub.RenameDocument(rag_pb2.RenameDocumentRequest(
            document_id=doc.id, title="b"), metadata=meta(1))
        assert renamed.title == "b"
        assert (await stub.RetryDocument(ref, metadata=meta(1))).id == doc.id
        assert await code_of(stub.DeleteDocument(ref, metadata=meta(2))) \
            == grpc.StatusCode.NOT_FOUND
        with pytest.raises(grpc.aio.AioRpcError) as refused:
            await stub.AddDocument(rag_pb2.AddDocumentRequest(
                filename="a.png", data=b"\x89PNG"), metadata=meta(1))
        assert refused.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert refused.value.details() == "Only PDF, text and Markdown files are allowed."
        await stub.DeleteDocument(ref, metadata=meta(1))
        listed = await stub.ListDocuments(rag_pb2.ListDocumentsRequest(), metadata=meta(1))
        assert (list(listed.documents), listed.total) == ([], 0)
    run_rag(scenario)
