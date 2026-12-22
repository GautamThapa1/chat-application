"""The kept PDFs: a second database that search and answers never need."""

import logging

import grpc
import pytest

from backend.generated import rag_pb2
from backend.rag import documents, files
from tests.rag.conftest import code_of
from tests.rag.pdfs import make_pdf


async def add(stub, meta, data, name="lease.pdf", user=1):
    return await stub.AddDocument(rag_pb2.AddDocumentRequest(filename=name, data=data),
                                  metadata=meta(user))


async def read(stub, meta, doc, user=1):
    return await stub.GetDocumentFile(rag_pb2.DocumentRef(document_id=doc.id), metadata=meta(user))


async def listed(stub, meta, user=1):
    return list((await stub.ListDocuments(rag_pb2.ListDocumentsRequest(),
                                          metadata=meta(user))).documents)


def test_a_pdf_comes_back_byte_for_byte_and_only_to_its_owner(run_rag):
    async def scenario(stub, meta):
        data = make_pdf("Rent is due on the first.")
        doc = await add(stub, meta, data)
        assert doc.has_file and (await listed(stub, meta))[0].has_file
        found = await read(stub, meta, doc)
        assert (found.data, found.title) == (data, "lease.pdf")
        passage = await stub.GetDocumentPassage(rag_pb2.GetDocumentPassageRequest(
            document_id=doc.id, chunk_no=0), metadata=meta(1))
        assert passage.has_file
        assert await code_of(read(stub, meta, doc, user=2)) == grpc.StatusCode.NOT_FOUND
    run_rag(scenario)


def test_a_text_file_is_not_kept(run_rag):
    async def scenario(stub, meta):
        doc = await add(stub, meta, b"Some words.", "a.txt")
        assert not doc.has_file
        with pytest.raises(grpc.aio.AioRpcError, match="This document's file was not kept."):
            await read(stub, meta, doc)
    run_rag(scenario)


@pytest.mark.parametrize("setting", ["DOCUMENT_FILES_USER_BYTES", "DOCUMENT_FILES_TOTAL_BYTES"])
def test_without_room_the_document_is_added_without_its_file(run_rag, monkeypatch, setting):
    async def scenario(stub, meta):
        first, second = make_pdf("One."), make_pdf("Two.")
        monkeypatch.setenv(setting, str(len(first) + 10))
        assert (await add(stub, meta, first)).has_file
        doc = await add(stub, meta, second)
        assert (doc.has_file, doc.status, doc.chunks) == (False, "uploaded", 1)
    run_rag(scenario)


def test_the_user_limit_counts_only_that_user(run_rag, monkeypatch):
    async def scenario(stub, meta):
        data = make_pdf("One.")
        monkeypatch.setenv("DOCUMENT_FILES_USER_BYTES", str(len(data)))
        assert (await add(stub, meta, data)).has_file
        assert (await add(stub, meta, data, user=2)).has_file
    run_rag(scenario)


def test_uploading_the_same_pdf_again_adds_its_missing_file(run_rag):
    async def scenario(stub, meta):
        data = make_pdf("One.")
        old = documents.add(1, "lease.pdf", data)  # as before files were kept
        assert not (await listed(stub, meta))[0].has_file
        again = await add(stub, meta, data)
        assert (again.id, again.has_file, len(await listed(stub, meta))) == (old["id"], True, 1)
    run_rag(scenario)


def test_deleting_a_document_deletes_its_file(run_rag):
    async def scenario(stub, meta):
        doc = await add(stub, meta, make_pdf("One."))
        key = documents.document_key(1, doc.id)
        await stub.DeleteDocument(rag_pb2.DocumentRef(document_id=doc.id), metadata=meta(1))
        assert files.kept([key]) == set()
    run_rag(scenario)


def test_purge_removes_only_files_with_no_document(rag_db):
    files.keep(1, "known", b"a")
    files.keep(1, "gone", b"b")
    assert files.purge({"known"}) == 1
    assert files.kept(["known", "gone"]) == {"known"}
    assert files.purge({"known"}) == 0


def test_a_broken_file_store_only_removes_view(run_rag, monkeypatch, caplog):
    async def scenario(stub, meta):
        doc = await add(stub, meta, make_pdf("Rent is due."), "secret-title.pdf")

        def broken():
            raise OSError("secret-title")
        monkeypatch.setattr(files, "get_connection", broken)
        assert not (await listed(stub, meta))[0].has_file
        assert await code_of(read(stub, meta, doc)) == grpc.StatusCode.NOT_FOUND
        assert (await add(stub, meta, make_pdf("Other."), "b.pdf")).chunks == 1
        await stub.SearchDocuments(rag_pb2.SearchDocumentsRequest(query="rent"), metadata=meta(1))
        await stub.DeleteDocument(rag_pb2.DocumentRef(document_id=doc.id), metadata=meta(1))
        assert len(await listed(stub, meta)) == 1
    with caplog.at_level(logging.DEBUG):
        run_rag(scenario)
    assert "OSError" in caplog.text and "secret-title" not in caplog.text
