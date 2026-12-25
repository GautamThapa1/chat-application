"""RagService over gRPC."""

from __future__ import annotations

import asyncio
import logging
import time

import grpc

from backend.generated import rag_pb2, rag_pb2_grpc
from backend.internal_auth import InternalInterceptor, current_user_id
from backend.rag import documents, files, limits, search, store

logger = logging.getLogger(__name__)

MAX_MESSAGE_BYTES = 8 * 1024 * 1024
TOKEN_ONLY_METHODS = frozenset({"/rag.RagService/DocumentUsage"})


async def _call(context, work, *args):
    """Run a store function in a thread; map its errors to gRPC codes."""
    try:
        return await asyncio.to_thread(work, *args)
    except store.InvalidInput as exc:
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
    except store.NotFound as exc:
        await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))


def _passage(row: dict) -> rag_pb2.Passage:
    return rag_pb2.Passage(**{name: row[name] for name in
                              ("document_id", "chunk_no", "page", "title", "text")})


def _documents(found: list[dict]) -> list[rag_pb2.Document]:
    """As sent: whether each has a file, not the key it is kept under."""
    kept = files.kept([doc["document_key"] for doc in found])
    return [rag_pb2.Document(has_file=doc["document_key"] in kept, **{
        name: value for name, value in doc.items() if name != "document_key"}) for doc in found]


def _add(user_id: int, filename: str, data: bytes) -> rag_pb2.Document:
    doc = documents.add(user_id, filename, data)
    if doc["kind"] == "pdf":  # also one added before files were kept
        files.keep(user_id, doc["document_key"], data)
    return _documents([doc])[0]


def _file(user_id: int, document_id: int) -> rag_pb2.DocumentFile:
    key, title = documents.file_ref(user_id, document_id)
    data = files.read(user_id, key)
    if data is None:
        raise store.NotFound("This document's file was not kept.")
    return rag_pb2.DocumentFile(data=data, title=title)


def _one(work):
    """`work` answers one document: the same, ready to send."""
    return lambda *args: _documents([work(*args)])[0]


class RagServicer(rag_pb2_grpc.RagServiceServicer):
    def __init__(self, index=None, worker=None, embed_query=None):
        self._index, self._worker, self._embed_query = index, worker, embed_query

    def _forget_points(self, document_key: str) -> None:
        """The document is gone from rag.db already, so a failure here only
        leaves points that no search uses, until the next reconcile, and a file
        nobody can ask for, until the next start."""
        files.forget(document_key)
        if self._index is None:
            return
        try:
            self._index.delete_document(document_key)
        except Exception as exc:
            logger.warning("Could not delete points from Qdrant (%s).", type(exc).__name__)
            if self._worker is not None:
                self._worker.request_reconcile()

    async def AddDocument(self, request, context):
        return await _call(context, _add, current_user_id(), request.filename, request.data)

    async def ListDocuments(self, request, context):
        def page(*args):
            found, total = documents.list_documents(*args)
            return rag_pb2.Documents(documents=_documents(found), total=total)

        return await _call(context, page, current_user_id(), request.query,
                           request.limit or documents.PAGE, request.offset)

    async def RenameDocument(self, request, context):
        return await _call(context, _one(documents.rename), current_user_id(),
                           request.document_id, request.title)

    async def DeleteDocument(self, request, context):
        for key in await _call(context, documents.delete, current_user_id(), request.document_id):
            await asyncio.to_thread(self._forget_points, key)
        return rag_pb2.Deleted()

    async def ReplaceDocument(self, request, context):
        def work(user_id):
            shown, new_key, removed = documents.replace(
                user_id, request.document_id, request.filename, request.data)
            for key in removed:
                self._forget_points(key)
            if request.data.startswith(b"%PDF-"):
                files.keep(user_id, new_key, request.data, instead_of=shown["document_key"])
            return _documents([shown])[0]

        return await _call(context, work, current_user_id())

    async def RetryDocument(self, request, context):
        return await _call(context, _one(documents.retry), current_user_id(),
                           request.document_id)

    async def GetDocumentFile(self, request, context):
        return await _call(context, _file, current_user_id(), request.document_id)

    async def GetDocumentPassage(self, request, context):
        def find(*args):
            row = documents.passage(*args)
            key = row.pop("document_key")
            return rag_pb2.Passage(has_file=key in files.kept([key]), **row)

        return await _call(context, find, current_user_id(), request.document_id,
                           request.chunk_no)

    async def SearchDocuments(self, request, context):
        def find(user_id):
            return (search.search(user_id, request.query, request.document_id,
                                  min(request.limit or 6, 20), self._index, self._embed_query,
                                  self._worker and self._worker.request_reconcile),
                    documents.pending(user_id, request.document_id))

        found, pending = await _call(context, find, current_user_id())
        return rag_pb2.SearchDocumentsResponse(passages=map(_passage, found), pending=pending)

    async def ReadDocument(self, request, context):
        read = await _call(context, documents.read_in_order, current_user_id(),
                           request.document_id, max(request.from_chunk, 0),
                           min(request.max_chars or 12_000, 50_000))
        return rag_pb2.ReadDocumentResponse(
            title=read["title"], pages=read["pages"], total_chunks=read["total_chunks"],
            passages=map(_passage, read["passages"]))

    async def HasDocuments(self, request, context):
        titles = await _call(context, documents.titles, current_user_id())
        return rag_pb2.HasDocumentsResponse(any=bool(titles), titles=titles)

    async def DocumentUsage(self, request, context):
        found = await _call(context, documents.usage, documents.quota_day(time.time()),
                            min(max(request.days, 1), 31))
        return rag_pb2.DocumentUsageResponse(
            users=[rag_pb2.UserDocuments(**user) for user in found["users"]],
            embeds_today=found["embeds_today"], questions_today=found["questions_today"],
            embeds_limit=limits.embeds_per_day(), waiting_chunks=found["waiting"],
            last_success=self._worker.last_success if self._worker else 0)


def create_server(port: int = 50054, host: str = "127.0.0.1", *,
                  index=None, worker=None, embed_query=None) -> grpc.aio.Server:
    server = grpc.aio.server(
        interceptors=[InternalInterceptor(token_only_methods=TOKEN_ONLY_METHODS)],
        options=[("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
                 ("grpc.max_send_message_length", MAX_MESSAGE_BYTES)],
    )
    rag_pb2_grpc.add_RagServiceServicer_to_server(RagServicer(index, worker, embed_query), server)
    server.add_insecure_port(f"{host}:{port}")
    return server
