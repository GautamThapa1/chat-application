"""RagService over gRPC."""

from __future__ import annotations

import asyncio
import logging

import grpc

from backend.generated import rag_pb2, rag_pb2_grpc
from backend.internal_auth import InternalInterceptor, current_user_id
from backend.rag import documents, store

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


class RagServicer(rag_pb2_grpc.RagServiceServicer):
    def __init__(self, index=None, worker=None):
        self._index, self._worker = index, worker

    def _forget_points(self, document_key: str) -> None:
        """The document is gone from rag.db already, so a failure here only
        leaves points that no search uses, until the next reconcile."""
        if self._index is None:
            return
        try:
            self._index.delete_document(document_key)
        except Exception as exc:
            logger.warning("Could not delete points from Qdrant (%s).", type(exc).__name__)
            if self._worker is not None:
                self._worker.request_reconcile()

    async def AddDocument(self, request, context):
        return rag_pb2.Document(**await _call(
            context, documents.add, current_user_id(), request.filename, request.data))

    async def ListDocuments(self, request, context):
        found, total = await _call(
            context, documents.list_documents, current_user_id(), request.query,
            request.limit or documents.PAGE, request.offset)
        return rag_pb2.Documents(documents=[rag_pb2.Document(**d) for d in found], total=total)

    async def RenameDocument(self, request, context):
        return rag_pb2.Document(**await _call(
            context, documents.rename, current_user_id(), request.document_id, request.title))

    async def DeleteDocument(self, request, context):
        key = await _call(context, documents.delete, current_user_id(), request.document_id)
        await asyncio.to_thread(self._forget_points, key)
        return rag_pb2.Deleted()

    async def RetryDocument(self, request, context):
        return rag_pb2.Document(**await _call(
            context, documents.retry, current_user_id(), request.document_id))

    async def GetDocumentPassage(self, request, context):
        return rag_pb2.Passage(**await _call(
            context, documents.passage, current_user_id(), request.document_id,
            request.chunk_no))

    async def DocumentUsage(self, request, context):
        return rag_pb2.DocumentUsageResponse()


def create_server(port: int = 50054, host: str = "127.0.0.1", *,
                  index=None, worker=None) -> grpc.aio.Server:
    server = grpc.aio.server(
        interceptors=[InternalInterceptor(token_only_methods=TOKEN_ONLY_METHODS)],
        options=[("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
                 ("grpc.max_send_message_length", MAX_MESSAGE_BYTES)],
    )
    rag_pb2_grpc.add_RagServiceServicer_to_server(RagServicer(index, worker), server)
    server.add_insecure_port(f"{host}:{port}")
    return server
