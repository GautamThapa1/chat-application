"""The LLM library's port to uploaded documents (ports.DocumentsPort): the RAG
service, called synchronously from worker threads as the turn's user. A call for
any other user is refused before anything is sent."""

from __future__ import annotations

import grpc

from backend.generated import rag_pb2
from backend.llm import ports
from backend.orchestrator.grpc_session import internal_metadata

TIMEOUT_SECONDS = 30  # a search embeds the question first
CHECK_TIMEOUT_SECONDS = 2  # asked on every turn
_LISTED = 100  # more than a user may hold


def _passage(p) -> dict:
    return {"document_id": p.document_id, "chunk_no": p.chunk_no, "page": p.page,
            "title": p.title, "text": p.text}


class RagClient:
    def __init__(self, stub) -> None:
        self._stub = stub

    def _call(self, method: str, request, user_id: int, timeout: float = TIMEOUT_SECONDS):
        from backend.orchestrator.llm_ports import current_identity

        who = current_identity()
        if who is None or who.user_id != int(user_id):
            raise PermissionError("A documents call named another user.")
        try:
            return getattr(self._stub, method)(
                request, metadata=internal_metadata(who.user_id, who.timezone), timeout=timeout)
        except grpc.RpcError as exc:
            if exc.code() in (grpc.StatusCode.INVALID_ARGUMENT, grpc.StatusCode.NOT_FOUND):
                raise ports.InvalidInput(exc.details()) from None
            raise ports.DocumentsUnavailable from None

    def search_documents(self, user_id: int, query: str, document_id: int = 0,
                         limit: int = 6) -> dict:
        found = self._call("SearchDocuments", rag_pb2.SearchDocumentsRequest(
            query=query, document_id=document_id, limit=limit), user_id)
        return {"passages": [_passage(p) for p in found.passages], "pending": found.pending}

    def read_document(self, user_id: int, document_id: int, from_chunk: int = 0,
                      max_chars: int = 12000) -> dict:
        read = self._call("ReadDocument", rag_pb2.ReadDocumentRequest(
            document_id=document_id, from_chunk=from_chunk, max_chars=max_chars), user_id)
        return {"title": read.title, "pages": read.pages, "total_chunks": read.total_chunks,
                "passages": [_passage(p) for p in read.passages]}

    def list_documents(self, user_id: int) -> list[dict]:
        found = self._call("ListDocuments", rag_pb2.ListDocumentsRequest(limit=_LISTED), user_id)
        return [{"document_id": d.id, "title": d.title, "pages": d.pages, "status": d.status,
                 **({"unread_picture_pages": d.picture_pages} if d.picture_pages else {})}
                for d in found.documents]

    def document_titles(self, user_id: int) -> list[str]:
        return list(self._call("HasDocuments", rag_pb2.HasDocumentsRequest(), user_id,
                               CHECK_TIMEOUT_SECONDS).titles)
