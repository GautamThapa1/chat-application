"""HTTP API for the Documents screen (behind DOCUMENTS_ENABLED). The RAG service
holds the documents; while it is down only these routes answer 503."""

import os
from contextlib import asynccontextmanager

import grpc
from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from pydantic import BaseModel, Field

from backend.generated import rag_pb2
from backend.orchestrator import records
from backend.orchestrator.attachments import (
    MULTIPART_OVERHEAD, _bounded_form, _read_limited, upload_turn,
)
from backend.orchestrator.grpc_session import Identity, internal_metadata
from backend.orchestrator.rate_limit import limiter

router = APIRouter(prefix="/api/documents", tags=["documents"])

DEFAULT_RAG_TARGET = "127.0.0.1:50054"
DEFAULT_MAX_BYTES = 4_000_000  # as in the RAG service, which checks it again
MAX_FILENAME_CHARS = 255
TIMEOUT_SECONDS = 10
FILE_TIMEOUT_SECONDS = 30
UPLOAD_TIMEOUT_SECONDS = 120  # reading a long PDF on a small host


class DocumentTitle(BaseModel):
    title: str = Field(min_length=1, max_length=200)


def enabled() -> bool:
    return os.getenv("DOCUMENTS_ENABLED", "0").strip().lower() in {"1", "true", "yes"}


def _max_bytes() -> int:
    return int(os.getenv("DOCUMENT_MAX_BYTES") or DEFAULT_MAX_BYTES)


async def _identity(request: Request) -> Identity:
    """The signed-in user, while documents are on."""
    who = await records.identity(request)
    if not enabled():
        raise HTTPException(status_code=404, detail="Documents are turned off.")
    return who


async def _call(request: Request, method: str, message, who: Identity,
                timeout: float = TIMEOUT_SECONDS):
    try:
        return await getattr(request.app.state.rag_stub, method)(
            message, metadata=internal_metadata(who.user_id, who.timezone), timeout=timeout)
    except grpc.aio.AioRpcError as exc:
        raise records.http_error(method, exc) from exc


def _document(doc) -> dict:
    return {"id": doc.id, "title": doc.title, "kind": doc.kind, "pages": doc.pages,
            "size_bytes": doc.size_bytes, "status": doc.status, "chunks": doc.chunks,
            "chunks_done": doc.chunks_done, "created_at": doc.created_at,
            "embed_calls": doc.embed_calls, "picture_pages": doc.picture_pages, "has_file": doc.has_file,
            "replacement": {"id": doc.replacement.id, "status": doc.replacement.status,
                            "chunks": doc.replacement.chunks,
                            "chunks_done": doc.replacement.chunks_done}
            if doc.HasField("replacement") else None}


@router.get("")
async def list_documents(request: Request, query: str = Query("", max_length=200),
                         limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    """{"enabled": false} while documents are off, so the browser hides them."""
    who = await records.identity(request)
    if not enabled():
        return {"enabled": False, "documents": [], "total": 0}
    found = await _call(request, "ListDocuments", rag_pb2.ListDocumentsRequest(
        query=query, limit=limit, offset=offset), who)
    return {"enabled": True, "documents": [_document(d) for d in found.documents],
            "total": found.total}


_upload_limit = limiter.shared_limit("20 per 15 minutes", scope="document-uploads")


@asynccontextmanager
async def _uploaded_file(request: Request):
    """(name, bytes) of the one file in the request's bounded body, and the turn
    to handle it (one upload at a time)."""
    limit = _max_bytes()
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit + MULTIPART_OVERHEAD:
        raise HTTPException(status_code=413, detail="File is too large.")
    form = await _bounded_form(request, limit + MULTIPART_OVERHEAD)
    try:
        async with upload_turn(request.app.state):
            yield await _named_file(form, limit)
    finally:
        await form.close()


async def _named_file(form, limit: int) -> tuple[str, bytes]:
    upload = form.get("file")
    if not hasattr(upload, "read"):
        raise HTTPException(status_code=400, detail="A file is required.")
    data = await _read_limited(upload, limit)
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty.")
    # The end of a long name keeps its extension; the service cleans the rest.
    name = (upload.filename or "").encode("utf-8", "ignore").decode()
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    if len(name) > MAX_FILENAME_CHARS:
        name = name[:MAX_FILENAME_CHARS - 10] + name[-10:]
    return name, data


@router.post("", status_code=201)
@_upload_limit
async def upload_document(request: Request):
    who = await _identity(request)
    async with _uploaded_file(request) as (name, data):
        return _document(await _call(request, "AddDocument", rag_pb2.AddDocumentRequest(
            filename=name, data=data), who, UPLOAD_TIMEOUT_SECONDS))


@router.put("/{document_id}/file")
@_upload_limit
async def replace_document(request: Request, document_id: int = Path(gt=0)):
    who = await _identity(request)
    async with _uploaded_file(request) as (name, data):
        shown = _document(await _call(request, "ReplaceDocument", rag_pb2.ReplaceDocumentRequest(
            document_id=document_id, filename=name, data=data), who, UPLOAD_TIMEOUT_SECONDS))
    await records.forget_unparked(request, who)  # saved graph states may quote the old one
    return shown


@router.patch("/{document_id}")
async def rename_document(body: DocumentTitle, request: Request, document_id: int = Path(gt=0)):
    who = await _identity(request)
    return _document(await _call(request, "RenameDocument", rag_pb2.RenameDocumentRequest(
        document_id=document_id, title=body.title), who))


@router.delete("/{document_id}")
async def delete_document(request: Request, document_id: int = Path(gt=0)):
    who = await _identity(request)
    await _call(request, "DeleteDocument", rag_pb2.DocumentRef(document_id=document_id), who)
    await records.forget_unparked(request, who)  # saved graph states may quote it
    return {"deleted": document_id}


@router.post("/{document_id}/retry")
async def retry_document(request: Request, document_id: int = Path(gt=0)):
    who = await _identity(request)
    return _document(await _call(
        request, "RetryDocument", rag_pb2.DocumentRef(document_id=document_id), who))


@router.get("/{document_id}/file")
async def get_file(request: Request, document_id: int = Path(gt=0)):
    """The PDF, for the browser's own viewer to draw. Never inline: opened
    directly it downloads, under a name we make."""
    who = await _identity(request)
    found = await _call(request, "GetDocumentFile", rag_pb2.DocumentRef(document_id=document_id),
                        who, FILE_TIMEOUT_SECONDS)
    return Response(content=found.data, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="document-{document_id}.pdf"',
        "Content-Security-Policy": "sandbox",
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, no-store"})


@router.get("/{document_id}/passages/{chunk_no}")
async def get_passage(request: Request, document_id: int = Path(gt=0),
                      chunk_no: int = Path(ge=0, le=1_000_000)):
    """One passage, as plain text (a source in a reply opens it)."""
    who = await _identity(request)
    found = await _call(request, "GetDocumentPassage", rag_pb2.GetDocumentPassageRequest(
        document_id=document_id, chunk_no=chunk_no), who)
    return {"title": found.title, "page": found.page, "text": found.text,
            "has_file": found.has_file}
