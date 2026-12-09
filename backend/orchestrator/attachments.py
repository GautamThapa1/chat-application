"""HTTP endpoints for image attachments (upload, download, delete)."""

import os
import re

import grpc
from fastapi import APIRouter, HTTPException, Path, Request, Response

from backend.generated import chat_pb2
from backend.orchestrator.auth import SESSION_COOKIE
from backend.orchestrator.grpc_session import SessionStub
from backend.orchestrator.rate_limit import limiter
from backend.orchestrator.rpc_log import log_rpc_failure

router = APIRouter(prefix="/api", tags=["attachments"])

# Same name and default as the service; read per request so tests can change it.
DEFAULT_MAX_IMAGE_BYTES = 4_000_000
MULTIPART_OVERHEAD = 64 * 1024
CHUNK_SIZE = 64 * 1024
MAX_FILENAME_CHARS = 120
MAX_UPLOAD_ID_CHARS = 64
FILE_SIGNATURES = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"%PDF-")
_UNSAFE_FILENAME = re.compile(r"[/\\\x00-\x1f\x7f]")


def _max_image_bytes() -> int:
    try:
        return int(os.getenv("MAX_IMAGE_BYTES", DEFAULT_MAX_IMAGE_BYTES))
    except ValueError:
        return DEFAULT_MAX_IMAGE_BYTES


def _session_token(request: Request) -> str:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Not logged in.")
    return token


def _http_error(exc: grpc.aio.AioRpcError, method: str) -> HTTPException:
    log_rpc_failure(method, exc)
    status = {
        grpc.StatusCode.INVALID_ARGUMENT: 400,
        grpc.StatusCode.UNAUTHENTICATED: 401,
        grpc.StatusCode.NOT_FOUND: 404,
        grpc.StatusCode.ALREADY_EXISTS: 409,
    }.get(exc.code(), 503)
    detail = exc.details() if status != 503 else "Service temporarily unavailable."
    return HTTPException(status_code=status, detail=detail)


def _clean_filename(name: str | None) -> str:
    return _UNSAFE_FILENAME.sub("", name or "")[:MAX_FILENAME_CHARS]


async def _bounded_form(request: Request, max_body: int):
    """Read the body while counting it, then parse the bounded bytes."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > max_body:
            raise HTTPException(status_code=413, detail="File is too large.")
    replayed = False

    async def receive():
        nonlocal replayed
        if replayed:
            return {"type": "http.disconnect"}
        replayed = True
        return {"type": "http.request", "body": bytes(body), "more_body": False}

    return await Request(request.scope, receive).form()


async def _read_limited(upload, limit: int) -> bytes:
    """Read the file in chunks and give up as soon as it passes the limit."""
    data = bytearray()
    while chunk := await upload.read(CHUNK_SIZE):
        data += chunk
        if len(data) > limit:
            raise HTTPException(status_code=413, detail="File is too large.")
    return bytes(data)


@router.post("/conversations/{conversation_id}/attachments", status_code=201)
@limiter.limit("20 per 15 minutes")
async def upload_attachment(
    request: Request, conversation_id: int = Path(gt=0)
):
    token = _session_token(request)
    limit = _max_image_bytes()
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit + MULTIPART_OVERHEAD:
        raise HTTPException(status_code=413, detail="File is too large.")

    form = await _bounded_form(request, limit + MULTIPART_OVERHEAD)
    upload = form.get("file")
    upload_id = form.get("upload_id")
    if not hasattr(upload, "read") or not isinstance(upload_id, str):
        raise HTTPException(status_code=400, detail="A file and upload_id are required.")
    if not 1 <= len(upload_id) <= MAX_UPLOAD_ID_CHARS:
        raise HTTPException(status_code=400, detail="Invalid upload_id.")

    data = await _read_limited(upload, limit)
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty.")
    if not data.startswith(FILE_SIGNATURES):
        raise HTTPException(status_code=400, detail="Only PNG, JPEG and PDF files are allowed.")

    stub = SessionStub(request.app.state.grpc_stub, token)
    try:
        info = await stub.SaveAttachment(
            chat_pb2.SaveAttachmentRequest(
                conversation_id=conversation_id,
                upload_id=upload_id,
                filename=_clean_filename(upload.filename),
                data=data,
            )
        )
    except grpc.aio.AioRpcError as exc:
        raise _http_error(exc, "SaveAttachment") from exc
    return {
        "id": info.id,
        "mime": info.mime,
        "filename": info.filename,
        "size_bytes": info.size_bytes,
        "pages": info.pages,
    }


@router.get("/attachments/{attachment_id}")
async def download_attachment(request: Request, attachment_id: int = Path(gt=0)):
    stub = SessionStub(request.app.state.grpc_stub, _session_token(request))
    try:
        result = await stub.GetAttachment(
            chat_pb2.GetAttachmentRequest(attachment_id=attachment_id)
        )
    except grpc.aio.AioRpcError as exc:
        raise _http_error(exc, "GetAttachment") from exc
    # A PDF is never shown inline from our origin: it downloads under a name
    # we generate (never the uploaded filename). Everything is sandboxed.
    if result.mime == "application/pdf":
        disposition = f'attachment; filename="attachment-{attachment_id}.pdf"'
    else:
        disposition = "inline"
    return Response(
        content=result.data,
        media_type=result.mime,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox",
            "Content-Disposition": disposition,
            "Cache-Control": "private, max-age=3600",
        },
    )


@router.delete("/attachments/{attachment_id}")
async def delete_attachment(request: Request, attachment_id: int = Path(gt=0)):
    stub = SessionStub(request.app.state.grpc_stub, _session_token(request))
    try:
        result = await stub.DeleteAttachment(
            chat_pb2.DeleteAttachmentRequest(attachment_id=attachment_id)
        )
    except grpc.aio.AioRpcError as exc:
        raise _http_error(exc, "DeleteAttachment") from exc
    if not result.success:
        raise HTTPException(status_code=404, detail="Attachment not found.")
    return {"ok": True}
