"""Calls to the records service (journal entries and tracker records) as
the signed-in user: the session is checked with auth, then records gets the
internal token and the user's id and timezone (grpc_session)."""

import uuid

import grpc
from fastapi import HTTPException, Request

from backend.orchestrator.auth import SESSION_COOKIE
from backend.orchestrator.grpc_session import Identity, authenticate, internal_metadata
from backend.orchestrator.rpc_log import log_rpc_failure

DEFAULT_RECORDS_TARGET = "127.0.0.1:50052"


def write_key() -> str:
    """A fresh idempotency key for one sidebar write."""
    return f"sidebar:{uuid.uuid4().hex}"


async def identity(request: Request) -> Identity:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Not logged in.")
    try:
        return await authenticate(request.app.state.auth_stub, token)
    except grpc.aio.AioRpcError as exc:
        raise _http_error("AuthenticateSession", exc) from exc


def _http_error(method: str, exc: grpc.aio.AioRpcError) -> HTTPException:
    log_rpc_failure(method, exc)
    status = {
        grpc.StatusCode.INVALID_ARGUMENT: 400,
        grpc.StatusCode.UNAUTHENTICATED: 401,
        grpc.StatusCode.NOT_FOUND: 404,
        grpc.StatusCode.FAILED_PRECONDITION: 409,  # changed since it was read
    }.get(exc.code(), 503)
    detail = exc.details() if status != 503 else "Service temporarily unavailable."
    return HTTPException(status_code=status, detail=detail)


async def call(request: Request, method: str, message, who: Identity | None = None):
    """One records RPC as the session's user (`who` if already known)."""
    who = who or await identity(request)
    try:
        return await getattr(request.app.state.records_stub, method)(
            message, metadata=internal_metadata(who.user_id, who.timezone))
    except grpc.aio.AioRpcError as exc:
        raise _http_error(method, exc) from exc
