"""The admin page: who the users are, how much of the AI they used, and blocking.

Only the accounts in ADMIN_USER_IDS may read it; to anyone else the route does
not exist. Names and numbers only, never anything a user wrote."""

from __future__ import annotations

import logging
import os

import grpc
from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel

from backend.generated import auth_pb2, chat_pb2, rag_pb2
from backend.orchestrator import documents, prices, records
from backend.orchestrator.grpc_session import internal_metadata
from backend.orchestrator.rpc_log import log_rpc_failure

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/admin", tags=["admin"])

_COUNTS = ("messages", "model_calls", "tokens_in", "tokens_out", "tokens_cached", "web_searches")


def is_admin(user_id: int) -> bool:
    return str(user_id) in os.getenv("ADMIN_USER_IDS", "").replace(",", " ").split()


DEFAULT_DAILY_LIMIT = 30


def daily_limit(user_id: int) -> int:
    """Messages `user_id` may send a day; 0 means no limit (always, for an admin)."""
    if is_admin(user_id):
        return 0
    try:
        return max(int(os.getenv("DAILY_MESSAGE_LIMIT") or DEFAULT_DAILY_LIMIT), 0)
    except ValueError:
        return DEFAULT_DAILY_LIMIT


async def _admin(request: Request) -> None:
    who = await records.identity(request)
    if not is_admin(who.user_id):
        raise HTTPException(status_code=404, detail="Not Found")


def _unavailable(exc: grpc.aio.AioRpcError) -> HTTPException:
    log_rpc_failure("Admin", exc)
    return HTTPException(status_code=503, detail="Service temporarily unavailable.")


class BlockBody(BaseModel):
    blocked: bool


@router.post("/users/{user_id}/block")
async def block(user_id: int, body: BlockBody, request: Request):
    await _admin(request)
    if user_id < 1 or is_admin(user_id):
        raise HTTPException(status_code=400, detail="That account cannot be blocked.")
    try:
        await request.app.state.grpc_stub.SetUserBlocked(
            chat_pb2.SetUserBlockedRequest(user_id=user_id, blocked=body.blocked),
            metadata=internal_metadata())
    except grpc.aio.AioRpcError as exc:
        raise _unavailable(exc) from exc
    logger.info("Admin set blocked=%s for user_id=%d", body.blocked, user_id)
    return {"ok": True}


@router.post("/users/{user_id}/password")
async def reset_password(user_id: int, request: Request, response: Response):
    await _admin(request)
    if user_id < 1 or is_admin(user_id):
        raise HTTPException(status_code=400, detail="That account cannot be reset.")
    try:
        result = await request.app.state.auth_stub.ResetPassword(
            auth_pb2.ResetPasswordRequest(user_id=user_id), metadata=internal_metadata())
    except grpc.aio.AioRpcError as exc:
        if exc.code() == grpc.StatusCode.NOT_FOUND:
            raise HTTPException(status_code=404, detail="Not Found") from exc
        raise _unavailable(exc) from exc
    logger.info("Admin reset password for user_id=%d", user_id)  # never the password
    response.headers["Cache-Control"] = "no-store"
    return {"temporary_password": result.temporary_password}


async def _document_usage(request: Request, days: int):
    """The RAG service's counts, or None: the page works without that service."""
    try:
        return await request.app.state.rag_stub.DocumentUsage(
            rag_pb2.DocumentUsageRequest(days=days), metadata=internal_metadata(), timeout=5)
    except grpc.aio.AioRpcError as exc:
        log_rpc_failure("Admin documents", exc)
        return None


def _workers(request: Request) -> list[dict]:
    """When each background worker last finished a pass: 0 not yet, None off."""
    running = getattr(request.app.state, "workers", {})
    return [{"name": name, "last_success": worker.last_success if worker else None}
            for name, worker in running.items()]


@router.get("/usage")
async def usage(request: Request, days: int = Query(7, ge=1, le=31)):
    await _admin(request)
    try:
        listed = await request.app.state.auth_stub.ListUsers(
            auth_pb2.ListUsersRequest(), metadata=internal_metadata())
        report = await request.app.state.grpc_stub.GetUsageReport(
            chat_pb2.UsageReportRequest(days=days), metadata=internal_metadata())
    except grpc.aio.AioRpcError as exc:
        raise _unavailable(exc) from exc
    used = {u.user_id: u for u in report.users}
    users = [{"user_id": u.user_id, "username": u.username, "created_at": u.created_at,
              "last_seen": u.last_seen,
              **{key: getattr(used.get(u.user_id), key, 0) for key in _COUNTS},
              "blocked": getattr(used.get(u.user_id), "blocked", False),
              "admin": is_admin(u.user_id)}
             for u in listed.users]
    users.sort(key=lambda u: (-u["model_calls"], u["username"].lower()))
    # An estimate at today's model and price, whichever model answered that day.
    model = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
    for user in users:
        user["cost_usd"] = prices.cost_usd(
            model, user["tokens_in"], user["tokens_cached"], user["tokens_out"])
    total = None if any(u["cost_usd"] is None for u in users) else sum(u["cost_usd"] for u in users)
    body = {"days": days, "model": model, "cost_usd": total, "calls_today": report.calls_today, "users": users,
            "daily_limit": daily_limit(0), "workers": _workers(request)}
    if documents.enabled():
        stored = await _document_usage(request, days)
        counts = {u.user_id: u for u in stored.users} if stored else {}
        for user in users:
            own = counts.get(user["user_id"], rag_pb2.UserDocuments())
            user["documents"] = own.documents if stored else None
            user["document_embeds"] = own.index_embeds + own.question_embeds if stored else None
        body["documents"] = stored and {
            "embeds_today": stored.embeds_today, "embeds_limit": stored.embeds_limit,
            "questions_today": stored.questions_today}
        body["workers"].append({"name": "Document indexing",
                                "last_success": stored.last_success if stored else 0})
    return body
