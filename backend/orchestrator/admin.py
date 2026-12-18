"""The admin page: who the users are and how much of the AI they used.

Only the accounts in ADMIN_USER_IDS may read it; to anyone else the route does
not exist. Names and numbers only, never anything a user wrote."""

from __future__ import annotations

import os

import grpc
from fastapi import APIRouter, HTTPException, Query, Request

from backend.generated import auth_pb2, chat_pb2
from backend.orchestrator import records
from backend.orchestrator.grpc_session import internal_metadata
from backend.orchestrator.rpc_log import log_rpc_failure

router = APIRouter(prefix="/api/admin", tags=["admin"])

_COUNTS = ("messages", "model_calls", "tokens_in", "tokens_out", "web_searches")


def is_admin(user_id: int) -> bool:
    return str(user_id) in os.getenv("ADMIN_USER_IDS", "").replace(",", " ").split()


@router.get("/usage")
async def usage(request: Request, days: int = Query(7, ge=1, le=31)):
    who = await records.identity(request)
    if not is_admin(who.user_id):
        raise HTTPException(status_code=404, detail="Not Found")
    try:
        listed = await request.app.state.auth_stub.ListUsers(
            auth_pb2.ListUsersRequest(), metadata=internal_metadata())
        report = await request.app.state.grpc_stub.GetUsageReport(
            chat_pb2.UsageReportRequest(days=days), metadata=internal_metadata())
    except grpc.aio.AioRpcError as exc:
        log_rpc_failure("AdminUsage", exc)
        raise HTTPException(status_code=503, detail="Service temporarily unavailable.") from exc
    used = {u.user_id: u for u in report.users}
    users = [{"user_id": u.user_id, "username": u.username, "created_at": u.created_at,
              "last_seen": u.last_seen,
              **{key: getattr(used.get(u.user_id), key, 0) for key in _COUNTS}}
             for u in listed.users]
    users.sort(key=lambda u: (-u["model_calls"], u["username"].lower()))
    return {"days": days, "calls_today": report.calls_today, "users": users}
