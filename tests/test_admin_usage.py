"""The admin usage page's data: who the users are and what they used."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.auth import store as auth_store
from backend.chat import chat_service, db, usage_store
from backend.chat.grpc_test_support import make_user
from backend.generated import auth_pb2, chat_pb2
from backend.orchestrator import admin, auth as web_auth
from tests.orchestrator.fake_auth import FakeAuth


@pytest.fixture
def auth_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "admin-test-key")
    monkeypatch.setattr(auth_store, "DB_PATH", str(tmp_path / "auth.db"))
    auth_store.init_db()


@pytest.fixture
def chat_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setenv("DATABASE_KEY", "admin-test-key")
    db.init_db()


def test_users_are_listed_with_when_they_were_last_active(auth_db):
    before = int(time.time()) - 2
    ram = auth_store.register_user("ram", "password-123")
    auth_store.register_user("sita", "password-123")
    auth_store.create_session(ram)
    users = {u["username"]: u for u in auth_store.list_users()}
    assert users["ram"]["user_id"] == ram and users["ram"]["created_at"] >= before
    assert users["ram"]["last_seen"] >= before and users["sita"]["last_seen"] == 0
    assert set(users["ram"]) == {"user_id", "username", "created_at", "last_seen"}


def test_an_old_users_table_gains_last_seen(auth_db):
    conn = auth_store.get_connection()
    with conn:
        conn.execute("ALTER TABLE users DROP COLUMN last_seen")
    conn.close()
    auth_store.init_db()
    auth_store.register_user("old_user", "password-123")
    assert auth_store.list_users()[0]["last_seen"] == 0


def test_usage_adds_up_per_user_within_the_window(chat_db):
    ram, sita = make_user("ram", "x"), make_user("sita", "x")
    now = 1_800_000_000
    usage_store.record(ram, 2, 100, 10, now=now)
    usage_store.record(ram, 3, 200, 20, now=now)
    usage_store.record(ram, 1, 50, 5, now=now - 3 * 86_400)
    usage_store.record(sita, 4, 400, 40, now=now - 20 * 86_400)
    conn = db.get_connection()
    with conn:
        conn.execute("INSERT INTO web_searches (user_id, created_at) VALUES (?, ?)", (ram, now))
    conn.close()

    today = usage_store.report(1, now=now)
    assert today["calls_today"] == 5
    assert today["users"] == [{"user_id": ram, "messages": 2, "model_calls": 5,
                               "tokens_in": 300, "tokens_out": 30, "web_searches": 1}]
    week = usage_store.report(7, now=now)["users"]
    assert [(u["user_id"], u["messages"], u["model_calls"]) for u in week] == [(ram, 3, 6)]
    month = usage_store.report(30, now=now)["users"]
    assert {u["user_id"] for u in month} == {ram, sita}


def test_the_report_needs_no_user_but_recording_does():
    assert "/chat.ChatService/GetUsageReport" in chat_service.TOKEN_ONLY_METHODS
    assert "/chat.ChatService/RecordTurnUsage" not in chat_service.TOKEN_ONLY_METHODS


# ---- the route --------------------------------------------------------------
def client(user_id):
    auth_stub = FakeAuth(user_id=user_id)
    auth_stub.ListUsers = AsyncMock(return_value=auth_pb2.ListUsersResponse(users=[
        auth_pb2.UserSummary(user_id=7, username="boss", created_at=100, last_seen=200),
        auth_pb2.UserSummary(user_id=8, username="ram", created_at=150, last_seen=0)]))
    chat = SimpleNamespace(GetUsageReport=AsyncMock(return_value=chat_pb2.UsageReport(
        users=[chat_pb2.UserUsage(user_id=8, messages=2, model_calls=5, tokens_in=90,
                                  tokens_out=9, web_searches=1)], calls_today=5)))
    app = FastAPI()
    app.state.auth_stub, app.state.grpc_stub = auth_stub, chat
    app.include_router(admin.router)
    app.include_router(web_auth.router)
    api = TestClient(app)
    api.cookies.set("session", "token")
    return api, auth_stub, chat


def test_an_admin_sees_every_user_heaviest_first(monkeypatch):
    monkeypatch.setenv("ADMIN_USER_IDS", "3, 7")
    api, _, chat = client(7)
    assert api.get("/api/me").json()["is_admin"] is True
    body = api.get("/api/admin/usage?days=30").json()
    assert body["calls_today"] == 5 and body["days"] == 30
    assert body["users"] == [
        {"user_id": 8, "username": "ram", "created_at": 150, "last_seen": 0, "messages": 2,
         "model_calls": 5, "tokens_in": 90, "tokens_out": 9, "web_searches": 1},
        {"user_id": 7, "username": "boss", "created_at": 100, "last_seen": 200, "messages": 0,
         "model_calls": 0, "tokens_in": 0, "tokens_out": 0, "web_searches": 0}]
    assert chat.GetUsageReport.await_args.args[0].days == 30
    assert api.get("/api/admin/usage?days=0").status_code == 422


@pytest.mark.parametrize("admins", ["", "1", "abc"])
def test_anyone_else_gets_not_found_and_nothing_is_read(monkeypatch, admins):
    monkeypatch.setenv("ADMIN_USER_IDS", admins)
    api, auth_stub, chat = client(8)
    assert "is_admin" not in api.get("/api/me").json()
    assert api.get("/api/admin/usage").status_code == 404
    auth_stub.ListUsers.assert_not_awaited()
    chat.GetUsageReport.assert_not_awaited()
