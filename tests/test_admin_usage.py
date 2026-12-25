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
from backend.generated import auth_pb2, chat_pb2, rag_pb2
from backend.orchestrator import admin, auth as web_auth, prices
from backend.orchestrator.embeddings_worker import EmbeddingWorker
from backend.orchestrator.news_worker import NewsWorker
from backend.orchestrator.reminders_worker import ReminderWorker
from tests.orchestrator.fake_auth import FakeAuth, rpc_error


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
    assert usage_store.reserve(ram, 0, now=now) == ""
    usage_store.record(ram, 2, 100, 10, 60, now=now)
    assert usage_store.reserve(ram, 0, now=now) == ""
    usage_store.record(ram, 3, 200, 20, 999, now=now)  # never more than went in
    assert usage_store.reserve(ram, 0, now=now - 3 * 86_400) == ""
    usage_store.record(ram, 1, 50, 5, now=now - 3 * 86_400)
    assert usage_store.reserve(sita, 0, now=now - 20 * 86_400) == ""
    usage_store.record(sita, 4, 400, 40, now=now - 20 * 86_400)
    conn = db.get_connection()
    with conn:
        conn.execute("INSERT INTO web_searches (user_id, created_at) VALUES (?, ?)", (ram, now))
    conn.close()

    today = usage_store.report(1, now=now)
    assert today["calls_today"] == 5
    assert today["users"] == [{"user_id": ram, "messages": 2, "model_calls": 5,
                               "tokens_in": 300, "tokens_out": 30, "tokens_cached": 260,
                               "web_searches": 1, "blocked": False}]
    week = usage_store.report(7, now=now)["users"]
    assert [(u["user_id"], u["messages"], u["model_calls"]) for u in week] == [(ram, 3, 6)]
    month = usage_store.report(30, now=now)["users"]
    assert {u["user_id"] for u in month} == {ram, sita}


def test_an_old_usage_table_gains_cached_tokens(chat_db):
    ram = make_user("ram", "x")
    usage_store.record(ram, 1, 100, 10)
    conn = db.get_connection()
    with conn:
        conn.execute("ALTER TABLE turn_usage DROP COLUMN tokens_cached")
    conn.close()
    db.init_db()
    db.init_db()  # safe to repeat
    usage_store.record(ram, 1, 100, 10, 40)
    [row] = usage_store.report(1)["users"]
    assert (row["tokens_in"], row["tokens_cached"]) == (200, 40)


def test_the_daily_limit_counts_messages_per_quota_day(chat_db):
    ram, sita = make_user("ram", "x"), make_user("sita", "x")
    now = 1_800_000_000
    assert [usage_store.reserve(ram, 2, now=now) for _ in range(3)] == ["", "", "limit"]
    assert usage_store.reserve(sita, 2, now=now) == ""          # each user's own
    assert usage_store.reserve(ram, 2, now=now + 86_400) == ""  # a new day
    assert usage_store.reserve(ram, 0, now=now) == ""           # 0: no limit
    [mine] = [u for u in usage_store.report(1, now=now)["users"] if u["user_id"] == ram]
    assert mine["messages"] == 3  # the refused one is not counted


def test_a_blocked_user_is_refused_until_unblocked(chat_db):
    ram = make_user("ram", "x")
    usage_store.set_blocked(ram, True)
    usage_store.set_blocked(ram, True)  # safe to repeat
    assert usage_store.reserve(ram, 0) == "blocked"
    [row] = usage_store.report(7)["users"]  # listed even with nothing used
    assert row["blocked"] is True and row["messages"] == 0
    usage_store.set_blocked(ram, False)
    assert usage_store.reserve(ram, 0) == ""
    usage_store.set_blocked(12345, True)  # a user chat has not seen yet
    assert usage_store.reserve(make_user("new", "x"), 0) == ""


def test_the_report_needs_no_user_but_recording_does():
    assert "/chat.ChatService/GetUsageReport" in chat_service.TOKEN_ONLY_METHODS
    assert "/chat.ChatService/RecordTurnUsage" not in chat_service.TOKEN_ONLY_METHODS
    assert "/chat.ChatService/ReserveTurn" not in chat_service.TOKEN_ONLY_METHODS
    assert "/chat.ChatService/SetUserBlocked" in chat_service.TOKEN_ONLY_METHODS


# ---- the route --------------------------------------------------------------
def client(user_id):
    auth_stub = FakeAuth(user_id=user_id)
    auth_stub.ListUsers = AsyncMock(return_value=auth_pb2.ListUsersResponse(users=[
        auth_pb2.UserSummary(user_id=7, username="boss", created_at=100, last_seen=200),
        auth_pb2.UserSummary(user_id=8, username="ram", created_at=150, last_seen=0)]))
    chat = SimpleNamespace(GetUsageReport=AsyncMock(return_value=chat_pb2.UsageReport(
        users=[chat_pb2.UserUsage(user_id=8, messages=2, model_calls=5, tokens_in=90,
                                  tokens_out=9, tokens_cached=40, web_searches=1, blocked=True)], calls_today=5)),
        SetUserBlocked=AsyncMock(return_value=chat_pb2.SetUserBlockedResponse()))
    app = FastAPI()
    app.state.auth_stub, app.state.grpc_stub = auth_stub, chat
    app.include_router(admin.router)
    app.include_router(web_auth.router)
    api = TestClient(app)
    api.cookies.set("session", "token")
    return api, auth_stub, chat


@pytest.mark.parametrize("model, tokens, dollars", [
    ("gemini-3.5-flash-lite", (1_000_000, 0, 0), 0.30),
    ("gemini-3.5-flash-lite", (1_000_000, 1_000_000, 0), 0.03),  # all of it cached
    ("gemini-3.5-flash-lite", (0, 0, 1_000_000), 2.50),
    ("models/gemini-3.5-flash-lite", (1_000_000, 500_000, 100_000), 0.415),
    ("gemini-3.5-flash-lite", (0, 0, 0), 0),
    ("another-model", (1_000_000, 0, 0), None),  # no made-up price
])
def test_tokens_are_priced_by_model(model, tokens, dollars):
    found = prices.cost_usd(model, *tokens)
    assert found == (dollars if dollars is None else pytest.approx(dollars))


def test_an_unknown_model_has_no_cost(monkeypatch):
    monkeypatch.setenv("DOCUMENTS_ENABLED", "0")
    monkeypatch.setenv("ADMIN_USER_IDS", "7")
    monkeypatch.setenv("GEMINI_MODEL", "another-model")
    body = client(7)[0].get("/api/admin/usage").json()
    assert body["cost_usd"] is None and [u["cost_usd"] for u in body["users"]] == [None, None]
    assert body["model"] == "another-model"


def test_an_admin_sees_every_user_heaviest_first(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("DOCUMENTS_ENABLED", "0")  # a developer's .env may turn it on
    monkeypatch.setenv("ADMIN_USER_IDS", "3, 7")
    api, _, chat = client(7)
    assert api.get("/api/me").json()["is_admin"] is True
    body = api.get("/api/admin/usage?days=30").json()
    assert body["calls_today"] == 5 and body["days"] == 30
    # 50 at $0.30, 40 cached at $0.03 and 9 out at $2.50 a million.
    cost = body["users"][0].pop("cost_usd")
    assert cost == pytest.approx(0.0000387) == body["cost_usd"]
    assert body["users"][1].pop("cost_usd") == 0
    assert body["users"] == [
        {"user_id": 8, "username": "ram", "created_at": 150, "last_seen": 0, "messages": 2,
         "model_calls": 5, "tokens_in": 90, "tokens_out": 9, "tokens_cached": 40, "web_searches": 1,
         "blocked": True, "admin": False},
        {"user_id": 7, "username": "boss", "created_at": 100, "last_seen": 200, "messages": 0,
         "model_calls": 0, "tokens_in": 0, "tokens_out": 0, "tokens_cached": 0, "web_searches": 0,
         "blocked": False, "admin": True}]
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


def test_an_admin_blocks_and_unblocks_a_user_but_never_an_admin(monkeypatch):
    monkeypatch.setenv("ADMIN_USER_IDS", "7 9")
    api, _, chat = client(7)
    assert api.post("/api/admin/users/8/block", json={"blocked": True}).status_code == 200
    sent = chat.SetUserBlocked.await_args.args[0]
    assert (sent.user_id, sent.blocked) == (8, True)
    assert api.post("/api/admin/users/9/block", json={"blocked": True}).status_code == 400
    assert api.post("/api/admin/users/8/block", json={}).status_code == 422
    assert chat.SetUserBlocked.await_count == 1
    other, _, other_chat = client(8)
    assert other.post("/api/admin/users/7/block", json={"blocked": True}).status_code == 404
    other_chat.SetUserBlocked.assert_not_awaited()


def test_an_admin_resets_a_password_and_it_reaches_no_log(monkeypatch, caplog):
    monkeypatch.setenv("ADMIN_USER_IDS", "7 9")
    api, auth_stub, _ = client(7)
    auth_stub.ResetPassword = AsyncMock(return_value=auth_pb2.ResetPasswordResponse(
        temporary_password="Temp-Marker-12345"))
    with caplog.at_level("DEBUG"):
        response = api.post("/api/admin/users/8/password")
    assert response.json() == {"temporary_password": "Temp-Marker-12345"}
    assert response.headers["cache-control"] == "no-store"
    assert auth_stub.ResetPassword.await_args.args[0].user_id == 8
    assert "Admin reset password for user_id=8" in caplog.text
    assert "Temp-Marker" not in caplog.text
    for blocked in (9, 0):
        refused = api.post(f"/api/admin/users/{blocked}/password")
        assert (refused.status_code, refused.json()["detail"]) == (400, "That account cannot be reset.")
    auth_stub.ResetPassword.side_effect = rpc_error(grpc.StatusCode.NOT_FOUND, "User not found.")
    assert api.post("/api/admin/users/8/password").status_code == 404


def test_only_an_admin_can_reset(monkeypatch):
    monkeypatch.setenv("ADMIN_USER_IDS", "7")
    api, auth_stub, _ = client(8)
    auth_stub.ResetPassword = AsyncMock()
    assert api.post("/api/admin/users/7/password").status_code == 404
    auth_stub.ResetPassword.assert_not_awaited()


# ---- documents and background work ------------------------------------------
def with_documents(api, answer):
    api.app.state.rag_stub = SimpleNamespace(DocumentUsage=AsyncMock(
        **({"side_effect": answer} if isinstance(answer, Exception) else {"return_value": answer})))


def test_document_counts_come_without_titles(monkeypatch):
    monkeypatch.setenv("ADMIN_USER_IDS", "7")
    monkeypatch.setenv("DOCUMENTS_ENABLED", "1")
    api, _, _ = client(7)
    with_documents(api, rag_pb2.DocumentUsageResponse(
        users=[rag_pb2.UserDocuments(user_id=8, documents=3, chunks=40, bytes=9000,
                                     index_embeds=10, question_embeds=2)],
        embeds_today=12, embeds_limit=700, last_success=500, questions_today=5))
    body = api.get("/api/admin/usage?days=30").json()
    assert api.app.state.rag_stub.DocumentUsage.await_args.args[0].days == 30
    assert [u["document_embeds"] for u in body["users"]] == [12, 0]
    assert [u["documents"] for u in body["users"]] == [3, 0]
    assert body["documents"] == {"embeds_today": 12, "embeds_limit": 700, "questions_today": 5}
    assert body["workers"][-1] == {"name": "Document indexing", "last_success": 500}


def test_the_page_still_answers_when_the_rag_service_is_down(monkeypatch):
    monkeypatch.setenv("ADMIN_USER_IDS", "7")
    monkeypatch.setenv("DOCUMENTS_ENABLED", "1")
    api, _, _ = client(7)
    with_documents(api, rpc_error(grpc.StatusCode.UNAVAILABLE, "down"))
    answer = api.get("/api/admin/usage")
    assert answer.status_code == 200
    body = answer.json()
    assert body["documents"] is None and body["users"][0]["documents"] is None
    assert body["users"][0]["document_embeds"] is None
    assert body["workers"][-1] == {"name": "Document indexing", "last_success": 0}


def test_each_worker_reports_its_last_good_pass(monkeypatch):
    monkeypatch.setenv("ADMIN_USER_IDS", "7")
    monkeypatch.delenv("DOCUMENTS_ENABLED", raising=False)
    api, _, _ = client(7)
    api.app.state.workers = {"Search indexing": SimpleNamespace(last_success=100),
                             "Task reminders": None}
    assert api.get("/api/admin/usage").json()["workers"] == [
        {"name": "Search indexing", "last_success": 100},
        {"name": "Task reminders", "last_success": None}]  # None: switched off


@pytest.mark.parametrize("make", [
    lambda: EmbeddingWorker(records_stub=None, embed=None, model="m", poll_interval=0.01),
    lambda: ReminderWorker(records_stub=None, push=None, poll_interval=0.01),
    lambda: NewsWorker(records_stub=None, embed=None, feeds=[], model="m", poll_interval=0.01)])
def test_a_failed_pass_does_not_count_as_one(make, monkeypatch):
    worker, passes = make(), []

    def run_once():
        passes.append(1)
        if len(passes) == 1:
            raise RuntimeError("down")
        if len(passes) == 2:
            assert worker.last_success == 0
        else:
            worker._stop_event.set()
        return False

    monkeypatch.setattr(worker, "run_once", run_once)
    worker._run()
    assert worker.last_success >= time.time() - 5
