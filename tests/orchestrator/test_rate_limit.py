from unittest.mock import AsyncMock, MagicMock

import grpc
import pytest
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI
from fastapi.testclient import TestClient
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from starlette.requests import Request

from backend.orchestrator import auth
from backend.orchestrator.rate_limit import DEFAULT_LIMIT, client_address, limiter, reset_limits

@pytest.fixture
def client():
    reset_limits()
    app = FastAPI()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.state.auth_stub = MagicMock()
    app.state.auth_stub.Login = AsyncMock(
        return_value=MagicMock(session_token="t", user_id=1)
    )
    app.state.auth_stub.Register = AsyncMock(return_value=MagicMock(user_id=1))
    app.include_router(auth.router)
    return TestClient(app)

def test_login_allows_ten_attempts(client):
    body = {"username": "alice", "password": "pw"}
    for _ in range(10):
        assert client.post("/api/login", json=body).status_code == 200


def test_login_blocks_the_eleventh_attempt(client):
    body = {"username": "alice", "password": "pw"}
    for _ in range(10):
        client.post("/api/login", json=body)
    assert client.post("/api/login", json=body).status_code == 429


def test_blocked_request_never_reaches_grpc(client):
    body = {"username": "alice", "password": "pw"}
    for _ in range(11):
        client.post("/api/login", json=body)
    assert client.app.state.auth_stub.Login.await_count == 10


def test_register_blocks_the_sixth_attempt(client):
    body = {"username": "alice", "password": "password123"}
    for _ in range(5):
        assert client.post("/api/register", json=body).status_code == 201
    assert client.post("/api/register", json=body).status_code == 429


def test_me_returns_the_authenticated_username(client):
    client.cookies.set("session", "valid-session")
    client.app.state.auth_stub.ValidateSession = AsyncMock(
        return_value=MagicMock(valid=True, user_id=7, username="alice")
    )

    response = client.get("/api/me")

    assert response.status_code == 200
    assert response.json() == {"user_id": 7, "username": "alice"}

@pytest.fixture
def app_client():
    """The real app from main.py, so we test its actual wiring."""
    from backend.orchestrator import main

    reset_limits()
    main.app.state.auth_stub = MagicMock()
    main.app.state.auth_stub.Login = AsyncMock(
        return_value=MagicMock(session_token="t", user_id=1)
    )
    return TestClient(main.app)


def test_default_limit_blocks_the_request_after_the_last_allowed(app_client):
    for _ in range(DEFAULT_LIMIT.amount):
        assert app_client.get("/api/me").status_code == 401  # not logged in, fine
    assert app_client.get("/api/me").status_code == 429


def test_the_default_limit_allows_twenty_page_loads_a_minute(app_client):
    # Seen live: one page load makes 10 API calls, so six loads in a minute
    # hit the old limit of 60 and the page turned into JSON.
    assert {app_client.get("/api/me").status_code for _ in range(200)} == {401}


def test_the_page_and_its_files_are_not_counted(app_client, tmp_path, monkeypatch):
    # Its own page: CI runs these tests without building the frontend.
    for name in ("index.html", "service-worker.js"):
        (tmp_path / name).write_text("page")
    [mount] = [r for r in app_client.app.routes if getattr(r, "name", "") == "frontend"]
    monkeypatch.setattr(mount, "app", StaticFiles(directory=tmp_path, html=True))
    for path in ("/", "/service-worker.js", "/api/health"):
        app_client.get(path)
    for _ in range(DEFAULT_LIMIT.amount):
        assert app_client.get("/api/me").status_code == 401
    assert app_client.get("/api/me").status_code == 429
    for path in ("/", "/service-worker.js", "/api/health"):
        assert app_client.get(path).status_code == 200, path


def test_login_keeps_its_own_stricter_limit(app_client):
    body = {"username": "alice", "password": "pw"}
    for _ in range(10):
        assert app_client.post("/api/login", json=body).status_code == 200
    # Far below the default limit in total, yet login is already blocked.
    assert app_client.post("/api/login", json=body).status_code == 429


def test_blocked_response_tells_client_when_to_retry(app_client):
    for _ in range(DEFAULT_LIMIT.amount):
        app_client.get("/api/me")
    blocked = app_client.get("/api/me")
    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["Retry-After"]) <= 60

# ---- which address a limit counts -------------------------------------- #
SECRET = "s" * 40


@pytest.fixture(autouse=True)
def no_proxy_settings(monkeypatch):
    monkeypatch.delenv("TRUSTED_CLIENT_IP_HEADER", raising=False)
    monkeypatch.delenv("PROXY_SHARED_SECRET", raising=False)


@pytest.fixture
def hosted(monkeypatch):
    """Settings of the live host: behind Cloudflare, with the proxy secret."""
    monkeypatch.setenv("TRUSTED_CLIENT_IP_HEADER", "cf-connecting-ip")
    monkeypatch.setenv("PROXY_SHARED_SECRET", SECRET)


def address(headers):
    raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    request = Request({"type": "http", "headers": raw, "client": ("10.9.9.9", 1)})
    return client_address(request)


def via_proxy(visitor, secret=SECRET, edge="198.51.100.7"):
    return {
        "x-proxy-secret": secret,
        "x-forwarded-for": f"{visitor}, {edge}",
        "cf-connecting-ip": edge,
    }


def test_without_settings_only_the_connection_address_counts():
    headers = {"x-forwarded-for": "1.1.1.1", "cf-connecting-ip": "2.2.2.2",
               "x-proxy-secret": SECRET}
    assert address(headers) == "10.9.9.9"


def test_the_trusted_header_is_used_and_forwarded_for_is_ignored(hosted):
    headers = {"x-forwarded-for": "1.1.1.1", "cf-connecting-ip": "203.0.113.5"}
    assert address(headers) == "203.0.113.5"


def test_a_missing_trusted_header_falls_back_to_the_connection(hosted):
    assert address({"x-forwarded-for": "1.1.1.1"}) == "10.9.9.9"


def test_the_proxy_secret_unlocks_the_visitor_address(hosted):
    assert address(via_proxy("203.0.113.99")) == "203.0.113.99"
    assert address(via_proxy("2001:db8::1")) == "2001:db8::1"


@pytest.mark.parametrize("secret", ["", "wrong" * 8, SECRET[:-1], "$PROXY_SHARED_SECRET", "é" * 40])
def test_a_wrong_secret_is_ignored(hosted, secret):
    request = Request({"type": "http", "client": ("10.9.9.9", 1), "headers": [
        (b"x-proxy-secret", secret.encode("utf-8")),
        (b"x-forwarded-for", b"1.1.1.1"),
        (b"cf-connecting-ip", b"198.51.100.7"),
    ]})
    assert client_address(request) == "198.51.100.7"


def test_a_short_secret_is_never_accepted(monkeypatch, hosted):
    monkeypatch.setenv("PROXY_SHARED_SECRET", "short")
    assert address(via_proxy("1.1.1.1", secret="short")) == "198.51.100.7"


@pytest.mark.parametrize("visitor", ["", "not-an-address", "1.1.1.1:80"])
def test_an_unreadable_visitor_address_falls_back(hosted, visitor):
    assert address(via_proxy(visitor)) == "198.51.100.7"


def register(http, number, headers):
    body = {"username": f"user{number}", "password": "password123"}
    return http.post("/api/register", json=body, headers=headers).status_code


def test_changing_forwarded_for_does_not_reset_the_register_limit(app_client, hosted):
    app_client.app.state.auth_stub.Register = AsyncMock(return_value=MagicMock(user_id=1))
    codes = [
        register(app_client, n, {"x-forwarded-for": f"10.0.{n % 250}.1",
                                 "cf-connecting-ip": "203.0.113.50"})
        for n in range(6)
    ]
    assert codes == [201] * 5 + [429]


def test_changing_forwarded_for_does_not_reset_the_global_limit(app_client, hosted):
    codes = [
        app_client.get("/api/me", headers={
            "x-forwarded-for": f"10.0.{n % 250}.1", "cf-connecting-ip": "203.0.113.50",
        }).status_code
        for n in range(DEFAULT_LIMIT.amount + 1)
    ]
    assert codes == [401] * DEFAULT_LIMIT.amount + [429]


def test_visitors_behind_the_proxy_have_separate_limits(app_client, hosted):
    app_client.app.state.auth_stub.Register = AsyncMock(return_value=MagicMock(user_id=1))
    first = [register(app_client, n, via_proxy("203.0.113.1")) for n in range(6)]
    assert first == [201] * 5 + [429]
    assert register(app_client, 7, via_proxy("203.0.113.2")) == 201


# ---- per-username limit: holds across many addresses -------------------- #
@pytest.fixture
def wrong_password(client, hosted):
    error = grpc.aio.AioRpcError(
        grpc.StatusCode.UNAUTHENTICATED, grpc.aio.Metadata(), grpc.aio.Metadata(),
        details="Invalid username or password.",
    )
    client.app.state.auth_stub.Login = AsyncMock(side_effect=error)
    return client, client.app.state.auth_stub


def guess(http, number, username="victim"):
    return http.post(
        "/api/login",
        json={"username": username, "password": "wrong"},
        headers={"cf-connecting-ip": f"10.0.{number}.1"},
    )


def test_many_addresses_cannot_guess_one_account_forever(wrong_password):
    http, stub = wrong_password
    codes = [guess(http, n).status_code for n in range(10)]
    blocked = guess(http, 11, username="VICTIM")  # usernames ignore case

    assert codes == [401] * 10
    assert blocked.status_code == 429
    assert "account" in blocked.json()["detail"]
    assert int(blocked.headers["Retry-After"]) >= 1
    assert stub.Login.await_count == 10
    assert guess(http, 12, username="someone_else").status_code == 401


def test_successful_login_resets_the_account_limit(wrong_password):
    http, stub = wrong_password
    for n in range(9):
        guess(http, n)
    error = stub.Login.side_effect
    stub.Login.side_effect = None
    stub.Login.return_value = MagicMock(session_token="t", user_id=1)
    assert guess(http, 20).status_code == 200

    stub.Login.side_effect = error
    assert [guess(http, n).status_code for n in range(30, 40)] == [401] * 10
