"""The sidebar's news list route."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.generated import records_pb2
from backend.orchestrator import news
from tests.orchestrator.fake_auth import FakeAuth

FEED = "https://github.com/fastapi/fastapi/releases.atom"
LISTED = records_pb2.NewsList(
    articles=[records_pb2.NewsArticleOut(
        id=3, source="Release notes from fastapi", url="https://github.com/fastapi/fastapi/releases/tag/1",
        title="Release notes from fastapi: 0.168.1", text="Fixes caching.",
        published_at=1765700000, has_vector=True)],
    total=7, indexed=6, last_run_day="2026-12-17",
    sources=[records_pb2.NewsSourceCount(name="Release notes from fastapi", count=7)])


def client():
    stub = SimpleNamespace(ListNews=AsyncMock(return_value=LISTED))
    app = FastAPI()
    app.state.records_stub = stub
    app.state.auth_stub = FakeAuth(user_id=7, timezone="UTC")
    app.include_router(news.router)
    api = TestClient(app)
    api.cookies.set("session", "token")
    return api, stub


def test_news_is_listed_for_the_user(monkeypatch):
    monkeypatch.setenv("NEWS_FEEDS", FEED)
    api, stub = client()
    assert api.get("/api/news?limit=5&offset=10").json() == {
        "enabled": True, "feed": "fastapi/fastapi", "feeds": ["fastapi/fastapi"], "total": 7, "indexed": 6,
        "last_run": "2026-12-17",
        "sources": [{"name": "Release notes from fastapi", "count": 7}],
        "articles": [{"id": 3, "source": "Release notes from fastapi", "title": "Release notes from fastapi: 0.168.1",
                      "url": "https://github.com/fastapi/fastapi/releases/tag/1",
                      "text": "Fixes caching.", "published_at": 1765700000,
                      "has_vector": True}]}
    call = stub.ListNews.await_args
    assert (call.args[0].limit, call.args[0].offset) == (5, 10)
    assert dict(call.kwargs["metadata"])["x-user-id"] == "7"


def test_the_route_names_every_source(monkeypatch):
    monkeypatch.setenv("NEWS_FEEDS", f"{FEED} https://dev.to/feed")
    api, _ = client()
    body = api.get("/api/news").json()
    assert body["feeds"] == ["fastapi/fastapi", "dev.to"]
    assert body["feed"] == "fastapi/fastapi and dev.to"


def test_switched_off_news_says_so_without_listing(monkeypatch):
    monkeypatch.setenv("NEWS_FEEDS", "")
    api, stub = client()
    assert api.get("/api/news").json() == {
        "enabled": False, "feed": "", "feeds": [], "articles": [], "sources": [], "total": 0, "indexed": 0, "last_run": ""}
    stub.ListNews.assert_not_awaited()


def test_news_needs_a_session_and_validates_paging(monkeypatch):
    monkeypatch.setenv("NEWS_FEEDS", FEED)
    api, stub = client()
    api.cookies.clear()
    assert api.get("/api/news").status_code == 401
    api.cookies.set("session", "token")
    for query in ("limit=0", "limit=101", "offset=-1"):
        assert api.get(f"/api/news?{query}").status_code == 422
    stub.ListNews.assert_not_awaited()


def test_the_raw_feed_address_is_never_sent(monkeypatch):
    monkeypatch.setenv("NEWS_FEEDS", "https://user:secret@feeds.example.com/x.xml?token=abc")
    api, _ = client()
    assert "secret" not in api.get("/api/news").text
    assert "token=abc" not in api.get("/api/news").text


def test_the_route_passes_the_chosen_source_on(monkeypatch):
    monkeypatch.setenv("NEWS_FEEDS", FEED)
    api, stub = client()
    assert api.get("/api/news", params={"source": "DEV Community"}).status_code == 200
    assert stub.ListNews.await_args.args[0].source == "DEV Community"
    assert api.get("/api/news", params={"source": "x" * 201}).status_code == 422
