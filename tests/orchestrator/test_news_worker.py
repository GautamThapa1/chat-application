"""The daily news worker: claim the day, fetch, store, then embed with a daily cap."""

import logging
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from backend.generated import records_pb2
from backend.orchestrator import news_worker
from backend.orchestrator.grpc_session import internal_metadata
from backend.orchestrator.news_worker import NewsWorker
from backend.records import store

FEED = "https://github.com/acme/tool/releases.atom"
UTC = timezone.utc


def atom(count=3, marker=""):
    entries = "".join(
        f'<entry><title>1.{i}.0{marker}</title>'
        f'<link rel="alternate" href="https://github.com/acme/tool/releases/tag/1.{i}.0"/>'
        f'<updated>2026-12-{10 + i:02d}T08:00:00Z</updated>'
        f'<content type="html">&lt;p&gt;Notes {i}{marker}&lt;/p&gt;</content></entry>'
        for i in range(count))
    return (f'<feed xmlns="http://www.w3.org/2005/Atom"><title>Release notes from tool</title>'
            f'{entries}</feed>').encode()


class Web:
    def __init__(self, body=None, status=200, hosts=None):
        self.body, self.status, self.calls = body if body is not None else atom(), status, 0
        self.hosts = hosts or {}  # host -> (status, body), for tests with several feeds
        self.urls = []

    def client(self):
        def handler(request):
            self.calls += 1
            self.urls.append(str(request.url))
            if request.url.host == "broken.example":
                return httpx.Response(500)
            if request.url.host in self.hosts:
                status, body = self.hosts[request.url.host]
                return httpx.Response(status, content=body)
            return httpx.Response(self.status, content=self.body)
        return httpx.Client(transport=httpx.MockTransport(handler))


class Embedder:
    def __init__(self, fail=False):
        self.texts, self.fail = [], fail

    def __call__(self, text):
        if self.fail:
            raise TimeoutError("429 " + text)
        self.texts.append(text)
        return [0.5, 0.5]


def make(records, web=None, embed=None, feeds=(FEED,), **kwargs):
    kwargs.setdefault("timezone", "UTC")
    return NewsWorker(records_stub=records, embed=embed or Embedder(), feeds=list(feeds),
                      model="m", http_client=(web or Web()).client(), **kwargs)


def at(hour, minute=0, day=18, tz=UTC):
    return datetime(2026, 12, day, hour, minute, tzinfo=tz)


def articles():
    return store.read(lambda c: c.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0])


def vectors():
    return store.read(lambda c: c.execute("SELECT COUNT(*) FROM news_vectors").fetchone()[0])


def rss(count, host="dev.to"):
    items = "".join(
        f"<item><title>Post {i}</title><link>https://{host}/p/{i}</link>"
        f"<description>Text {i}</description>"
        f"<pubDate>Mon, {1 + i % 28:02d} Dec 2026 08:00:00 +0000</pubDate></item>"
        for i in range(count))
    return f"<rss><channel><title>{host}</title>{items}</channel></rss>".encode()


def test_more_than_three_feeds_are_refused_at_startup(monkeypatch):
    monkeypatch.setenv("NEWS_FEEDS", " ".join(f"https://f{i}.example/feed" for i in range(4)))
    with pytest.raises(ValueError):
        NewsWorker.from_env(object(), object())
    monkeypatch.setenv("NEWS_FEEDS", f"{FEED} https://dev.to/feed https://f.example/feed")
    assert NewsWorker.from_env(object(), object()) is not None
    monkeypatch.setenv("NEWS_FEEDS", "ftp://example.com/feed")
    with pytest.raises(ValueError):
        NewsWorker.from_env(object(), object())


def test_the_same_feed_listed_twice_is_read_once(monkeypatch):
    monkeypatch.setenv("NEWS_FEEDS", "https://dev.to/feed https://dev.to/feed/ https://dev.to/feed")
    worker = NewsWorker.from_env(object(), object())
    assert worker._feeds == ["https://dev.to/feed"]


def test_the_cap_is_per_feed_so_a_busy_feed_does_not_crowd_out_a_quiet_one(records_runtime):
    web = Web(hosts={"busy.example": (200, rss(40, "busy.example")),
                     "quiet.example": (200, rss(3, "quiet.example"))})
    worker = make(records_runtime, web, max_articles=5,
                  feeds=("https://busy.example/feed", "https://quiet.example/feed"))
    worker.run_once(at(7))
    assert articles() == 8  # 5 from the busy feed, all 3 of the quiet one
    sources = store.read(lambda c: dict(c.execute(
        "SELECT source, COUNT(*) FROM news_articles GROUP BY source").fetchall()))
    assert sources == {"busy.example": 5, "quiet.example": 3}


def test_one_feed_failing_does_not_stop_the_others(records_runtime):
    web = Web(hosts={"broken.example": (404, b"nope"), "dev.to": (200, rss(3))})
    worker = make(records_runtime, web, feeds=("https://broken.example/feed", "https://dev.to/feed"))
    assert worker.run_once(at(7)) is True
    assert articles() == 3
    worker.run_once(at(8))
    assert web.calls == 2  # the day is handled: nothing is fetched again


def test_an_article_in_two_feeds_is_stored_once(records_runtime):
    web = Web(hosts={"a.example": (200, rss(2, "same.example")),
                     "b.example": (200, rss(2, "same.example"))})
    worker = make(records_runtime, web, feeds=("https://a.example/f", "https://b.example/f"))
    worker.run_once(at(7))
    assert articles() == 2


def test_the_log_names_no_feed_address(records_runtime, caplog):
    caplog.set_level(logging.INFO)
    web = Web(hosts={"dev.to": (200, rss(2))})
    make(records_runtime, web, feeds=("https://dev.to/feed?token=secret",)).run_once(at(7))
    # httpx's own request line (a library logger) is not ours to judge; ours name no address.
    ours = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("backend."))
    assert "dev.to" not in ours and "secret" not in ours
    assert "feed 1 of 1" in ours


def test_from_env_none_without_feeds(monkeypatch):
    monkeypatch.delenv("NEWS_FEEDS", raising=False)
    assert NewsWorker.from_env(object(), object()) is None
    monkeypatch.setenv("NEWS_FEEDS", "  ")
    assert NewsWorker.from_env(object(), object()) is None


def test_runs_once_per_local_day(records_runtime):
    web = Web()
    worker = make(records_runtime, web, run_at="06:00")
    assert worker.run_once(at(5, 59)) is False  # before the run time
    assert web.calls == 0 and articles() == 0
    assert worker.run_once(at(6, 0, tz=UTC)) is True
    assert web.calls == 1 and articles() == 3
    worker.run_once(at(9))
    assert web.calls == 1  # the day ran once
    # A second web app (or a restart) is refused by records, so it does not fetch.
    other = make(records_runtime, web)
    other.run_once(at(9))
    assert web.calls == 1
    worker.run_once(at(6, 30, day=19))
    assert web.calls == 2  # next day


def test_claim_refused_skips_the_fetch(records_runtime):
    records_runtime.ClaimNewsRun(records_pb2.ClaimNewsRunRequest(day="2026-12-18"),
                                 metadata=internal_metadata())
    web = Web()
    make(records_runtime, web).run_once(at(7))
    assert web.calls == 0 and articles() == 0


def test_day_uses_news_timezone(records_runtime):
    from zoneinfo import ZoneInfo
    web = Web()
    worker = make(records_runtime, web, timezone="Asia/Kathmandu", run_at="06:00")
    # 23:30 UTC on the 17th is 05:15 on the 18th in Kathmandu: before the run time.
    worker.run_once(datetime(2026, 12, 17, 23, 30, tzinfo=UTC))
    assert web.calls == 0
    # 00:30 UTC on the 18th is 06:15 on the 18th there.
    worker.run_once(datetime(2026, 12, 18, 0, 30, tzinfo=UTC))
    assert web.calls == 1
    again = records_runtime.ClaimNewsRun(records_pb2.ClaimNewsRunRequest(day="2026-12-18"),
                                         metadata=internal_metadata())
    assert again.stored is False  # the claimed day is the local date
    assert ZoneInfo("Asia/Kathmandu")


def test_one_failing_feed_does_not_stop_the_others(records_runtime):
    worker = make(records_runtime, feeds=["https://broken.example/feed.xml", FEED])
    assert worker.run_once(at(7)) is True
    assert articles() == 3


def test_only_the_newest_articles_are_kept(records_runtime):
    make(records_runtime, Web(atom(5)), max_articles=2).run_once(at(7))
    titles = store.read(lambda c: [r[0] for r in c.execute(
        "SELECT title FROM news_articles ORDER BY published_at DESC")])
    assert titles == ["Release notes from tool: 1.4.0", "Release notes from tool: 1.3.0"]


def test_embeds_pending_and_stores_vector_with_hash_and_model(records_runtime):
    embed = Embedder()
    worker = make(records_runtime, embed=embed)
    worker.run_once(at(7))
    assert vectors() == 3
    assert embed.texts[0].startswith("Release notes from tool: 1.")
    rows = store.read(lambda c: c.execute(
        """SELECT v.model, v.content_hash = a.content_hash AS same, v.chunk_no
             FROM news_vectors v JOIN news_articles a ON a.id = v.article_id""").fetchall())
    assert all(r["model"] == "m" and r["same"] and r["chunk_no"] == 0 for r in rows)
    assert worker.run_once(at(8)) is False  # nothing left to do


def test_embedding_failure_keeps_articles_and_retries_next_pass(records_runtime):
    web = Web()
    embed = Embedder(fail=True)
    worker = make(records_runtime, web, embed=embed)
    worker.run_once(at(7))
    assert articles() == 3 and vectors() == 0
    embed.fail = False
    assert worker.run_once(at(7, 1)) is True
    assert vectors() == 3 and web.calls == 1  # no second fetch the same day


def test_daily_embedding_cap_holds_across_passes_and_resets_next_day(records_runtime):
    embed = Embedder()
    worker = make(records_runtime, Web(atom(5)), embed=embed, max_embeds=2)
    worker.run_once(at(7))
    assert vectors() == 2
    assert worker.run_once(at(8)) is False and vectors() == 2
    worker.run_once(at(7, day=19))
    assert vectors() == 4


def test_logs_hold_counts_only(records_runtime, caplog):
    marker = "SECRET-MARKER-123"
    embed = Embedder(fail=True)
    with caplog.at_level(logging.DEBUG):
        worker = make(records_runtime, Web(atom(2, marker)), embed=embed)
        worker.run_once(at(7))
        worker.run_once(at(8))
    assert marker not in caplog.text
    assert any("news" in r.getMessage().lower() for r in caplog.records)
    assert news_worker.logger.name == "backend.orchestrator.news_worker"
