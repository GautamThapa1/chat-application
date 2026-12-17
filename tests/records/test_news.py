"""Shared news articles: natural-key upserts, vectors, search, one run per day."""

import time

import grpc
import pytest

from backend.generated import records_pb2
from backend.records import news, server, store
from tests.records.conftest import code_of

DAY = 24 * 3600
NOW = int(time.time())


def article(url="https://example.com/a", title="Release 1.0", text="Fast new parser",
            published_at=None, source="Releases"):
    return {"source": source, "url": url, "title": title, "text": text,
            "published_at": NOW if published_at is None else published_at}


def only_id(url="https://example.com/a"):
    return store.read(lambda c: c.execute(
        "SELECT id FROM news_articles WHERE url = ?", (url,)).fetchone()[0])


def test_upsert_is_idempotent_by_url(records_db):
    assert news.upsert_articles([article()]) == 1
    assert news.upsert_articles([article()]) == 0
    count = store.read(lambda c: c.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0])
    assert count == 1


def test_changed_text_drops_old_vector(records_db):
    news.upsert_articles([article()])
    job = news.vectors_needed("m", 10)[0]
    assert news.upsert_vector(job["article_id"], job["content_hash"], "m", [1.0, 0.0])
    assert news.vectors_needed("m", 10) == []
    assert [r["url"] for r in news.search_articles("zzz", [1.0, 0.0], "m", 5, 7)] \
        == ["https://example.com/a"]

    assert news.upsert_articles([article(text="Rewritten text about parser")]) == 1
    assert [j["article_id"] for j in news.vectors_needed("m", 10)] == [job["article_id"]]
    hits = news.search_articles("unrelated", [1.0, 0.0], "m", 5, 7)
    assert hits == []  # the old vector is not served for the new text
    rows = store.read(lambda c: c.execute("SELECT COUNT(*) FROM news_vectors").fetchone()[0])
    assert rows == 0


def test_upsert_vector_refused_for_stale_hash(records_db):
    news.upsert_articles([article()])
    old = news.vectors_needed("m", 10)[0]
    news.upsert_articles([article(text="Changed")])
    assert news.upsert_vector(old["article_id"], old["content_hash"], "m", [1.0]) is False
    assert news.upsert_vector(99999, "x", "m", [1.0]) is False


def test_search_ranks_by_vector_and_falls_back_to_words(records_db):
    news.upsert_articles([
        article("https://example.com/a", "Parser release", "Faster parsing"),
        article("https://example.com/b", "Docs update", "Typo fixes"),
    ])
    # No vectors at all: keywords still find the match, and only it.
    hits = news.search_articles("parser", [1.0, 0.0], "m", 5, 7)
    assert [h["url"] for h in hits] == ["https://example.com/a"]
    assert news.search_articles("parser", [], "", 5, 7)[0]["url"] == "https://example.com/a"

    jobs = {j["title"]: j for j in news.vectors_needed("m", 10)}
    news.upsert_vector(jobs["Parser release"]["article_id"],
                       jobs["Parser release"]["content_hash"], "m", [0.0, 1.0])
    news.upsert_vector(jobs["Docs update"]["article_id"],
                       jobs["Docs update"]["content_hash"], "m", [1.0, 0.0])
    hits = news.search_articles("something", [1.0, 0.0], "m", 5, 7)
    assert [h["title"] for h in hits][0] == "Docs update"
    assert {h["title"] for h in hits} == {"Docs update", "Parser release"}
    # A vector of another size is ignored, not an error.
    assert news.search_articles("parser", [1.0, 0.0, 0.0], "m", 5, 7)[0]["title"] == "Parser release"


def test_search_limits_days_and_cuts_text(records_db):
    now = int(time.time())
    news.upsert_articles([
        article("https://example.com/new", "Parser new", "x" * 5000, now),
        article("https://example.com/old", "Parser old", "short", now - 10 * DAY),
    ])
    hits = news.search_articles("parser", [], "", 10, 3)
    assert [h["title"] for h in hits] == ["Parser new"]
    assert len(hits[0]["text"]) <= 2000
    assert len(news.search_articles("parser", [], "", 10, 30)) == 2


def test_claim_run_once_per_day(records_db):
    assert news.claim_run("2026-12-18") is True
    assert news.claim_run("2026-12-18") is False
    assert news.claim_run("2026-12-19") is True
    with pytest.raises(store.InvalidInput):
        news.claim_run("tomorrow")


def test_purge_removes_old_rows_and_vectors(records_db):
    news.upsert_articles([article("https://example.com/old"), article("https://example.com/new")])
    old = only_id("https://example.com/old")
    job = next(j for j in news.vectors_needed("m", 10) if j["article_id"] == old)
    news.upsert_vector(old, job["content_hash"], "m", [1.0])

    def age(conn):
        with conn:
            conn.execute("UPDATE news_articles SET fetched_at = ? WHERE id = ?",
                         (int(time.time()) - 20 * DAY, old))
    store.read(age)
    assert news.purge(14) == 1
    urls = store.read(lambda c: [r[0] for r in c.execute("SELECT url FROM news_articles")])
    assert urls == ["https://example.com/new"]
    assert store.read(lambda c: c.execute(
        "SELECT COUNT(*) FROM news_vectors").fetchone()[0]) == 0


def test_bad_input_is_refused(records_db):
    for bad in (article(url="javascript:alert(1)"), article(url="file:///etc/passwd"),
                article(url=""), article(title="  ")):
        with pytest.raises(store.InvalidInput):
            news.upsert_articles([bad])
    with pytest.raises(ValueError):
        news.upsert_vector(1, "h", "m", [float("nan")])


def test_news_rpcs_need_token_and_writes_are_token_only(run_records):
    writes = {"UpsertNewsArticles", "NewsVectorsNeeded", "UpsertNewsVector",
              "ClaimNewsRun", "PurgeNews"}
    assert {f"/records.RecordsService/{name}" for name in writes} <= server.TOKEN_ONLY_METHODS
    assert "/records.RecordsService/SearchNews" not in server.TOKEN_ONLY_METHODS

    async def scenario(stub, meta):
        assert await code_of(stub.SearchNews(records_pb2.SearchNewsRequest(query="x"))) \
            == grpc.StatusCode.UNAUTHENTICATED
        assert await code_of(stub.ClaimNewsRun(records_pb2.ClaimNewsRunRequest(day="2026-12-18"))) \
            == grpc.StatusCode.UNAUTHENTICATED
        token_only = meta(1)[:1]
        claimed = await stub.ClaimNewsRun(
            records_pb2.ClaimNewsRunRequest(day="2026-12-18"), metadata=token_only)
        assert claimed.stored
        stored = await stub.UpsertNewsArticles(records_pb2.UpsertNewsArticlesRequest(
            articles=[records_pb2.NewsArticleIn(
                source="S", url="https://example.com/r", title="Parser", text="fast",
                published_at=int(time.time()))]), metadata=token_only)
        assert stored.stored
        jobs = await stub.NewsVectorsNeeded(
            records_pb2.VectorsNeededRequest(model="m", limit=5), metadata=token_only)
        assert [j.title for j in jobs.jobs] == ["Parser"]
        results = await stub.SearchNews(
            records_pb2.SearchNewsRequest(query="parser", days=7, limit=5), metadata=meta(1))
        assert [r.url for r in results.results] == ["https://example.com/r"]
        assert await code_of(stub.UpsertNewsArticles(records_pb2.UpsertNewsArticlesRequest(
            articles=[records_pb2.NewsArticleIn(url="ftp://x", title="t")]),
            metadata=token_only)) == grpc.StatusCode.INVALID_ARGUMENT
    run_records(scenario)
