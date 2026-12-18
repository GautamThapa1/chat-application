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


# ---- ListNews: what the sidebar's News tab shows --------------------------------
def test_latest_takes_the_newest_of_each_source_in_turn(records_db):
    news.upsert_articles(
        [article(f"https://example.com/d{i}", f"D{i}", source="Dev", published_at=NOW - i * 60)
         for i in range(5)]
        + [article("https://example.com/r1", "R1", source="Rel", published_at=NOW - 20 * DAY),
           article("https://example.com/r2", "R2", source="Rel", published_at=NOW - 30 * DAY)])
    found = news.search_articles("latest news", None, "", 5, 7, latest=True)
    # Newest first within a source, sources taking turns, however old the quiet one is.
    assert [a["title"] for a in found] == ["D0", "R1", "D1", "R2", "D2"]
    assert news.search_articles("zzz", None, "", 2, 1, latest=True)[1]["title"] == "R1"


def test_search_news_rpc_takes_latest(run_records):
    async def scenario(stub, meta):
        news.upsert_articles([article("https://example.com/a", "A", text="docs only")])
        ask = records_pb2.SearchNewsRequest(query="zzz", limit=5, days=7, latest=True)
        assert [r.title for r in (await stub.SearchNews(ask, metadata=meta(1))).results] == ["A"]
    run_records(scenario)


def test_list_articles_newest_first_and_paged(records_db):
    news.upsert_articles([
        article("https://example.com/old", "Old", published_at=NOW - 5 * DAY),
        article("https://example.com/new", "New", published_at=NOW - 1 * DAY),
        article("https://example.com/unknown", "Unknown", published_at=0),
    ])
    everything = news.list_articles(20, 0)
    # An article with no date sorts by when it was fetched (now): newest.
    assert [a["title"] for a in everything["articles"]] == ["Unknown", "New", "Old"]
    assert everything["total"] == 3
    first, second = news.list_articles(2, 0), news.list_articles(2, 2)
    assert [len(first["articles"]), len(second["articles"])] == [2, 1]
    assert first["total"] == second["total"] == 3
    assert len(news.list_articles(500, 0)["articles"]) == 3  # clamped, not an error
    assert news.list_articles(20, 50)["articles"] == []
    assert set(everything["articles"][0]) == {
        "id", "source", "url", "title", "text", "published_at", "has_vector"}


def test_list_articles_counts_only_current_vectors_as_indexed(records_db):
    news.upsert_articles([article("https://example.com/a", "A"),
                          article("https://example.com/b", "B"),
                          article("https://example.com/c", "C")])
    for job in news.vectors_needed("m", 10):
        if job["title"] != "C":
            assert news.upsert_vector(job["article_id"], job["content_hash"], "m", [1.0])
    listed = news.list_articles(20, 0)
    assert listed["indexed"] == 2
    assert {a["title"]: a["has_vector"] for a in listed["articles"]} == {
        "A": True, "B": True, "C": False}
    news.upsert_articles([article("https://example.com/a", "A", text="Rewritten")])
    listed = news.list_articles(20, 0)
    assert listed["indexed"] == 1
    assert {a["title"]: a["has_vector"] for a in listed["articles"]}["A"] is False


def test_list_articles_reports_the_last_run_day(records_db):
    assert news.list_articles(20, 0)["last_run_day"] == ""
    news.claim_run("2026-12-17")
    news.claim_run("2026-12-18")
    assert news.list_articles(20, 0)["last_run_day"] == "2026-12-18"


def test_list_articles_can_be_narrowed_to_one_source(records_db):
    news.upsert_articles([
        article("https://example.com/a", "A", source="DEV Community", published_at=NOW - DAY),
        article("https://example.com/b", "B", source="DEV Community", published_at=NOW),
        article("https://example.com/c", "C", source="Release notes from fastapi"),
    ])
    counts = [{"name": "DEV Community", "count": 2},
              {"name": "Release notes from fastapi", "count": 1}]
    everything = news.list_articles(20, 0)
    assert everything["total"] == 3 and everything["sources"] == counts
    one = news.list_articles(1, 1, "DEV Community")
    assert [a["title"] for a in one["articles"]] == ["A"]  # paged within the source
    assert one["total"] == 2 and one["sources"] == counts  # every source stays listed
    gone = news.list_articles(20, 0, "Nothing")
    assert gone["articles"] == [] and gone["total"] == 0 and gone["sources"] == counts


def test_list_news_rpc_takes_a_source(run_records):
    async def scenario(stub, meta):
        news.upsert_articles([article("https://example.com/a", "A", source="One"),
                              article("https://example.com/b", "B", source="Two")])
        listed = await stub.ListNews(
            records_pb2.NewsRequest(limit=5, source="Two"), metadata=meta(1))
        assert [a.title for a in listed.articles] == ["B"] and listed.total == 1
        assert [(c.name, c.count) for c in listed.sources] == [("One", 1), ("Two", 1)]
    run_records(scenario)


def test_list_news_rpc_needs_a_user_and_is_not_token_only(run_records):
    assert "/records.RecordsService/ListNews" not in server.TOKEN_ONLY_METHODS

    async def scenario(stub, meta):
        assert await code_of(stub.ListNews(records_pb2.NewsRequest(limit=5))) \
            == grpc.StatusCode.UNAUTHENTICATED
        assert await code_of(stub.ListNews(records_pb2.NewsRequest(limit=5), metadata=meta(1)[:1])) \
            == grpc.StatusCode.UNAUTHENTICATED  # the token alone is not a user
        news.upsert_articles([article()])
        listed = await stub.ListNews(records_pb2.NewsRequest(limit=5), metadata=meta(1))
        assert [a.title for a in listed.articles] == ["Release 1.0"]
        assert listed.total == 1 and listed.indexed == 0 and listed.last_run_day == ""
    run_records(scenario)
