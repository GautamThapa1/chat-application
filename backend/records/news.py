"""Shared news articles: public text fetched by the web app's news worker.

The one deliberate exception to "scope every query by user_id": these rows hold
public articles shared by all users. Only token-only RPCs write them and the
model's tool only reads. Writes are natural-key upserts (the URL, the content
hash), not idempotency keys, because the worker has no user. Vectors come from
the caller (records calls no outside API).
"""

from __future__ import annotations

import re
import time
from urllib.parse import urlsplit

from backend.records import search, store

MAX_URL_CHARS = 2000
MAX_TITLE_CHARS = 300
MAX_SOURCE_CHARS = 200
MAX_TEXT_CHARS = 20_000
RESULT_TEXT_CHARS = 2000
MAX_RESULTS = 10
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_SECONDS_PER_DAY = 24 * 3600


def create_tables(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS news_articles (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            source       TEXT NOT NULL,
            url          TEXT NOT NULL UNIQUE,
            title        TEXT NOT NULL,
            text         TEXT NOT NULL,
            published_at INTEGER NOT NULL DEFAULT 0,
            fetched_at   INTEGER NOT NULL,
            content_hash TEXT NOT NULL
        )
    """)
    # chunk_no: news stores chunk 0 only; many chunks per item need no rebuild later.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS news_vectors (
            article_id   INTEGER NOT NULL REFERENCES news_articles(id) ON DELETE CASCADE,
            chunk_no     INTEGER NOT NULL DEFAULT 0,
            model        TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            vector       BLOB NOT NULL,
            PRIMARY KEY (article_id, chunk_no)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS news_runs (
            day        TEXT PRIMARY KEY,
            claimed_at INTEGER NOT NULL
        )
    """)


def content_hash(title: str, text: str) -> str:
    return search.content_hash(title, text)


def _clean(raw: dict) -> dict:
    url = (raw.get("url") or "").strip()
    parts = urlsplit(url)
    if (not url or len(url) > MAX_URL_CHARS or parts.scheme not in ("http", "https")
            or not parts.netloc):
        raise store.InvalidInput("An article needs an http or https link.")
    title = " ".join((raw.get("title") or "").split())[:MAX_TITLE_CHARS]
    if not title:
        raise store.InvalidInput("An article needs a title.")
    return {"source": " ".join((raw.get("source") or "").split())[:MAX_SOURCE_CHARS],
            "url": url, "title": title,
            "text": (raw.get("text") or "").strip()[:MAX_TEXT_CHARS],
            "published_at": max(int(raw.get("published_at") or 0), 0)}


def upsert_articles(articles: list[dict]) -> int:
    """Store articles by URL; returns how many rows were new or changed. A row
    whose title or text changed loses its vectors (they would describe old text)."""
    cleaned = [_clean(raw) for raw in articles]
    now = int(time.time())

    def work(conn):
        changed = 0
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            for a in cleaned:
                digest = content_hash(a["title"], a["text"])
                row = conn.execute(
                    """SELECT id, source, title, text, published_at, content_hash
                         FROM news_articles WHERE url = ?""", (a["url"],)).fetchone()
                if row is None:
                    conn.execute(
                        """INSERT INTO news_articles (source, url, title, text, published_at,
                                                      fetched_at, content_hash)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (a["source"], a["url"], a["title"], a["text"], a["published_at"],
                         now, digest))
                    changed += 1
                    continue
                if (row["source"], row["published_at"], row["content_hash"]) == (
                        a["source"], a["published_at"], digest):
                    continue
                conn.execute(
                    """UPDATE news_articles SET source = ?, title = ?, text = ?,
                              published_at = ?, content_hash = ? WHERE id = ?""",
                    (a["source"], a["title"], a["text"], a["published_at"], digest, row["id"]))
                if row["content_hash"] != digest:
                    conn.execute("DELETE FROM news_vectors WHERE article_id = ?", (row["id"],))
                changed += 1
        return changed

    return store.read(work)


def vectors_needed(model: str, limit: int = 20) -> list[dict]:
    """Articles whose vector for `model` is missing or older than their text, newest first."""
    def work(conn):
        rows = conn.execute(
            """SELECT a.id, a.title, a.text, a.content_hash
                 FROM news_articles AS a
            LEFT JOIN news_vectors AS v
                   ON v.article_id = a.id AND v.chunk_no = 0
                  AND v.model = ? AND v.content_hash = a.content_hash
                WHERE v.article_id IS NULL
             ORDER BY a.id DESC LIMIT ?""", (model, limit)).fetchall()
        return [{"article_id": r["id"], "title": r["title"], "text": r["text"],
                 "content_hash": r["content_hash"]} for r in rows]

    return store.read(work)


def upsert_vector(article_id: int, content_hash: str, model: str, vector: list[float],
                  chunk_no: int = 0) -> bool:
    """Store a vector; False if the article is gone or changed since `content_hash`."""
    clean = search.clean_vector(vector)

    def work(conn):
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT content_hash FROM news_articles WHERE id = ?",
                               (article_id,)).fetchone()
            if row is None or row["content_hash"] != content_hash:
                return False
            conn.execute(
                """INSERT INTO news_vectors (article_id, chunk_no, model, content_hash, vector)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(article_id, chunk_no) DO UPDATE SET model = excluded.model,
                       content_hash = excluded.content_hash, vector = excluded.vector""",
                (article_id, chunk_no, model, content_hash, search.pack(clean)))
            return True

    return store.read(work)


def search_articles(query: str, vector: list[float] | None, model: str, limit: int,
                    days: int, latest: bool = False) -> list[dict]:
    """Articles from the last `days` days, best first, each once (its best chunk).

    With `latest`, the newest stored ones instead, whatever their age, the
    sources taking turns so a busy feed does not bury a quiet one.

    Meaning (a current vector of the same model and size) and words are blended
    like the journal's; with no usable vector, words alone decide.
    """
    limit = min(max(limit or MAX_RESULTS, 1), MAX_RESULTS)
    days = min(max(days or 7, 1), 365)
    cutoff = int(time.time()) - days * _SECONDS_PER_DAY
    query_vector = search.clean_vector(vector) if vector else None
    if latest:
        return _latest(limit)

    def work(conn):
        rows = conn.execute(
            """SELECT * FROM news_articles
                WHERE CASE WHEN published_at > 0 THEN published_at ELSE fetched_at END >= ?
             ORDER BY CASE WHEN published_at > 0 THEN published_at ELSE fetched_at END DESC,
                      id DESC""", (cutoff,)).fetchall()
        stored = []
        if query_vector and model:
            stored = conn.execute(
                """SELECT v.article_id, v.chunk_no, v.content_hash, v.vector
                     FROM news_vectors AS v JOIN news_articles AS a ON a.id = v.article_id
                    WHERE v.model = ? AND length(v.vector) = ?""",
                (model, 4 * len(query_vector))).fetchall()
        return rows, stored

    rows, stored = store.read(work)
    hashes = {row["id"]: row["content_hash"] for row in rows}
    current = [v for v in stored if v["content_hash"] == hashes.get(v["article_id"])]
    best: dict[int, tuple[float, int]] = {}
    if current:
        scores = search.cosine_similarities(query_vector, [v["vector"] for v in current])
        for v, similarity in zip(current, scores):
            if v["article_id"] not in best or similarity > best[v["article_id"]][0]:
                best[v["article_id"]] = (similarity, v["chunk_no"])
    ranked = []
    for row in rows:  # newest first, which breaks ties
        similarity, chunk_no = best.get(row["id"], (None, 0))
        word = search.keyword_score(query, row["title"], row["text"])
        if not search.is_relevant(similarity, word):
            continue
        meaning = (similarity + 1) / 2 if similarity is not None else 0
        score = 0.7 * meaning + 0.3 * word if similarity is not None else word
        ranked.append((score, _result(row, score, chunk_no)))
    ranked.sort(key=lambda pair: -pair[0])  # stable: equal scores stay newest first
    return [result for _, result in ranked[:limit]]


def _result(row, score: float = 0.0, chunk_no: int = 0) -> dict:
    return {"article_id": row["id"], "source": row["source"], "url": row["url"],
            "title": row["title"], "text": row["text"][:RESULT_TEXT_CHARS],
            "published_at": row["published_at"], "score": score, "chunk_no": chunk_no}


def _latest(limit: int) -> list[dict]:
    rows = store.read(lambda conn: conn.execute(
        """SELECT * FROM (
               SELECT *, CASE WHEN published_at > 0 THEN published_at ELSE fetched_at END AS at,
                      ROW_NUMBER() OVER (
                          PARTITION BY source
                          ORDER BY CASE WHEN published_at > 0 THEN published_at
                                        ELSE fetched_at END DESC, id DESC) AS turn
                 FROM news_articles)
         ORDER BY turn, at DESC, id DESC LIMIT ?""", (limit,)).fetchall())
    return [_result(row) for row in rows]


def list_articles(limit: int, offset: int, source: str = "") -> dict:
    """The newest stored articles, a page of them, from one `source` or from all.
    `total` counts that choice; `sources` (each with its count), how many are
    indexed (have a vector made from their current text) and the last claimed
    run day cover the whole store."""
    limit = min(max(limit or 20, 1), 100)
    offset = max(offset, 0)

    def work(conn):
        current = """EXISTS (SELECT 1 FROM news_vectors AS v
                              WHERE v.article_id = a.id AND v.content_hash = a.content_hash)"""
        rows = conn.execute(
            f"""SELECT a.id, a.source, a.url, a.title, a.text, a.published_at,
                       {current} AS has_vector
                  FROM news_articles AS a
                 WHERE ? = '' OR a.source = ?
              ORDER BY CASE WHEN a.published_at > 0 THEN a.published_at ELSE a.fetched_at END DESC,
                       a.id DESC
                 LIMIT ? OFFSET ?""", (source, source, limit, offset)).fetchall()
        indexed = conn.execute(
            f"SELECT COALESCE(SUM({current}), 0) FROM news_articles AS a").fetchone()[0]
        sources = [{"name": name, "count": count} for name, count in conn.execute(
            "SELECT source, COUNT(*) FROM news_articles GROUP BY source ORDER BY source")]
        total = sum(s["count"] for s in sources if not source or s["name"] == source)
        last = conn.execute("SELECT MAX(day) FROM news_runs").fetchone()[0]
        return {"articles": [{**dict(row), "has_vector": bool(row["has_vector"])}
                             for row in rows],
                "total": total, "sources": sources, "indexed": indexed, "last_run_day": last or ""}

    return store.read(work)


def claim_run(day: str) -> bool:
    """True only for the first caller of this `day` (YYYY-MM-DD)."""
    if not _DAY.fullmatch(day or ""):
        raise store.InvalidInput("The day must look like 2026-12-18.")

    def work(conn):
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return conn.execute(
                "INSERT OR IGNORE INTO news_runs (day, claimed_at) VALUES (?, ?)",
                (day, int(time.time()))).rowcount == 1

    return store.read(work)


def purge(older_than_days: int) -> int:
    """Delete articles fetched more than `older_than_days` ago (their vectors
    cascade) and old run claims; returns the articles removed."""
    cutoff = int(time.time()) - max(older_than_days, 1) * _SECONDS_PER_DAY

    def work(conn):
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM news_runs WHERE claimed_at < ?", (cutoff,))
            return conn.execute("DELETE FROM news_articles WHERE fetched_at < ?",
                                (cutoff,)).rowcount

    return store.read(work)
