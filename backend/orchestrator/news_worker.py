"""Daily news, fetched and embedded by the web app (the only process that calls
outside APIs).

Once a day, at or after ``NEWS_RUN_AT`` in ``NEWS_TIMEZONE``, one pass claims
the local date in records (``ClaimNewsRun``: a restart or a second web app gets
``stored=false`` and does not fetch), fetches the configured feed, stores the
newest articles (``UpsertNewsArticles``, no vectors) and purges old ones. Every
pass then embeds articles records lists as needing a vector
(``NewsVectorsNeeded`` / ``UpsertNewsVector``), up to ``NEWS_MAX_EMBEDS_PER_DAY``
a day. A failed embedding ends the pass and the rest wait for the next poll; a
failed fetch is not retried the same day. Logs hold counts and exception type
names only, never article text.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, time as day_time, timezone as utc_zone
from zoneinfo import ZoneInfo

import httpx

from backend.generated import records_pb2
from backend.llm.chunking import split_text
from backend.llm.embeddings import (
    DOCUMENT_TASK_TYPE,
    embed_text,
    embedding_model,
    note_embedding_text,
)
from backend.orchestrator.grpc_session import internal_metadata
from backend.orchestrator.news_fetcher import fetch_feed

logger = logging.getLogger(__name__)

MAX_FEEDS = 3
_RPC_TIMEOUT_SECONDS = 30
_EMBED_BATCH = 20
_FEED_READ_LIMIT = 200  # read generously, then keep the newest (feeds are not always sorted)


def _int_env(name: str, default: int) -> int:
    try:
        return max(int(os.getenv(name, "") or default), 1)
    except ValueError:
        return default


class NewsWorker:
    def __init__(self, *, records_stub, embed, feeds: list[str], model: str,
                 run_at: str = "06:00", timezone: str = "UTC", retention_days: int = 14,
                 max_articles: int = 30, max_embeds: int = 60, max_text_chars: int = 4000,
                 http_client: httpx.Client | None = None, poll_interval: float = 60) -> None:
        for url in feeds:
            if not url.startswith(("http://", "https://")):
                raise ValueError("NEWS_FEEDS entries must be http or https URLs.")
        hour, minute = run_at.split(":")
        self._run_at = day_time(int(hour), int(minute))
        self._zone = ZoneInfo(timezone)
        self._records = records_stub
        self._embed = embed
        self._feeds = feeds
        self._model = model
        self._retention_days = retention_days
        self._max_articles = max_articles
        self._max_embeds = max_embeds
        self._max_text_chars = max_text_chars
        self._http = http_client
        self._poll_interval = poll_interval
        self._handled_day: str | None = None  # the local date this process claimed or lost
        self._embed_day: str | None = None
        self._embedded_today = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_success = 0  # unix time of the last pass that did not fail

    @classmethod
    def from_env(cls, gemini_client, records_stub) -> "NewsWorker | None":
        feeds = []
        for url in os.getenv("NEWS_FEEDS", "").replace(",", " ").split():
            if url.rstrip("/") not in [seen.rstrip("/") for seen in feeds]:
                feeds.append(url)  # the same feed twice is read once
        if not feeds:
            return None
        if len(feeds) > MAX_FEEDS:
            raise ValueError(f"NEWS_FEEDS lists {len(feeds)} feeds; only {MAX_FEEDS} is supported.")
        zone = os.getenv("NEWS_TIMEZONE") or os.getenv("LOG_TIMEZONE") or "UTC"
        try:
            ZoneInfo(zone)
        except Exception:
            logger.warning("NEWS_TIMEZONE is not a known zone; using UTC.")
            zone = "UTC"
        model = embedding_model()
        return cls(
            records_stub=records_stub, feeds=feeds, model=model, timezone=zone,
            embed=lambda text: embed_text(gemini_client, text, task_type=DOCUMENT_TASK_TYPE,
                                          model=model),
            run_at=os.getenv("NEWS_RUN_AT", "06:00") or "06:00",
            retention_days=_int_env("NEWS_RETENTION_DAYS", 14),
            max_articles=_int_env("NEWS_MAX_ARTICLES_PER_RUN", 30),
            max_embeds=_int_env("NEWS_MAX_EMBEDS_PER_DAY", 60),
            max_text_chars=_int_env("NEWS_MAX_TEXT_CHARS", 4000))

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="news-worker", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                busy = self.run_once()
                self.last_success = int(time.time())
            except Exception as exc:
                logger.warning("News pass failed: %s", type(exc).__name__)
                busy = False
            if not busy:
                self._stop_event.wait(self._poll_interval)

    def run_once(self, now: datetime | None = None) -> bool:
        """One pass; True if any work was done."""
        local = (now or datetime.now(utc_zone.utc)).astimezone(self._zone)
        day = local.date().isoformat()
        worked = False
        if local.time() >= self._run_at and self._handled_day != day:
            worked = self._daily_run(day)
        return self._embed_pending(day) or worked

    def _daily_run(self, day: str) -> bool:
        claim = self._records.ClaimNewsRun(
            records_pb2.ClaimNewsRunRequest(day=day), metadata=internal_metadata(),
            timeout=_RPC_TIMEOUT_SECONDS)
        self._handled_day = day  # claimed by us or by another process: not again today
        if not claim.stored:
            logger.info("News for %s is already claimed.", day)
            return False
        items = []
        client = self._http or httpx.Client()
        try:
            for number, url in enumerate(self._feeds, 1):
                try:
                    found = fetch_feed(client, url, max_items=_FEED_READ_LIMIT,
                                       max_text_chars=self._max_text_chars)
                except Exception as exc:  # fetch_feed does not raise; belt and braces
                    logger.warning("News feed %d of %d failed: %s", number, len(self._feeds),
                                   type(exc).__name__)
                    continue
                # The cap is per feed: a busy feed must not push out a quiet one.
                found.sort(key=lambda item: item.published_at, reverse=True)
                logger.info("News feed %d of %d read: %d items", number, len(self._feeds),
                            len(found))
                items.extend(found[:self._max_articles])
        finally:
            if self._http is None:
                client.close()
        if items:
            self._records.UpsertNewsArticles(
                records_pb2.UpsertNewsArticlesRequest(articles=[
                    records_pb2.NewsArticleIn(source=i.source, url=i.url, title=i.title,
                                              text=i.text, published_at=i.published_at)
                    for i in items]),
                metadata=internal_metadata(), timeout=_RPC_TIMEOUT_SECONDS)
        purged = self._records.PurgeNews(
            records_pb2.PurgeNewsRequest(older_than_days=self._retention_days),
            metadata=internal_metadata(), timeout=_RPC_TIMEOUT_SECONDS).count
        logger.info("News run for %s: %d articles stored, %d purged.", day, len(items), purged)
        return True

    def _embed_pending(self, day: str) -> bool:
        if self._embed_day != day:
            self._embed_day, self._embedded_today = day, 0
        room = self._max_embeds - self._embedded_today
        if room <= 0:
            return False
        jobs = self._records.NewsVectorsNeeded(
            records_pb2.VectorsNeededRequest(model=self._model, limit=min(_EMBED_BATCH, room)),
            metadata=internal_metadata(), timeout=_RPC_TIMEOUT_SECONDS).jobs
        for job in jobs:
            if self._stop_event.is_set():
                break
            try:
                chunk = (split_text(job.text, self._max_text_chars) or [""])[0]
                vector = self._embed(note_embedding_text(job.title, chunk))
                self._records.UpsertNewsVector(
                    records_pb2.UpsertNewsVectorRequest(
                        article_id=job.article_id, content_hash=job.content_hash,
                        model=self._model, vector=vector, chunk_no=0),
                    metadata=internal_metadata(), timeout=_RPC_TIMEOUT_SECONDS)
            except Exception as exc:
                logger.warning("Could not embed a news article (%s); it will be retried.",
                               type(exc).__name__)
                return bool(self._embedded_today)
            self._embedded_today += 1
        if jobs:
            logger.info("News embeddings today: %d of %d.", self._embedded_today,
                        self._max_embeds)
        return bool(jobs)
