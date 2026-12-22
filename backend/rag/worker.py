"""Embeds waiting passages and keeps Qdrant in step with rag.db, in one thread.

A vector is saved in rag.db before Qdrant is called, so a Qdrant failure never
costs an embedding twice. Logs carry counts and error types, never text."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from backend.llm.embeddings import note_embedding_text
from backend.rag import documents, files
from backend.rag.index import WrongSize

logger = logging.getLogger(__name__)

# About 45 requests and 17,000 tokens a minute, of the 100 and 30,000 the
# project's free quota allows: the web app embeds too.
EMBED_INTERVAL = 20
EMBEDS_PER_PASS = 15
RETRY_SECONDS = 60  # after a quota, network or Qdrant error
_INDEX_BATCH = 200


class IndexWorker:
    def __init__(self, index, embed: Callable[[str], list[float]], model: str, *,
                 clock: Callable[[], float] = time.time, poll_interval: float = 2) -> None:
        self._index, self._embed, self._model = index, embed, model
        self._clock, self._poll_interval = clock, poll_interval
        self._reconcile = threading.Event()
        self._reconcile.set()  # at start: Qdrant or rag.db may have been replaced
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._embed_after = self._index_after = 0.0
        self._embedding_ok = True
        self._disabled = False
        self.last_success = 0  # unix time of the last pass without an error

    def request_reconcile(self) -> None:
        self._reconcile.set()

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="index-worker", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception as exc:
                logger.warning("Indexing pass failed: %s", type(exc).__name__)
            self._stop_event.wait(self._poll_interval)

    def run_once(self) -> None:
        if self._disabled:
            return
        written = self._write_waiting()
        if self._disabled:
            return
        if self._clock() >= self._embed_after:
            self._embedding_ok = self._embed_some()
            written = self._write_waiting()
        if written and self._embedding_ok:
            self.last_success = int(self._clock())

    def reconcile(self) -> None:
        """Make Qdrant hold exactly the points rag.db says it does."""
        self._index.ensure()
        stored = self._index.point_ids()
        extra = documents.compare_points(stored, self._model)
        self._index.delete_points(extra)
        if extra:
            logger.info("Removed %d leftover points from Qdrant.", len(extra))

    def _write_waiting(self) -> bool:
        """Reconcile if asked, then write waiting vectors. False: Qdrant failed."""
        if self._clock() < self._index_after:
            return False
        try:
            if self._reconcile.is_set():
                self._reconcile.clear()
                self.reconcile()
            while not self._stop_event.is_set():
                points = documents.next_to_index(self._model, _INDEX_BATCH)
                if not points:
                    return True
                self._index.upsert(points)
                found, replaced = documents.mark_indexed([p["id"] for p in points])
                if found < len(points):
                    self._reconcile.set()  # one was deleted meanwhile
                for key in replaced:
                    files.forget(key)
                    self._index.delete_document(key)
        except WrongSize:
            self._disabled = True
            logger.error("The Qdrant collection has another vector size; indexing is off.")
            return False
        except Exception as exc:
            self._reconcile.set()
            self._index_after = self._clock() + RETRY_SECONDS
            logger.warning("Qdrant failed (%s); it will be tried again.", type(exc).__name__)
            return False
        return True

    def _embed_some(self) -> bool:
        """Embed the next few passages within the daily limits. False: Gemini failed."""
        now = self._clock()
        day = documents.quota_day(now)
        jobs = documents.next_to_embed(self._model, EMBEDS_PER_PASS, day, int(now))
        if jobs:
            self._embed_after = now + EMBED_INTERVAL
        for job in jobs:
            if self._stop_event.is_set():
                break
            try:
                vector = self._embed(note_embedding_text(job["title"], job["text"]))
            except Exception as exc:
                if getattr(exc, "code", None) == 400:  # Gemini refuses this text
                    documents.fail_chunk(job["id"], int(now) + RETRY_SECONDS, day)
                    logger.warning("Gemini refused passage %d of document %d.",
                                   job["chunk_no"], job["document_id"])
                    continue
                self._embed_after = now + RETRY_SECONDS
                logger.warning("Embedding failed (%s); it will be tried again.",
                               type(exc).__name__)
                return False
            documents.save_vector(job["id"], job["user_id"], vector, self._model, day)
        return True
