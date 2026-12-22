"""Embeddings for search, made by the orchestrator (plan 3): the only process
that calls Gemini.

Each pass claims note and memory jobs from records (``ClaimEmbeddingJobs``, leased
so two workers never embed the same item), embeds them, and stores each vector
as the item's own user (``StoreEmbedding``, which refuses a vector for changed
text). A failure goes back to records' retry schedule (``FailEmbedding``, with the
exception's type name only). When there are none, journal entries that records
lists as needing a vector are embedded and stored in records.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Callable

from backend.generated import records_pb2
from backend.llm.embeddings import (
    DOCUMENT_TASK_TYPE,
    embed_text,
    embedding_model,
    note_content_hash,
    note_embedding_text,
)
from backend.orchestrator.grpc_session import internal_metadata

logger = logging.getLogger(__name__)

_RPC_TIMEOUT_SECONDS = 30


class EmbeddingWorker:
    def __init__(self, *, records_stub, embed: Callable[[str], list[float]],
                 model: str | None = None, batch_size: int = 20,
                 poll_interval: float = 5) -> None:
        self._records = records_stub
        self._embed = embed
        self._model = model or embedding_model()
        self._batch_size = batch_size
        self._poll_interval = poll_interval
        self._lease_owner = uuid.uuid4().hex
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_success = 0  # unix time of the last pass that did not fail

    @classmethod
    def from_gemini(cls, client, *, records_stub) -> "EmbeddingWorker":
        model = embedding_model()
        return cls(records_stub=records_stub, model=model,
                   embed=lambda text: embed_text(client, text, task_type=DOCUMENT_TASK_TYPE,
                                                 model=model))

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="embedding-worker",
                                            daemon=True)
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
                logger.warning("Embedding pass failed: %s", type(exc).__name__)
                busy = False
            if not busy:
                self._stop_event.wait(self._poll_interval)

    def run_once(self) -> bool:
        """One pass; True if any job was found."""
        token_only = internal_metadata()
        jobs = self._records.ClaimEmbeddingJobs(
            records_pb2.ClaimEmbeddingJobsRequest(limit=self._batch_size,
                                                  lease_owner=self._lease_owner),
            metadata=token_only, timeout=_RPC_TIMEOUT_SECONDS).jobs
        if not jobs:
            return self._index_journal()
        for job in jobs:
            if self._stop_event.is_set():
                break
            try:
                vector = self._embed(note_embedding_text(job.title, job.content))
                stored = self._records.StoreEmbedding(
                    records_pb2.StoreEmbeddingRequest(
                        kind=job.kind, item_id=job.item_id, vector=vector, model=self._model,
                        content_hash=note_content_hash(job.title, job.content)),
                    metadata=internal_metadata(job.user_id), timeout=_RPC_TIMEOUT_SECONDS)
                if not stored.stored:
                    logger.info("Skipped stale embedding result for %s %s.",
                                job.kind, job.item_id)
            except Exception as exc:
                logger.warning("Could not index %s %s (%s); it will be retried.",
                               job.kind, job.item_id, type(exc).__name__)
                try:
                    self._records.FailEmbedding(
                        records_pb2.FailEmbeddingRequest(item_id=job.item_id,
                                                         error=type(exc).__name__),
                        metadata=token_only, timeout=_RPC_TIMEOUT_SECONDS)
                except Exception as fail_exc:
                    logger.warning("Could not record the failure: %s",
                                   type(fail_exc).__name__)
        return True

    def _index_journal(self) -> bool:
        """Embed journal entries records has no current vector for (records
        calls no outside API). True if any job was found."""
        try:
            jobs = self._records.JournalVectorsNeeded(
                records_pb2.VectorsNeededRequest(model=self._model, limit=self._batch_size),
                metadata=internal_metadata(), timeout=_RPC_TIMEOUT_SECONDS).jobs
        except Exception as exc:
            logger.info("Records is not reachable for journal indexing: %s",
                        type(exc).__name__)
            return False
        for job in jobs:
            if self._stop_event.is_set():
                break
            try:
                vector = self._embed(note_embedding_text(job.title, job.content))
                self._records.UpsertJournalVector(
                    records_pb2.UpsertJournalVectorRequest(
                        entry_id=job.entry_id, content_hash=job.content_hash,
                        model=self._model, vector=vector),
                    metadata=internal_metadata(job.user_id), timeout=_RPC_TIMEOUT_SECONDS)
            except Exception as exc:
                logger.warning("Could not index journal entry %s (%s); it will be retried.",
                               job.entry_id, type(exc).__name__)
                return False
        return bool(jobs)
