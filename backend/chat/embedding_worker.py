"""Background generation and reconciliation of note and memory embeddings."""

import logging
import os
import threading
import uuid

from google import genai
from google.genai import types

from backend.llm.embeddings import (
    DOCUMENT_TASK_TYPE,
    embedding_model,
    embed_text,
    note_content_hash,
    note_embedding_text,
)
from backend.chat import records_client, text_items
from backend.llm import ports

logger = logging.getLogger(__name__)


class EmbeddingWorker:
    def __init__(self, *, batch_size: int = 20, poll_interval: float = 5):
        self._batch_size = batch_size
        self._poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lease_owner = uuid.uuid4().hex

    def start(self) -> None:
        if self._thread is not None:
            return
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.warning(
                "Embedding worker is disabled; set GEMINI_API_KEY to index notes and memories."
            )
            return
        self._thread = threading.Thread(
            target=self._run,
            args=(api_key,),
            name="embedding-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _run(self, api_key: str) -> None:
        try:
            options = types.HttpOptions(timeout=60_000)  # milliseconds
            with genai.Client(api_key=api_key, http_options=options) as client:
                self._process_jobs(client)
        except Exception:
            logger.exception("Embedding worker stopped unexpectedly.")

    def _process_jobs(self, client) -> None:
        while not self._stop_event.is_set():
            item_jobs = text_items.get_pending(
                self._batch_size, lease_owner=self._lease_owner
            )
            if not item_jobs:
                if not self._index_journal(client):
                    self._stop_event.wait(self._poll_interval)
                continue
            for job in item_jobs:
                if self._stop_event.is_set():
                    break
                model = embedding_model()
                content_hash = note_content_hash(job["title"], job["content"])
                try:
                    vector = embed_text(
                        client,
                        note_embedding_text(job["title"], job["content"]),
                        task_type=DOCUMENT_TASK_TYPE,
                        model=model,
                    )
                    indexed = text_items.upsert_embedding(
                        text_items.KINDS[job["kind"]],
                        job["user_id"],
                        job["id"],
                        vector,
                        model,
                        content_hash,
                    )
                    if not indexed:
                        logger.info(
                            "Skipped stale embedding result for %s %s.",
                            job["kind"],
                            job["id"],
                        )
                except Exception as exc:
                    text_items.record_failure(job["id"], str(exc))
                    logger.warning(
                        "Could not index %s %s; it will be retried.",
                        job["kind"],
                        job["id"],
                        exc_info=True,
                    )


    def _index_journal(self, client) -> bool:
        """Embed journal entries records has no current vector for (records
        calls no outside API). True if any job was found."""
        model = embedding_model()
        try:
            jobs = records_client.client().journal_vectors_needed(model, self._batch_size)
        except ports.RecordsUnavailable:
            # Expected while records starts (chat starts first); asked again later.
            logger.info("Records is not reachable yet; journal indexing waits.")
            return False
        except Exception:
            logger.warning("Could not ask records for journal entries to index.", exc_info=True)
            return False
        for job in jobs:
            if self._stop_event.is_set():
                break
            try:
                vector = embed_text(
                    client, note_embedding_text(job["title"], job["content"]),
                    task_type=DOCUMENT_TASK_TYPE, model=model)
                records_client.client().journal_upsert_vector(
                    job["user_id"], job["entry_id"], job["content_hash"], model, vector)
            except Exception:
                logger.warning("Could not index journal entry %s; it will be retried.",
                               job["entry_id"], exc_info=True)
                self._stop_event.wait(self._poll_interval)
                return False
        return bool(jobs)


NoteEmbeddingWorker = EmbeddingWorker
