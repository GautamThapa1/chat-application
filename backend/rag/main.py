"""Entry point: the RAG service on RAG_BIND (default 127.0.0.1:50054)."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from pathlib import Path

from dotenv import load_dotenv
from google.genai import types

from backend import db_backup
from backend.llm.gemini_keys import client as gemini_client
from backend.llm.embeddings import (
    DOCUMENT_TASK_TYPE,
    QUERY_TASK_TYPE,
    embed_text,
    embedding_model,
)
from backend.rag import index as vectors
from backend.rag import documents, files, store
from backend.rag.server import create_server
from backend.rag.worker import IndexWorker

logger = logging.getLogger(__name__)


def rag_backup(objects, prefix, interval):
    """Snapshots of the RAG database, under its own names (rag.db.enc)."""
    return db_backup.DatabaseBackup(
        objects, prefix=prefix, interval=interval, name="rag.db",
        owner_name="rag-owner.json", path=lambda: store.DB_PATH,
        connect=store.get_connection)


def files_backup(objects, prefix, interval):
    """Snapshots of the kept PDFs, apart: they change far less often."""
    return db_backup.DatabaseBackup(
        objects, prefix=prefix, interval=interval, name="rag-files.db",
        owner_name="rag-files-owner.json", path=lambda: files.DB_PATH,
        connect=files.get_connection)


def _open_files():
    """The file store's backup, or None. Its failure leaves the PDFs out, never
    the service: without its snapshot it is not backed up, so the good one stays."""
    backup = db_backup.from_env(files_backup)
    if backup is not None:
        try:
            backup.restore_and_claim()
        except Exception as exc:
            logger.error("Could not restore the kept PDFs (%s); they are not backed up "
                         "until the next start.", type(exc).__name__)
            backup = None
            if not os.path.exists(files.DB_PATH):
                # An empty file left there would pass for the real one at the next
                # start in this container, and replace the good backup.
                files.DB_PATH += ".unsaved"
                if os.path.exists(files.DB_PATH):
                    os.unlink(files.DB_PATH)
    files.init_db()
    files.purge(documents.keys())
    return backup


async def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    store.DB_PATH = os.getenv("RAG_DB_PATH", store.DB_PATH)
    files.DB_PATH = os.getenv("RAG_FILES_DB_PATH", files.DB_PATH)
    from shared_common.common.log import setup_logging

    setup_logging("rag-service")
    for name in ("INTERNAL_SERVICE_TOKEN", "GEMINI_API_KEY", "QDRANT_URL"):
        if not os.getenv(name):
            raise RuntimeError(f"Set {name} before starting RagService.")
    backup = db_backup.from_env(rag_backup)
    if backup is not None:
        await asyncio.to_thread(backup.restore_and_claim)
    await asyncio.to_thread(store.init_db)
    backups = [backup, await asyncio.to_thread(_open_files)]
    host, _, port = os.getenv("RAG_BIND", "127.0.0.1:50054").rpartition(":")
    gemini = gemini_client(types.HttpOptions(timeout=20_000))
    model = embedding_model()
    index = vectors.from_env(model)
    worker = IndexWorker(index, lambda text: embed_text(
        gemini, text, task_type=DOCUMENT_TASK_TYPE, model=model), model)
    server = create_server(port=int(port), host=host or "127.0.0.1", index=index, worker=worker,
                           embed_query=lambda text: embed_text(
                               gemini, text, task_type=QUERY_TASK_TYPE, model=model))
    stopping = []

    def _on_sigterm():
        logger.info("SIGTERM received; shutting down...")
        stopping.append(asyncio.create_task(server.stop(grace=5)))

    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, _on_sigterm)
    await server.start()
    worker.start()
    for each in backups:
        if each is not None:
            each.start()
    logger.info("RagService listening on %s:%s", host, port)
    try:
        await server.wait_for_termination()
    finally:
        for task in stopping:
            await task
        await server.stop(grace=1)
        await asyncio.to_thread(worker.stop)
        for each in backups:  # Render wipes the disk: keep the last changes
            if each is not None:
                await asyncio.to_thread(each.stop)


if __name__ == "__main__":
    asyncio.run(main())
