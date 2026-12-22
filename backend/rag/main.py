"""Entry point: the RAG service on RAG_BIND (default 127.0.0.1:50054)."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from backend import db_backup
from backend.llm.embeddings import (
    DOCUMENT_TASK_TYPE,
    QUERY_TASK_TYPE,
    embed_text,
    embedding_model,
)
from backend.rag import index as vectors
from backend.rag import store
from backend.rag.server import create_server
from backend.rag.worker import IndexWorker

logger = logging.getLogger(__name__)


def rag_backup(objects, prefix, interval):
    """Snapshots of the RAG database, under its own names (rag.db.enc)."""
    return db_backup.DatabaseBackup(
        objects, prefix=prefix, interval=interval, name="rag.db",
        owner_name="rag-owner.json", path=lambda: store.DB_PATH,
        connect=store.get_connection)


async def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    store.DB_PATH = os.getenv("RAG_DB_PATH", store.DB_PATH)
    from shared_common.common.log import setup_logging

    setup_logging("rag-service")
    for name in ("INTERNAL_SERVICE_TOKEN", "GEMINI_API_KEY", "QDRANT_URL"):
        if not os.getenv(name):
            raise RuntimeError(f"Set {name} before starting RagService.")
    backup = db_backup.from_env(rag_backup)
    if backup is not None:
        await asyncio.to_thread(backup.restore_and_claim)
    await asyncio.to_thread(store.init_db)
    host, _, port = os.getenv("RAG_BIND", "127.0.0.1:50054").rpartition(":")
    gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                          http_options=types.HttpOptions(timeout=20_000))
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
    if backup is not None:
        backup.start()
    logger.info("RagService listening on %s:%s", host, port)
    try:
        await server.wait_for_termination()
    finally:
        for task in stopping:
            await task
        await server.stop(grace=1)
        await asyncio.to_thread(worker.stop)
        if backup is not None:  # Render wipes the disk: keep the last changes
            await asyncio.to_thread(backup.stop)


if __name__ == "__main__":
    asyncio.run(main())
