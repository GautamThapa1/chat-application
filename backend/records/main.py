"""Entry point: the records service on RECORDS_BIND (default 127.0.0.1:50052)."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from pathlib import Path

from dotenv import load_dotenv

from backend import db_backup
from backend.records import legacy_import, store
from backend.records.server import create_server

logger = logging.getLogger(__name__)


async def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    store.DB_PATH = os.getenv("RECORDS_DB_PATH", store.DB_PATH)
    from shared_common.common.log import setup_logging

    setup_logging("records-service")
    if not os.getenv("INTERNAL_SERVICE_TOKEN"):
        raise RuntimeError("Set INTERNAL_SERVICE_TOKEN before starting RecordsService.")
    # Until the orchestrator takes backups (plan 3), records backs up its own
    # file, under its own names: Render's free plan has no disk.
    backup = db_backup.from_env(lambda objects, prefix, interval: db_backup.DatabaseBackup(
        objects, prefix=prefix, interval=interval, name="records.db",
        owner_name="records-owner.json", path=lambda: store.DB_PATH,
        connect=store.get_connection))
    if backup is not None:
        await asyncio.to_thread(backup.restore_and_claim)
    await asyncio.to_thread(store.init_db)
    # Once: chat's journal entries and tracker records, ids kept (D7).
    await asyncio.to_thread(
        legacy_import.import_from_chat_db, os.getenv("RECORDS_IMPORT_FROM", ""))
    host, _, port = os.getenv("RECORDS_BIND", "127.0.0.1:50052").rpartition(":")
    server = create_server(port=int(port), host=host or "127.0.0.1")
    stopping = []

    def _on_sigterm():
        logger.info("SIGTERM received; shutting down...")
        stopping.append(asyncio.create_task(server.stop(grace=5)))

    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, _on_sigterm)
    await server.start()
    if backup is not None:
        backup.start()
    logger.info("RecordsService listening on %s:%s", host, port)
    try:
        await server.wait_for_termination()
    finally:
        for task in stopping:
            await task
        await server.stop(grace=1)
        if backup is not None:  # Render wipes the disk: keep the last changes
            await asyncio.to_thread(backup.stop)


if __name__ == "__main__":
    asyncio.run(main())
