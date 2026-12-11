"""Entry point: start the auth service (AuthService on AUTH_BIND, default :50053)."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from pathlib import Path

from dotenv import load_dotenv

from backend import db_backup
from backend.auth import legacy_import, store
from backend.auth.server import create_server

logger = logging.getLogger(__name__)


def auth_backup(objects, *, prefix: str = "",
                interval: float = db_backup.DEFAULT_INTERVAL_SECONDS):
    """Snapshots of the auth database, under its own names (auth.db.enc)."""
    return db_backup.DatabaseBackup(
        objects, prefix=prefix, interval=interval,
        name="auth.db", owner_name="auth-owner.json",
        path=lambda: store.DB_PATH, connect=store.get_connection,
    )


def _bind() -> tuple[str, int]:
    host, _, port = os.getenv("AUTH_BIND", "127.0.0.1:50053").rpartition(":")
    return host or "127.0.0.1", int(port)


async def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    store.DB_PATH = os.getenv("AUTH_DB_PATH", store.DB_PATH)
    from shared_common.common.log import setup_logging

    setup_logging("auth-service")
    if not os.getenv("INTERNAL_SERVICE_TOKEN"):
        raise RuntimeError("Set INTERNAL_SERVICE_TOKEN before starting AuthService.")
    backup = db_backup.from_env(auth_backup)
    if backup is not None:
        await asyncio.to_thread(backup.restore_and_claim)
    await asyncio.to_thread(store.init_db)
    # First start after chat stopped signing users in: copy its users (once,
    # only while this database has none; chat's file is only read).
    imported = await asyncio.to_thread(
        legacy_import.import_from_chat_db, os.getenv("AUTH_IMPORT_FROM", ""))

    host, port = _bind()
    server = create_server(port=port, host=host)
    loop = asyncio.get_running_loop()
    stopping = []

    def _on_sigterm():
        logger.info("SIGTERM received; shutting down...")
        stopping.append(asyncio.create_task(server.stop(grace=5)))

    loop.add_signal_handler(signal.SIGTERM, _on_sigterm)
    await server.start()
    if backup is not None:
        backup.start()
    logger.info("AuthService listening on %s:%d backup=%s imported_users=%d", host, port,
                "on" if backup is not None else "off", imported)
    try:
        await server.wait_for_termination()
    finally:
        for task in stopping:
            await task
        await server.stop(grace=1)
        if backup is not None:
            await asyncio.to_thread(backup.stop)


if __name__ == "__main__":
    asyncio.run(main())
