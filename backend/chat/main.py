"""Entry point: start the gRPC server."""

import asyncio
import logging
import os
import signal
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from backend.chat import db, db_backup
from backend.chat.chat_service import create_server
from backend.chat.db import init_db
from backend.chat.embedding_worker import EmbeddingWorker
from backend.chat.task_reminder_worker import TaskReminderWorker

logger = logging.getLogger(__name__)

def apply_env_settings() -> None:
    """Load .env, including settings that modules read when imported."""
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    db.DB_PATH = os.getenv("DB_PATH", db.DB_PATH)


def startup_summary() -> str:
    """The settings this service runs with, for its startup line.

    Names, models and on/off only: a secret is never printed, only whether
    the feature it enables is on."""
    from backend.llm.embeddings import embedding_model

    def on(name: str) -> str:
        return "on" if os.getenv(name) else "off"

    return (
        f"model={os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite')} "
        f"embeddings={embedding_model()} "
        f"max_input_tokens={os.getenv('GEMINI_MAX_INPUT_TOKENS', '24000')} "
        f"backup={on('BACKUP_S3_BUCKET')} web_search={on('TAVILY_API_KEY')} "
        f"push={on('VAPID_PRIVATE_KEY')} log_format={os.getenv('LOG_FORMAT', 'text')}"
    )


# Must exceed the orchestrator's 40 turns, whose data calls run here, so stuck
# tool calls cannot starve the other RPCs.
DB_EXECUTOR_THREADS = 64
# Login used to purge expired confirmations, old retry records and stale files;
# login lives in the auth service now, so chat purges on a timer instead.
PURGE_INTERVAL_SECONDS = 3600


async def _purge_hourly() -> None:
    while True:
        await asyncio.sleep(PURGE_INTERVAL_SECONDS)
        try:
            await asyncio.to_thread(db.purge_expired)
        except Exception:
            logger.exception("Purge failed; will retry.")


async def main() -> None:
    apply_env_settings()
    from shared_common.common.log import setup_logging

    setup_logging("chat-service")
    loop = asyncio.get_running_loop()
    loop.set_default_executor(
        ThreadPoolExecutor(max_workers=DB_EXECUTOR_THREADS)
    )
    # Optional: restore/keep the DB in object storage (hosts without a disk).
    backup = db_backup.from_env()
    if backup is not None:
        await asyncio.to_thread(backup.restore_and_claim)
    await asyncio.to_thread(init_db)

    # Turns run in the orchestrator (plan 3): chat makes no model calls.
    server = create_server(port=50051)
    # Hosting platforms stop containers with SIGTERM: shut down cleanly so
    # the workers stop and the final database backup runs. Installed
    # before start() so an early SIGTERM is not lost.
    stopping = []

    def _on_sigterm():
        logger.info("SIGTERM received; shutting down...")
        stopping.append(asyncio.create_task(server.stop(grace=5)))

    loop.add_signal_handler(signal.SIGTERM, _on_sigterm)
    await server.start()
    embedding_worker = EmbeddingWorker()
    task_reminder_worker = TaskReminderWorker()
    embedding_worker.start()
    task_reminder_worker.start()
    if backup is not None:
        backup.start()
    purge = asyncio.create_task(_purge_hourly())
    logger.info("ChatService listening on :50051 %s", startup_summary())

    try:
        await server.wait_for_termination()
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("Shutting down...")
        raise  # after the cleanup below
    finally:
        purge.cancel()
        for task in stopping:
            await task
        await server.stop(grace=1)
        await asyncio.to_thread(task_reminder_worker.stop)
        await asyncio.to_thread(embedding_worker.stop)
        if backup is not None:
            # final snapshot after all writers stopped
            await asyncio.to_thread(backup.stop)
        logger.info("ChatService stopped.")


if __name__ == "__main__":
    asyncio.run(main())
