"""Entry point: start the gRPC server."""

import asyncio
import logging
import os
import signal
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from backend.service import db, db_backup
from backend.service.chat_service import TURN_TIMEOUT_SECONDS, create_server
from backend.service.db import init_db
from backend.service.embedding_worker import EmbeddingWorker
from backend.service.task_reminder_worker import TaskReminderWorker


REQUEST_TIMEOUT_MS = 60_000  # per attempt; the SDK retries only 503, stream_model_call a timeout
REQUEST_ATTEMPTS = 2


def build_http_options() -> types.HttpOptions:
    """Time limit and retry rules for the chat service's Gemini requests."""
    retry_options = types.HttpRetryOptions(
        attempts=REQUEST_ATTEMPTS,
        initial_delay=1,
        max_delay=5,
        http_status_codes=[503],
    )
    # Without this header the SDK asks the server to end every request after
    # the network timeout, which would cut off long replies.
    return types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=retry_options,
        headers={"X-Server-Timeout": str(TURN_TIMEOUT_SECONDS)},
    )


def apply_env_settings() -> None:
    """Load .env, including settings that modules read when imported."""
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    db.DB_PATH = os.getenv("DB_PATH", db.DB_PATH)


# Must exceed the 40 stream slots so stuck tool threads cannot starve logins and session checks.
DB_EXECUTOR_THREADS = 64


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

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY before starting ChatService.")
    with genai.Client(
        api_key=api_key, http_options=build_http_options()
    ) as gemini_client:
        server = create_server(
            port=50051,
            gemini_client=gemini_client,
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        )
        # Hosting platforms stop containers with SIGTERM: shut down cleanly so
        # the workers stop and the final database backup runs. Installed
        # before start() so an early SIGTERM is not lost.
        stopping = []

        def _on_sigterm():
            logging.info("SIGTERM received; shutting down...")
            stopping.append(asyncio.create_task(server.stop(grace=5)))

        loop.add_signal_handler(signal.SIGTERM, _on_sigterm)
        await server.start()
        embedding_worker = EmbeddingWorker()
        task_reminder_worker = TaskReminderWorker()
        embedding_worker.start()
        task_reminder_worker.start()
        if backup is not None:
            backup.start()
        logging.info("ChatService listening on :50051")

        try:
            await server.wait_for_termination()
        except (KeyboardInterrupt, asyncio.CancelledError):
            logging.info("Shutting down...")
            raise  # after the cleanup below
        finally:
            for task in stopping:
                await task
            await server.stop(grace=1)
            await asyncio.to_thread(task_reminder_worker.stop)
            await asyncio.to_thread(embedding_worker.stop)
            if backup is not None:
                # final snapshot after all writers stopped
                await asyncio.to_thread(backup.stop)
            logging.info("ChatService stopped.")


if __name__ == "__main__":
    asyncio.run(main())
