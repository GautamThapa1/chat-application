"""One log line a minute on how the server is doing, for what a trace of a turn
cannot show: each program's memory, turns running, uploads and passages waiting.

    Health rss_mb=web:101,chat:70 active_turns=2 uploads_waiting=0 index_queue=14
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path

import grpc

from backend.generated import rag_pb2
from backend.orchestrator import documents
from backend.orchestrator.grpc_session import internal_metadata

logger = logging.getLogger(__name__)

PROC = Path("/proc")
RAG_TIMEOUT_SECONDS = 2
SHORTEST_SECONDS = 10  # it reads /proc and asks rag each time
_PROGRAMS = {"web": "backend.orchestrator.main:app", "chat": "backend.chat.main",
             "records": "backend.records.main", "rag": "backend.rag.main",
             "auth": "backend.auth.main"}
_MEMORY = re.compile(r"^RssAnon:\s+(\d+) kB", re.MULTILINE)
_sleep = asyncio.sleep


def interval() -> int:
    """Seconds between lines (HEALTH_LOG_SECONDS); 0 is off."""
    try:
        seconds = int(os.getenv("HEALTH_LOG_SECONDS", "0"))
    except ValueError:
        return 0
    return max(SHORTEST_SECONDS, seconds) if seconds > 0 else 0


def process_memory(proc: Path = Path("/proc")) -> dict[str, int]:
    """MB of its own that each of our programs holds, among those in this
    container: under Compose only the web app, on Render all of them."""
    found: dict[str, int] = {}
    for folder in proc.glob("[0-9]*"):
        try:
            arguments = (folder / "cmdline").read_bytes().decode(errors="replace").split("\0")
            name = next((n for n, program in _PROGRAMS.items() if program in arguments), None)
            memory = _MEMORY.search((folder / "status").read_text()) if name else None
        except OSError:  # it ended, or is not ours to read
            continue
        if memory:
            found[name] = found.get(name, 0) + int(memory[1])
    return {name: round(found[name] / 1024) for name in _PROGRAMS if name in found}


async def _index_queue(state) -> int | None:
    """Passages waiting for their vector; None if documents are off or rag is silent."""
    if not documents.enabled():
        return None
    try:
        return (await state.rag_stub.DocumentUsage(
            rag_pb2.DocumentUsageRequest(), metadata=internal_metadata(),
            timeout=RAG_TIMEOUT_SECONDS)).waiting_chunks
    except grpc.RpcError:
        return None


async def _look(state) -> None:
    seen = {"rss_mb": await asyncio.to_thread(process_memory, PROC),
            "active_turns": state.turn_runner.active_turns,
            "uploads_waiting": getattr(state, "uploads_waiting", 0),
            "index_queue": await _index_queue(state)}
    logger.info(
        "Health rss_mb=%s active_turns=%d uploads_waiting=%d index_queue=%s",
        ",".join(f"{name}:{mb}" for name, mb in seen["rss_mb"].items()) or "-",
        seen["active_turns"], seen["uploads_waiting"],
        "-" if seen["index_queue"] is None else seen["index_queue"], extra={"health": seen})


async def run(state, seconds: float) -> None:
    """Log the line every `seconds` until cancelled."""
    while True:
        try:
            await _look(state)
        except Exception as exc:
            logger.warning("Could not log the server's health: %s", type(exc).__name__)
        await _sleep(seconds)
