"""The book question node: books finished in a period, listed by code.

No model call: the router's period picks the books (records lists them,
newest first) and the reply is fixed text. Books are offered only while
records lists them (RECORDS_BOOKS_ENABLED, read by records alone).
"""

from __future__ import annotations

import asyncio
import threading
import logging
import time
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from backend.llm import ports
from backend.llm.graph.nodes import app_context_from
from backend.llm.graph.state import AgentState
from backend.llm.journal_dates import describe_range, format_day, period_range
from backend.llm.journal_tools import today_for

logger = logging.getLogger(__name__)

BAD_PERIOD = "I couldn't tell which dates you mean. Please give a period or dates."
UNAVAILABLE = "I couldn't read your books right now. Please try again."
_CACHE_SECONDS = 60
_cache: dict[int, tuple[float, bool]] = {}
_lock = threading.Lock()


def books_on(user_id: int) -> bool:
    """Whether records offers books now (asked at most once a minute per user)."""
    now = time.monotonic()
    with _lock:
        hit = _cache.get(user_id)
    if hit and now - hit[0] < _CACHE_SECONDS:
        return hit[1]
    try:
        enabled = bool(ports.records().books_enabled(user_id))
    except Exception as exc:
        # Shown as "books off"; the type tells a missing turn identity apart.
        logger.info("Could not ask whether books are on: %s", type(exc).__name__)
        enabled = False
    with _lock:
        _cache[user_id] = (now, enabled)
    return enabled


def _stars(rating: int) -> str:
    """A space and ★★★★☆ for a rating of 1 to 5, as the cards show it; nothing for 0."""
    return f" {'★' * rating}{'☆' * (5 - rating)}" if rating else ""


def reply_for(found: list[dict], start: date | None, end: date | None) -> str:
    when = describe_range(start, end)
    if not found:
        return f"No books finished in {when}."
    lines = [f"📚 {len(found)} book{'s' if len(found) != 1 else ''} finished in {when}:"]
    for book in found:
        by = f" by {book['author']}" if book["author"] else ""
        lines.append(f"- *{book['title']}*{by} "
                     f"({format_day(date.fromisoformat(book['finished_on']))})"
                     f"{_stars(int(book.get('rating') or 0))}")
    return "\n".join(lines)


def answer(user_id: int, query: dict) -> str:
    try:
        start, end = period_range(str(query.get("period") or ""), today_for(user_id),
                                  str(query.get("start") or ""), str(query.get("end") or ""))
    except ports.InvalidInput:
        return BAD_PERIOD
    try:
        found = ports.records().book_list(user_id, start, end)
    except Exception:
        return UNAVAILABLE
    return reply_for(found, start, end)


async def book_question_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    writer = get_stream_writer()
    app_context = app_context_from(config)
    app_context["control"].checkpoint()
    # The router's query travels in `journal_query` (a code-only step's arguments).
    reply = await asyncio.to_thread(
        answer, app_context["user_id"], dict(state.get("journal_query") or {}))
    if state.get("emitted_text"):
        reply = f"\n\n{reply}"
    writer({"kind": "chunk", "text": reply})
    return {"messages": [AIMessage(content=reply)], "emitted_text": True}
