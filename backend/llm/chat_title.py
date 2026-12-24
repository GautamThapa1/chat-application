"""A new chat's name, written by one small Gemini call after its first reply.

The call has no tools, history or memories, and sees only the message and the
start of the reply. It never raises and never holds up a reply: with no name,
the chat keeps the title made from its first message."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

from google.genai import types

from backend.llm import gemini_errors
from backend.llm.graph.memory_check import small_talk  # a greeting names nothing
from backend.llm.graph.nodes import _content_from_stream, _incomplete_note

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 15
MAX_TITLE_CHARS = 48  # like a title made from the message (chat's db.py)
MAX_TEXT_CHARS = 1_000  # of the message, and of the reply

CONFIG = types.GenerateContentConfig(
    system_instruction=(Path(__file__).resolve().parent / "prompts" / "agents"
                        / "chat_title.txt").read_text(encoding="utf-8").strip(),
    response_mime_type="application/json",
    response_schema=types.Schema(
        type="OBJECT", properties={"title": types.Schema(type="STRING")}, required=["title"]),
)


def cleaned(raw: str) -> str:
    """One short line of plain text, or ""."""
    text = "".join(" " if c.isspace() else c for c in raw
                   if c.isspace() or not unicodedata.category(c).startswith("C"))
    text = " ".join(re.sub(r'[*_`"“”<>]', "", text).split()).rstrip(" .,;:!")
    if len(text) <= MAX_TITLE_CHARS:
        return text
    words = text[:MAX_TITLE_CHARS].split()
    if not text[MAX_TITLE_CHARS].isspace() and len(words) > 1:
        words.pop()  # a cut-off word
    return " ".join(words) + "…"


async def suggest(gemini_aio: Any, model: str, message: str, reply: str) -> str:
    """A name for the chat, or "" if it has no subject yet or the call failed."""
    payload = {"message": message[:MAX_TEXT_CHARS], "reply": reply[:MAX_TEXT_CHARS]}
    started, title, outcome = time.monotonic(), "", "none"
    try:
        async with asyncio.timeout(TIMEOUT_SECONDS):
            stream = await gemini_aio.models.generate_content_stream(
                model=model, config=CONFIG,
                contents=[types.Content(role="user", parts=[types.Part.from_text(
                    text=json.dumps(payload, ensure_ascii=False))])])
            _, _, raw, finish_reason = await _content_from_stream(stream, lambda event: None)
        found = None if _incomplete_note(finish_reason) else json.loads(raw)
        title = found.get("title") if isinstance(found, dict) else ""
        title = cleaned(title) if isinstance(title, str) else ""
        outcome = "named" if title else "none"
    except Exception as exc:  # the title made from the message stays
        outcome = f"failed ({gemini_errors.describe(exc)})"
    logger.info("Chat title outcome=%s ms=%d", outcome, int((time.monotonic() - started) * 1000))
    return title


__all__ = ["CONFIG", "cleaned", "small_talk", "suggest"]
