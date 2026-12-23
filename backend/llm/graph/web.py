"""The web specialist (supervisor mode): search, one reading call, a built reply.

Web pages are untrusted text, so this node does not run the agent loop. Code
runs the search; one Gemini call with no tools and no conversation reads the
results; the reply is composed by `web_search.compose_reply`. Raw results stay
in local variables: they never enter graph state, history or logs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import date, datetime
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from google.genai import types
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from backend.llm import ports
from backend.llm import web_search
from backend.llm import flow
from backend.llm.graph import memory_check
from backend.llm.graph.nodes import (
    _content_from_stream,
    _incomplete_note,
    app_context_from,
)
from backend.llm.graph.state import AgentState
from backend.llm.graph.supervisor import agent_prompt

logger = logging.getLogger(__name__)

UNAVAILABLE = "Web search is unavailable right now."
LIMIT_REACHED = "You have reached the web search limit. Try again later."

# No tools, on purpose: whatever the results say, this call can only write JSON.
READER_CONFIG = types.GenerateContentConfig(
    system_instruction=agent_prompt("web"),
    response_mime_type="application/json",
    response_schema=types.Schema(
        type="OBJECT",
        properties={"claims": types.Schema(type="ARRAY", items=types.Schema(
            type="OBJECT",
            properties={
                "text": types.Schema(type="STRING"),
                "source": types.Schema(type="INTEGER"),
                "passages": types.Schema(
                    type="ARRAY", items=types.Schema(type="INTEGER")),
            },
            required=["text", "source", "passages"],
        ))},
        required=["claims"],
    ),
)


def _setting(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _trusted_domains() -> tuple[str, ...]:
    configured = os.getenv("WEB_SEARCH_TRUSTED_DOMAINS", "")
    domains = tuple(d.strip().lower() for d in configured.split(",") if d.strip())
    return domains or web_search.DEFAULT_TRUSTED_DOMAINS


def _user_today(user_id: int) -> date:
    return datetime.now(ZoneInfo(ports.data().user_timezone(user_id))).date()


def _reader_input(
    question: str, results: list[web_search.Result], today: date
) -> types.Content:
    payload = {
        "question": question,
        "today": today.isoformat(),
        "results": [
            {"n": n, "title": r.title[:web_search.MAX_TITLE_CHARS], "url": r.url,
             "published": r.published,
             "passages": [{"p": p, "text": text}
                          for p, text in enumerate(web_search.passages(r))]}
            for n, r in enumerate(results, 1)
        ],
    }
    return types.Content(
        role="user",
        parts=[types.Part.from_text(text=json.dumps(payload, ensure_ascii=False))],
    )


def _parse(raw: str, results: list[web_search.Result]) -> list[tuple[str, int, str]] | None:
    """(sentence, source number, quote), the quote looked up from the cited passages."""
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    claims = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(claims, list):
        return None
    return [
        (c["text"], c["source"],
         web_search.quote_for(results[c["source"] - 1], c.get("passages"))
         if 1 <= c["source"] <= len(results) else "")
        for c in claims
        if isinstance(c, dict) and isinstance(c.get("text"), str)
        and type(c.get("source")) is int
    ]


async def _answer(question: str, app_context: dict[str, Any]) -> str:
    asked = app_context.get("user_message", "")
    control = app_context["control"]
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        logger.warning("Web search unavailable: TAVILY_API_KEY is not set.")
        return UNAVAILABLE
    if not question:
        logger.warning("Web search unavailable: the router gave no question.")
        return UNAVAILABLE
    allowed = await asyncio.to_thread(
        ports.data().reserve_web_search,
        app_context["user_id"],
        _setting("WEB_SEARCH_DAILY_LIMIT", 20),
        _setting("WEB_SEARCH_MONTHLY_LIMIT", 800),
        user_monthly_limit=_setting("WEB_SEARCH_USER_MONTHLY_LIMIT", 100),
    )
    if not allowed:
        return LIMIT_REACHED

    control.checkpoint()  # no search after Stop
    trusted = _trusted_domains()
    today = await asyncio.to_thread(_user_today, app_context["user_id"])
    time_range = web_search.time_range_for(question, today)
    try:
        results = await web_search.search(
            question, api_key, max(1, min(10, _setting("WEB_SEARCH_MAX_RESULTS", 5))),
            trusted=trusted, **({"time_range": time_range} if time_range else {}),
        )
    except web_search.SearchError as exc:
        # The type only: the error may quote the search question.
        logger.warning("Web search failed: %s", type(exc).__name__)
        return UNAVAILABLE
    if not results:
        logger.warning("Web search unavailable: the search had no usable results.")
        return UNAVAILABLE
    for number, result in enumerate(results, 1):
        if web_search.looks_like_instructions(f"{result.title}\n{result.content}"):
            logger.warning(
                "Web result %d from %s looks like instructions to an AI.",
                number, urlsplit(result.url).hostname,
            )

    control.checkpoint()  # no model call after Stop
    started, before = time.monotonic(), flow.usage_now(app_context)
    try:
        stream = await app_context["gemini_aio"].models.generate_content_stream(
            model=app_context["model"],
            contents=[_reader_input(question, results, today)],
            config=READER_CONFIG,
        )
        # Collected, never streamed to the user.
        _, _, raw, finish_reason = await _content_from_stream(stream, lambda event: None)
        flow.model_step(app_context, "web_reader", started, before, finish_reason, [])
    except Exception as exc:  # the rest of the turn must not fail with it
        logger.warning("Reading web results failed: %s", type(exc).__name__)
        return UNAVAILABLE
    claims = None if _incomplete_note(finish_reason) else _parse(raw, results)
    if claims is None:  # the model's text is untrusted, so it is not logged
        logger.warning(
            "Web search unavailable: the reading call gave no usable answer (finish: %s).",
            finish_reason,
        )
        return UNAVAILABLE
    count = web_search.requested_count(asked) or web_search.requested_count(question)
    return web_search.compose_reply(
        claims, results, trusted, dated=bool(time_range),
        as_list=bool(count) or web_search.wants_list(question), limit=count,
    )


async def web_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    writer = get_stream_writer()
    app_context = app_context_from(config)
    app_context["control"].checkpoint()
    question = state.get("handoff_note", "").strip()[:web_search.MAX_QUESTION_CHARS]
    reply = await _answer(question, app_context)
    unchecked = app_context["control"].unchecked_memories
    if unchecked and reply not in (UNAVAILABLE, LIMIT_REACHED):
        reply = f"{reply}\n\n{memory_check.web_line(unchecked)}"
    if state.get("emitted_text"):
        reply = f"\n\n{reply}"
    writer({"kind": "chunk", "text": reply})
    return {"messages": [AIMessage(content=reply)], "emitted_text": True}
