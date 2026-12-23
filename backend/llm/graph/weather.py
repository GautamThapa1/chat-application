"""The weather node: Open-Meteo's forecast in words written by code. A day the
forecast does not cover goes to web search instead."""

from __future__ import annotations

import logging
import re
import time
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from backend.llm import weather, web_search
from backend.llm.graph import web
from backend.llm.graph.nodes import app_context_from
from backend.llm.graph.state import AgentState

logger = logging.getLogger(__name__)


async def _answer(query: dict, instruction: str) -> tuple[str, str]:
    """(outcome, reply), or the web question for a day out of range."""
    name = " ".join(web_search.clean_text(str(query.get("place") or "")).split())
    name = re.sub(r"[\"\[\]<>*_`\\]", "", name)[:weather.MAX_PLACE_CHARS].strip()
    day = str(query.get("day") or "today").strip().lower()
    if not name:
        return "no_place", weather.NO_PLACE
    if day not in weather.DAY_WORDS and not re.fullmatch(r"\d{4}-\d\d-\d\d", day):
        day = "week"  # not understood: show every day near
    try:
        place = await weather.find_place(name)
        if place is None:
            return "unknown_place", (
                f'I couldn\'t find a place called "{name}". Which city is it in or near?')
        return "answered", await weather.report(place, day, instruction)
    except weather.OutOfRange:
        # Built here, so that nothing else of the user's leaves the app.
        when = date.fromisoformat(day)
        return "out_of_range", f"{name} weather {when.day} {when:%B %Y}"
    except weather.WeatherError as exc:
        logger.warning("Weather failed: %s", type(exc).__name__)
        return "unavailable", weather.UNAVAILABLE


async def weather_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    app_context_from(config)["control"].checkpoint()
    started = time.monotonic()
    outcome, reply = await _answer(
        dict(state.get("journal_query") or {}), state.get("handoff_note", ""))
    logger.info("Weather outcome=%s ms=%d", outcome, int((time.monotonic() - started) * 1000))
    if outcome == "out_of_range":
        return await web.web_node({**state, "journal_query": {}, "handoff_note": reply}, config)
    if state.get("emitted_text"):
        reply = f"\n\n{reply}"
    get_stream_writer()({"kind": "chunk", "text": reply})
    return {"messages": [AIMessage(content=reply)], "emitted_text": True}
