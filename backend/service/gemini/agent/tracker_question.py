"""The tracker question node: totals of saved records, summed and written by code.

There is no model call here: the router's arguments pick the period, category
and unit, SQL sums the amounts, and the reply is fixed text.
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from backend.service import db, trackers
from backend.service.gemini.agent.nodes import app_context_from
from backend.service.gemini.agent.state import AgentState
from backend.service.journal_dates import describe_range, period_range
from backend.service.journal_tools import today_for
from backend.service.tracker_units import CATEGORIES, UNITS, format_amount, normalize_unit

BAD_PERIOD = "I couldn't tell which dates you mean. Please give a period or dates."
_PERIOD_WORDS = {
    "today": "today", "yesterday": "yesterday", "this_week": "this week",
    "last_week": "last week", "this_month": "this month", "last_month": "last month",
    "this_year": "this year", "all": "so far", "": "so far",
}


def _record_line(record: dict) -> str:
    amounts = " and ".join(format_amount(a["amount_x100"], a["unit"]) for a in record["amounts"])
    parts = [record["event_date"], record["category"], amounts, record["note"]]
    return "- " + " · ".join(part for part in parts if part)


def answer(user_id: int, query: dict) -> str:
    """The whole reply for one totals question."""
    period = str(query.get("period") or "")
    category = str(query.get("category") or "").strip().lower()
    unit = str(query.get("unit") or "").strip().lower()
    if category and category not in CATEGORIES:
        return f"I can only total these categories: {', '.join(CATEGORIES)}."
    if unit:
        try:
            unit, _ = normalize_unit(unit)  # "rupees" -> money
        except db.InvalidInput:
            return f"I can only total these units: {', '.join(UNITS)}."
    try:
        start, end = period_range(period, today_for(user_id),
                                  str(query.get("start") or ""), str(query.get("end") or ""))
    except db.InvalidInput:
        return BAD_PERIOD
    when = _PERIOD_WORDS.get(period) or describe_range(start, end)
    found = trackers.totals(user_id, start, end, category, unit)
    if not found["count"]:
        return f"No records{f' for {category}' if category else ''} {when}."
    sums = " and ".join(format_amount(x100, u) for u, x100 in found["by_unit"].items())
    label = f"{category.capitalize()}, {when}" if category else when[0].upper() + when[1:]
    noun = "record" if found["count"] == 1 else "records"
    lines = [f"{label}: {sums} ({found['count']} {noun}).", ""]
    lines += [_record_line(record) for record in found["records"]]
    if found["count"] > len(found["records"]):
        lines += ["", f"Showing the newest {len(found['records'])} of {found['count']}."]
    return "\n".join(lines)


async def tracker_question_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    writer = get_stream_writer()
    app_context = app_context_from(config)
    app_context["control"].checkpoint()
    # The hand-off's query travels in `journal_query`, the state field for a
    # code-only step's router arguments.
    reply = await asyncio.to_thread(
        answer, app_context["user_id"], dict(state.get("journal_query") or {}))
    if state.get("emitted_text"):
        reply = f"\n\n{reply}"
    writer({"kind": "chunk", "text": reply})
    return {"messages": [AIMessage(content=reply)], "emitted_text": True}
