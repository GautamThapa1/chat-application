"""The tracker question node: totals of saved records, summed and written by code.

There is no model call here: the router's arguments pick the period, category
and unit, SQL sums the amounts, and the reply is fixed text.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from backend.llm import ports
from backend.llm.graph.nodes import app_context_from
from backend.llm.graph.state import AgentState
from backend.llm.journal_dates import describe_range, period_range
from backend.llm.journal_tools import today_for
from backend.llm.tracker_units import CATEGORIES, UNITS, format_amount, normalize_unit

BAD_PERIOD = "I couldn't tell which dates you mean. Please give a period or dates."
_PERIOD_WORDS = {
    "today": "today", "yesterday": "yesterday", "this_week": "this week",
    "last_week": "last week", "this_month": "this month", "last_month": "last month",
    "this_year": "this year", "all": "all time", "": "all time",
}


# Words that name a category or a unit, for when the router leaves them out.
# Seen live: "how much did i read?" came with unit "min" and no category, and
# was answered with a walk.
_CATEGORY_WORDS = {
    "reading": r"read|reading|book|books|pages?",
    "workout": r"ran|run|runs|running|walk|walks|walked|walking|gym|workouts?|work out|"
               r"worked out|exercise|exercised|cycle|cycled|cycling|swim|swam|swimming",
    "food": r"food|lunch|dinner|breakfast|coffee|groceries|snacks?",
    "transport": r"transport|taxi|bus|fuel|petrol",
}
_UNIT_WORDS = {
    "money": r"spent|spend|spending|paid|pay|cost|costs|money|expenses?",
    "npr": r"rupees?|rs|npr",
    "usd": r"dollars?|usd",
    "km": r"km|kms|kilomet(?:er|re)s?|far|distance",
    "min": r"mins?|minutes?|hours?|hrs?|long|time",
    "pages": r"pages?",
    "count": r"times|count",
}


def _named(words: dict[str, str], message: str) -> list[str]:
    return [name for name, pattern in words.items()
            if re.search(rf"\b(?:{pattern})\b", message, re.IGNORECASE)]


def _unit_for(router_unit: str, message: str) -> str:
    """The router's unit if the message speaks of it; else the one unit it names."""
    named = _named(_UNIT_WORDS, message) + (["usd"] if "$" in message else [])
    if router_unit and router_unit in named:
        return router_unit
    if "npr" in named or "usd" in named:  # a currency named beats "spent"
        named = [n for n in named if n != "money"]
    return named[0] if len(named) == 1 else ""


def _record_line(record: dict) -> str:
    amounts = " and ".join(format_amount(a["amount_x100"], a["unit"]) for a in record["amounts"])
    parts = [record["event_date"], record["category"], amounts, record["note"]]
    return "- " + " · ".join(part for part in parts if part)


def _records(count: int) -> str:
    return f"{count} record" if count == 1 else f"{count} records"


def _sums(by_unit: dict) -> str:
    return " and ".join(format_amount(x100, u) for u, x100 in by_unit.items())


def _overview(label: str, found: dict) -> list[str]:
    """Several categories: one line each, then the money they add up to.

    Seen live: "show my trackers" said "110 and 20 km and 20 min", food and
    shopping money run together with workout distance. Units are never added.
    """
    lines = [f"{label}: {_records(found['count'])}.", ""]
    lines += [f"- {name.capitalize()}: {_sums(part['by_unit'])} ({_records(part['count'])})"
              for name, part in found["by_category"].items()]
    spending = [part for part in found["by_category"].values()
                if "npr" in part["by_unit"] or "usd" in part["by_unit"]]
    if len(spending) > 1:
        total = " and ".join(format_amount(found["by_unit"][u], u)
                             for u in ("npr", "usd") if u in found["by_unit"])
        lines += ["", f"Total spent: {total}"]
    return lines + [""]


def answer(user_id: int, query: dict, message: str = "") -> str:
    """The whole reply for one totals question.

    A valid router category is used as given; without one, a single category
    the message names is used. A unit is used only if the message speaks of
    it (see `_unit_for`), so a guessed unit cannot hide the right records.
    """
    period = str(query.get("period") or "")
    category = str(query.get("category") or "").strip().lower()
    unit = str(query.get("unit") or "").strip().lower()
    if category and category not in CATEGORIES:
        return f"I can only total these categories: {', '.join(CATEGORIES)}."
    if unit:
        try:
            if unit != "money":  # "money" asks for both currencies
                unit, _ = normalize_unit(unit)  # "rupees" -> npr
        except ports.InvalidInput:
            return f"I can only total these units: {', '.join(UNITS)}."
    if not category:
        named = _named(_CATEGORY_WORDS, message)
        category = named[0] if len(named) == 1 else ""
    unit = _unit_for(unit, message)
    try:
        start, end = period_range(period, today_for(user_id),
                                  str(query.get("start") or ""), str(query.get("end") or ""))
    except ports.InvalidInput:
        return BAD_PERIOD
    when = _PERIOD_WORDS.get(period) or describe_range(start, end)
    found = ports.records().tracker_totals(user_id, start, end, category, unit)
    if not found["count"]:
        return (f"No records{f' for {category}' if category else ''} "
                f"{'yet' if when == 'all time' else when}.")
    label = f"{category.capitalize()}, {when}" if category else when[0].upper() + when[1:]
    if not category and len(found["by_category"]) > 1:
        lines = _overview(label, found)
    else:
        sums = _sums(found["by_unit"])
        lines = [f"{label}: {sums} ({_records(found['count'])}).", ""]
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
        answer, app_context["user_id"], dict(state.get("journal_query") or {}),
        app_context.get("user_message", ""))
    if state.get("emitted_text"):
        reply = f"\n\n{reply}"
    writer({"kind": "chunk", "text": reply})
    return {"messages": [AIMessage(content=reply)], "emitted_text": True}
