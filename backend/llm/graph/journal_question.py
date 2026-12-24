"""The journal question node: select entries in code, one reading call, a built reply.

The reading call has no tools, no chat history and no memories. It gets the
user's message, earlier journal questions, and entries; code keeps only the IDs
it was given, adds their titles and dates, and writes the fixed replies. Entry
text stays in local variables: never in graph state or logs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import date
from typing import Any

from google.genai import types
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from backend.llm import ports
from backend.llm import journal_tools
from backend.llm import flow
from backend.llm.graph.nodes import _content_from_stream, app_context_from
from backend.llm.graph.state import AgentState
from backend.llm.graph.supervisor import agent_prompt
from backend.llm.journal_dates import describe_range, format_day, period_range

logger = logging.getLogger(__name__)

PAGE_SIZE = journal_tools.PAGE_SIZE
MAX_EARLIER_QUESTIONS = 3
UNREADABLE = "I couldn't read your journal just now. Please try again."
BAD_PERIOD = "I couldn't tell which dates you mean. Please give a period or dates."
NO_MORE = "There are no more entries for that question."

READER_CONFIG = types.GenerateContentConfig(
    system_instruction=agent_prompt("journal_question"),
    response_mime_type="application/json",
    response_schema=types.Schema(
        type="OBJECT",
        properties={
            "answer": types.Schema(type="STRING"),
            "entry_ids": types.Schema(type="ARRAY", items=types.Schema(type="INTEGER")),
        },
        required=["answer", "entry_ids"],
    ),
)


def _selection(user_id: int, query: dict, question: str, stored: dict | None,
               gemini_client) -> dict:
    """The state for a new or follow-up question: which entries, from where."""
    follow_up = bool(query.get("follow_up")) and stored is not None
    narrowed = any(query.get(name) for name in ("period", "topic", "category"))
    earlier = stored["questions"][-MAX_EARLIER_QUESTIONS:] if follow_up else []
    cited = stored["cited_ids"] if follow_up else []
    page_start = 0
    if follow_up and not narrowed:  # about what was just read; same page
        ids, span, page_start = stored["ids"], stored["range"], stored["page_start"]
    else:
        start, end = period_range(
            str(query.get("period") or ""), journal_tools.today_for(user_id),
            str(query.get("start") or ""), str(query.get("end") or ""))
        topic = str(query.get("topic") or "").strip()
        vector, model = journal_tools.embed_topic(gemini_client, topic)
        ids = ports.records().journal_matching_ids(
            user_id, start, end, str(query.get("category") or ""), topic, vector, model)
        span = describe_range(start, end)
        # "The second one" still works, but nothing outside the new selection is read.
        cited = [entry_id for entry_id in cited if entry_id in ids]
    return {"ids": ids, "range": span, "page_start": page_start, "cited_ids": cited,
            "questions": [*earlier, question]}


def _line(entry: dict) -> str:
    return (
        f"[id {entry['id']}] {entry['event_date']} ({entry['category']}; "
        f"tags: {', '.join(entry['tags']) or 'none'}) {entry['title']}\n"
        f"{journal_tools.shortened(entry['content'])}"
    )


def _reader_input(state: dict, entries: list[dict]) -> str:
    parts = []
    *earlier, question = state["questions"]
    if earlier:
        parts.append("Earlier journal questions:\n" + "\n".join(earlier))
    if state["cited_ids"]:
        parts.append("Entries cited last time, in order:\n" + "\n".join(
            f"{n}. id {entry_id}" for n, entry_id in enumerate(state["cited_ids"], 1)))
    parts.append("Journal entries:\n" + "\n\n".join(_line(e) for e in entries))
    parts.append(f"Question:\n{question}")
    return "\n\n".join(parts)


async def _read(state: dict, entries: list[dict], app_context) -> tuple[str, list[int]]:
    started, before = time.monotonic(), flow.usage_now(app_context)
    stream = await app_context["gemini_aio"].models.generate_content_stream(
        model=app_context["model"],
        contents=[types.Content(
            role="user", parts=[types.Part(text=_reader_input(state, entries))])],
        config=READER_CONFIG,
    )
    _, _, raw, finish_reason = await _content_from_stream(stream, lambda _: None)
    flow.model_step(app_context, "journal_reader", started, before, finish_reason, [])
    data = json.loads(raw)
    answer, ids = data["answer"], data["entry_ids"]
    if not isinstance(answer, str) or not isinstance(ids, list):
        raise ValueError("The journal reader returned the wrong shape.")
    known = {entry["id"] for entry in entries}
    return answer.strip(), list(dict.fromkeys(i for i in ids if i in known))


def _paging_note(start: int, total: int) -> str:
    if total <= PAGE_SIZE:
        return ""
    end = min(start + PAGE_SIZE, total)
    more = f" {journal_tools.MORE_OFFER}" if end < total else ""
    return f"Read entries {start + 1}–{end} of {total}.{more}"


async def _answer(query: dict, app_context) -> str:
    user_id, control = app_context["user_id"], app_context["control"]
    chat = control.conversation_id
    stored = None
    if chat is not None:
        stored = await asyncio.to_thread(ports.data().journal_load_question, user_id, chat)
    if query.get("page"):
        if stored is None:
            return NO_MORE
        # A regenerated or edited "more" shows the same page again.
        start = stored["page_start"] + (PAGE_SIZE if control.can_confirm else 0)
        if start >= len(stored["ids"]):
            return NO_MORE
        state = {**stored, "page_start": start, "cited_ids": []}
    else:
        try:
            state = await asyncio.to_thread(
                _selection, user_id, query, app_context["user_message"], stored,
                app_context["gemini_client"])
        except ports.InvalidInput:
            return BAD_PERIOD
    start, total = state["page_start"], len(state["ids"])
    span = state["range"]
    no_match = f"I found no journal entries about that for {span}."
    entries = await asyncio.to_thread(
        ports.records().journal_get_entries, user_id,
        list(dict.fromkeys([*state["ids"][start:start + PAGE_SIZE], *state["cited_ids"]])))
    answer, cited = "", []
    if entries:
        control.checkpoint()
        get_stream_writer()(
            {"kind": "status", "step": "reading_entries", "count": len(entries)})
        try:
            answer, cited = await _read(state, entries, app_context)
        except Exception:
            logger.warning("The journal reading call failed.", exc_info=False)
            return UNREADABLE
    if chat is not None and control.can_confirm:
        await asyncio.to_thread(
            ports.data().journal_save_question, user_id, chat,
            {**state, "cited_ids": cited or state["cited_ids"]})
    note = _paging_note(start, total)
    if not cited or not answer:
        if total <= PAGE_SIZE:
            return no_match
        end = min(start + PAGE_SIZE, total)
        more = f" {journal_tools.MORE_OFFER}" if end < total else ""
        return f"Nothing relevant in entries {start + 1}–{end} of {total}.{more}"
    by_id = {entry["id"]: entry for entry in entries}
    sources = "; ".join(
        f"{by_id[i]['title']} ({format_day(date.fromisoformat(by_id[i]['event_date']))})"
        for i in cited)
    footer = [f"Sources: {sources}"]
    if span != "all dates":
        footer.append(f"Period: {span}.")
    if note:
        footer.append(note)
    return answer + "\n\n" + "\n".join(footer)


async def journal_question_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    writer = get_stream_writer()
    app_context = app_context_from(config)
    app_context["control"].checkpoint()
    reply = await _answer(dict(state.get("journal_query") or {}), app_context)
    if state.get("emitted_text"):
        reply = f"\n\n{reply}"
    writer({"kind": "chunk", "text": reply})
    return {"messages": [AIMessage(content=reply)], "emitted_text": True}
