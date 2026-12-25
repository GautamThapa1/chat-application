"""The web specialist: search, read, write one answer, check it, show it.

Web pages are untrusted text, so this node does not run the agent loop. Code
runs the searches and has Tavily read the best pages; one Gemini call with no
tools and no conversation writes the answer, and may ask for one more search;
`web_check` compares its facts with the pages; a second such call repairs what
fails, and what still fails is removed. Page text stays in local variables: it
never enters graph state, history or logs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from google.genai import errors, types
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from backend.llm import api_keys, flow, gemini_errors, ports, web_check, web_evidence, web_search
from backend.llm.graph import memory_check
from backend.llm.graph.nodes import (
    _content_from_stream,
    _incomplete_note,
    app_context_from,
)
from backend.llm.graph.state import AgentState
from backend.llm.graph.supervisor import PROMPTS_DIR, agent_prompt
from shared_common.common import spans

logger = logging.getLogger(__name__)

UNAVAILABLE = "Web search is unavailable right now."
# The search worked, but Gemini would not write the answer.
BUSY = ("I found some pages, but the assistant is busy right now. "
        "Please try again in a few minutes.")
DAY_LIMIT = ("I found some pages, but the assistant has reached its limit for today, "
             "so I can't write the answer. Please try again later.")
LIMIT_REACHED = "You have reached the web search limit. Try again later."

_TEXT = types.Schema(type="STRING")


# No tools, on purpose: whatever the pages say, these calls can only write JSON.
def _json_config(prompt: str, fields: dict[str, types.Schema]) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=prompt,
        response_mime_type="application/json",
        response_schema=types.Schema(
            type="OBJECT", properties=fields, required=list(fields),
            property_ordering=list(fields)),
    )


WRITER_CONFIG = _json_config(agent_prompt("web"), {
    "answer": _TEXT,
    "status": types.Schema(type="STRING", enum=["answered", "partial", "not_found"]),
    "search_again": _TEXT,
})
REPAIR_CONFIG = _json_config(
    (PROMPTS_DIR / "web_repair.txt").read_text(encoding="utf-8").strip(),
    {"fixes": types.Schema(type="ARRAY", items=types.Schema(
        type="OBJECT", properties={"n": types.Schema(type="INTEGER"), "text": _TEXT},
        required=["n", "text"], property_ordering=["n", "text"]))})

# Its address is on a site that only one page vouches for.
COMMAND_LEFT_OUT = ("I left out a command because only one page gives its download address. You can "
                    "copy it from the linked page if you trust that site.")

MAX_QUERIES = 3
MAX_INSTRUCTION_CHARS = 800
PAGES_READ, MORE_PAGES_READ = 4, 3
TIME_LIMIT_SECONDS = 60
# Less than this left: no second round, no repair.
ROUND_SECONDS, REPAIR_SECONDS = 25, 12
RETRY_WAIT_SECONDS = 3  # Gemini is often busy for a moment, and the search is already paid for
SEARCH_SECONDS = 20  # with its retries, so that a slow search leaves time to write
MAX_ANSWER_CHARS = 12_000  # a runaway answer would hold up the only web process

# Being wrong here can hurt someone, so the draft is always read again.
_SENSITIVE = re.compile(
    r"\b(?:health\w*|medic\w*|drugs?|dos(?:e|age|es)|symptoms?|disease\w*|treatments?|vaccin\w*"
    r"|allerg\w*|pregnan\w*|cancer|diabet\w*|exercise|diet\w*|safe(?:ty|ly)?|danger\w*|poison\w*"
    r"|tax(?:es)?|loans?|invest\w*|mortgage|interest rates?|insurance|legal\w*|laws?|visas?"
    r"|passports?|rights)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Draft:
    status: str
    answer: str
    search_again: str


@dataclass
class _Work:
    """One web question's counts, for its log line, and its time left."""
    started: float = field(default_factory=time.monotonic)
    outcome: str = "unavailable"
    queries: int = 0
    pages: int = 0
    credits: int = 0
    rounds: int = 0
    problems: int = 0
    removed: int = 0
    repaired: bool = False
    search_ms: int = 0
    read_ms: int = 0

    def left(self) -> float:
        return TIME_LIMIT_SECONDS - (time.monotonic() - self.started)

    def log(self) -> None:
        logger.info(
            "Web outcome=%s queries=%d pages=%d credits=%d rounds=%d problems=%d "
            "removed=%d repaired=%s ms=%d search_ms=%d read_ms=%d",
            self.outcome, self.queries, self.pages, self.credits, self.rounds, self.problems,
            self.removed, "yes" if self.repaired else "no",
            _ms_since(self.started), self.search_ms, self.read_ms)
        spans.score("web_outcome", self.outcome)
        spans.score("web_problems", self.problems)


def _ms_since(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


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


def _say(step: str, count: int = 0) -> None:
    """Tell the browser what is happening; it owns the words."""
    get_stream_writer()({"kind": "status", "step": step, "count": count})


def _queries(asked: Any, instruction: str) -> list[str]:
    """The router's search queries, or its instruction if it gave none."""
    given = [q for q in asked if isinstance(q, str)] if isinstance(asked, list) else []
    cut = [" ".join(q.split())[:web_search.MAX_QUESTION_CHARS] for q in given]
    return list(dict.fromkeys(q for q in cut if q))[:MAX_QUERIES] or [
        instruction[:web_search.MAX_QUESTION_CHARS]]


class GeminiBusy(Exception):
    """Gemini refused a call: a limit (429) or an overload (503)."""

    def __init__(self, error: errors.APIError):
        super().__init__(gemini_errors.describe(error))
        self.limited = error.code == 429
        self.reply = DAY_LIMIT if gemini_errors.limit(error) == "day" else BUSY


async def _ask_model(app_context, name: str, config, content: types.Content,
                     seconds: float, wanted: tuple[str, type] = ("answer", str)) -> dict | None:
    """The JSON object one isolated call wrote, or None. Never shown as it comes.
    Raises GeminiBusy if Gemini refused it."""
    app_context["control"].checkpoint()  # no model call after Stop
    started, before = time.monotonic(), flow.usage_now(app_context)
    try:
        async with asyncio.timeout(max(1.0, seconds)):
            stream = await app_context["gemini_aio"].models.generate_content_stream(
                model=app_context["model"], contents=[content], config=config)
            _, _, raw, finish_reason = await _content_from_stream(stream, lambda event: None)
        flow.model_step(app_context, name, started, before, finish_reason, [])
    except Exception as exc:  # the rest of the turn must not fail with it
        logger.warning("Web call %s failed: %s", name, gemini_errors.describe(exc))
        if isinstance(exc, errors.APIError) and exc.code in (429, 503):
            raise GeminiBusy(exc) from None
        return None
    try:
        data = None if _incomplete_note(finish_reason) else json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get(wanted[0]), wanted[1]):
        # The model's text is untrusted, so it is not logged.
        logger.warning("Web call %s gave no usable answer (finish: %s).", name, finish_reason)
        return None
    return data


async def _write(app_context, question, today, sources, count, seconds,
                 newer: str = "") -> Draft | None:
    payload = {"question": question, "today": today.isoformat()}
    if count:
        payload["items"] = count
    if newer:
        payload["newer"] = newer
    payload["pages"] = web_evidence.for_model(sources)
    _say("writing")
    started, content = time.monotonic(), web_evidence.as_content(payload)
    data = busy = None
    try:
        data = await _ask_model(app_context, "web_writer", WRITER_CONFIG, content, seconds)
    except GeminiBusy as exc:
        if exc.limited:
            raise  # seconds do not lift a limit, and a refused call may count too
        busy = exc
    left = seconds - (time.monotonic() - started) - RETRY_WAIT_SECONDS
    if data is None and left > REPAIR_SECONDS:
        await asyncio.sleep(RETRY_WAIT_SECONDS)
        data = await _ask_model(app_context, "web_writer", WRITER_CONFIG, content, left)
    elif busy:
        raise busy
    if data is None:
        return None
    again = data.get("search_again")
    status = data.get("status")
    return Draft(
        status if status in ("answered", "partial", "not_found") else "answered",
        data["answer"][:MAX_ANSWER_CHARS],
        " ".join(again.split())[:web_search.MAX_QUESTION_CHARS] if isinstance(again, str) else "")


async def _repair(app_context, question, today, sources, answer, found, seconds) -> str | None:
    _say("checking")
    parts = web_check.parts(answer)
    content = web_evidence.as_content({
        "question": question, "today": today.isoformat(),
        "pages": web_evidence.for_model(sources),
        "draft": [{"n": n, "text": part} for n, part in enumerate(parts, 1)],
        "problems": [{"n": parts.index(p.sentence) + 1, "problem": p.reason} for p in found],
    })
    try:
        data = await _ask_model(app_context, "web_repair", REPAIR_CONFIG, content, seconds,
                                ("fixes", list))
    except GeminiBusy:
        return None  # what failed the check is removed instead
    fixes = {fix["n"]: fix["text"] for fix in (data or {}).get("fixes", ())
             if isinstance(fix, dict) and type(fix.get("n")) is int
             and isinstance(fix.get("text"), str)}
    return web_check.replaced(answer, fixes)[:MAX_ANSWER_CHARS] if fixes else None


async def _gather(app_context, queries, question, api_key, work, *, known=(), limit=PAGES_READ,
                  time_range="") -> list[web_evidence.Source]:
    """Search, read the best new pages and number them after the known ones."""
    control, trusted = app_context["control"], _trusted_domains()
    control.checkpoint()  # no search after Stop
    _say("searching")
    started = time.monotonic()
    try:
        with spans.step("web_search"):
            async with asyncio.timeout(SEARCH_SECONDS):
                results = await web_search.search_all(
                    queries, api_key, max(1, min(10, _setting("WEB_SEARCH_MAX_RESULTS", 5))),
                    trusted=trusted, time_range=time_range)
    except TimeoutError as exc:
        raise web_search.SearchError("TimeoutError") from exc
    finally:
        work.search_ms += _ms_since(started)
    seen = {source.url for source in known}
    results = [result for result in results if result.url not in seen]
    chosen = web_search.pick_pages(results, trusted, limit)
    if not chosen:
        return []
    control.checkpoint()  # nor a page read
    _say("reading", len(chosen))
    started = time.monotonic()
    with spans.step("read_pages") as reading:
        pages = await web_search.extract([r.url for r in chosen], question, api_key)
        reading.finish(ok=bool(pages))  # a failure answers no pages
    work.read_ms += _ms_since(started)
    work.pages += len(pages)
    room = web_evidence.MAX_SOURCES if not known else limit
    rest = [result for result in results if result not in chosen]
    sources = web_evidence.build([*chosen, *rest][:room], pages, start=len(known) + 1)
    for source in sources:
        if web_search.looks_like_instructions(f"{source.title}\n{source.text}"):
            logger.warning("Web result %d from %s looks like instructions to an AI.",
                           source.n, urlsplit(source.url).hostname)
    return sources


async def _reserve(app_context, credits: int, work: _Work, extra: bool = False) -> bool:
    allowed = await asyncio.to_thread(
        ports.data().reserve_web_search,
        app_context["user_id"],
        _setting("WEB_SEARCH_DAILY_LIMIT", 20),
        _setting("WEB_SEARCH_MONTHLY_LIMIT", 900)  # a key
        * max(1, len(api_keys.from_env("TAVILY_API_KEY"))),
        user_monthly_limit=_setting("WEB_SEARCH_USER_MONTHLY_LIMIT", 100),
        credits=credits, extra=extra,
    )
    work.credits += credits if allowed else 0
    return allowed


async def _reserve_more(app_context, work: _Work) -> bool:
    """A second round's credits. A failure must not lose the first draft."""
    try:
        return await _reserve(app_context, 2, work, extra=True)
    except Exception as exc:
        logger.warning("Reserving a second web search failed: %s", type(exc).__name__)
        return False


async def _answer(question: str, asked_queries: Any, app_context: dict[str, Any],
                  work: _Work) -> str:
    api_key = next((key for _, key in api_keys.from_env("TAVILY_API_KEY")), "")
    if not api_key:
        logger.warning("Web search unavailable: TAVILY_API_KEY is not set.")
        return UNAVAILABLE
    if not question:
        logger.warning("Web search unavailable: the router gave no question.")
        return UNAVAILABLE
    queries = _queries(asked_queries, question)
    if not await _reserve(app_context, len(queries) + 1, work):
        work.outcome = "limit"
        return LIMIT_REACHED

    today = await asyncio.to_thread(_user_today, app_context["user_id"])
    time_range = web_search.time_range_for(question, today)
    work.queries, work.rounds = len(queries), 1
    try:
        sources = await _gather(
            app_context, queries, question, api_key, work, time_range=time_range)
    except web_search.SearchError as exc:
        # The type only: the error may quote the search question.
        logger.warning("Web search failed: %s", type(exc).__name__)
        return UNAVAILABLE
    if not sources:
        logger.warning("Web search unavailable: the search had no usable results.")
        return UNAVAILABLE

    count = web_search.requested_count(app_context.get("user_message", "")) or (
        web_search.requested_count(question))
    try:
        draft = await _write(app_context, question, today, sources, count, work.left())
    except GeminiBusy as exc:
        work.outcome = "busy"
        return exc.reply
    if draft is None:
        return UNAVAILABLE
    newer = web_check.newer(draft.answer, sources, question)
    again = f"{newer}: {question}"[:web_search.MAX_QUESTION_CHARS] if newer else (
        draft.search_again if draft.status != "answered" else "")
    if again and work.left() > ROUND_SECONDS and await _reserve_more(app_context, work):
        more = await _second_round(app_context, again, question, api_key, work, sources)
        if more:
            sources = [*sources, *more]
            try:
                draft = await _write(
                    app_context, question, today, sources, count, work.left(),
                    newer) or draft
            except GeminiBusy:
                pass  # the first draft stands

    answer = await _checked(app_context, question, today, sources, draft.answer, work)
    trusted = _trusted_domains()
    if not web_check.cites(answer, sources):
        work.outcome = "not_found"
        near = web_search.closest(web_check.about(question, sources), trusted)
        return f"{web_search.UNVERIFIED} {near}".rstrip()
    work.outcome = draft.status
    return web_check.render(answer, sources, trusted, dated=bool(time_range))


async def _second_round(app_context, query, question, api_key, work, known):
    work.queries += 1
    work.rounds = 2
    try:
        return await _gather(app_context, [query], question, api_key, work,
                             known=known, limit=MORE_PAGES_READ)
    except web_search.SearchError as exc:
        logger.warning("Second web search failed: %s", type(exc).__name__)
        return []


async def _checked(app_context, question, today, sources, answer, work) -> str:
    """The answer with only facts its pages hold: repaired once if something
    failed or the question is sensitive, then without what still fails."""
    found = web_check.problems(answer, sources, question, today)
    work.problems = len(found)
    if (found or _SENSITIVE.search(question)) and work.left() > REPAIR_SECONDS:
        repaired = await _repair(
            app_context, question, today, sources, answer, found, work.left())
        if repaired and web_check.cites(repaired, sources):
            work.repaired = True
            answer = repaired
            found = web_check.problems(answer, sources, question, today)
    work.removed = len(found)
    if not found:
        return answer
    left = web_check.without(answer, found)
    if web_check.withheld(found, sources):
        left += f"\n\n{COMMAND_LEFT_OUT}"
    return left


async def web_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    writer = get_stream_writer()
    app_context = app_context_from(config)
    app_context["control"].checkpoint()
    question = state.get("handoff_note", "").strip()[:MAX_INSTRUCTION_CHARS]
    work = _Work()
    try:
        # The router's queries travel in `journal_query` (a code-only step's arguments).
        reply = await _answer(
            question, (state.get("journal_query") or {}).get("queries"), app_context, work)
    finally:
        work.log()
    unchecked = app_context["control"].unchecked_memories
    if unchecked and reply not in (UNAVAILABLE, LIMIT_REACHED, BUSY, DAY_LIMIT):
        reply = f"{reply}\n\n{memory_check.web_line(unchecked)}"
    if state.get("emitted_text"):
        reply = f"\n\n{reply}"
    writer({"kind": "chunk", "text": reply})
    return {"messages": [AIMessage(content=reply)], "emitted_text": True}
