"""A direct answer checked against the saved memories that limit what is right
for the user (an allergy, a diet, an illness, a medicine).

The router's prompt lists the memories and says to follow them, but the model
does not always: with a peanut allergy listed it still suggested Pad Thai with
crushed peanuts (seen live, 2 of 3). So the answer is held, a second call judges
it, a third rewrites it if it conflicts and a fourth judges the rewrite. Code
decides what is shown. Memories, replies and the judge's reason are never logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Sequence

from google.genai import types

from backend.llm import flow
from backend.llm.graph.nodes import (
    _content_from_stream,
    _incomplete_note,
    _with_time,
    stream_model_call,
)
from backend.llm.turn_control import TurnStopped
from shared_common.common import spans

logger = logging.getLogger(__name__)

CHECK_TIMEOUT_SECONDS = 15
REWRITE_TIMEOUT_SECONDS = 30
MAX_FACTS, MAX_FACT_CHARS = 20, 500
MAX_NAMES, MAX_NAME_CHARS = 3, 80

# A word that only looks limiting ("allergic to Mondays") costs a call, no more.
_LIMITS = re.compile(
    r"\b(?:allerg\w*|anaphyla\w*|epipen|intoleran\w*|coeliac|celiac|gluten|lactose"
    r"|vegan|vegetarian|halal|kosher|jain|diabet\w*|pregnan\w*|breastfeeding|asthma\w*"
    r"|epilep\w*|hypertension|blood pressure|(?:kidney|heart|liver) disease"
    r"|medications?|medicines?|blood thinners?|warfarin|insulin"
    r"|can['’]?t eat|cannot eat|doesn['’]?t eat|does not eat|avoids|must avoid)\b", re.IGNORECASE)

_SMALL_TALK = re.compile(
    r"\s*(?:hi|hello|hey|good (?:morning|afternoon|evening|night)|bye|goodbye"
    r"|thanks|thank you(?: so much| very much)?|ok|okay|great|cool|nice)(?: there| luma)?"
    r"[\s!.,?🙂👍]*", re.IGNORECASE)

_ABOUT_WHAT_IS_SAFE = re.compile(
    r"\b(?:eat|food|dish(?:es)?|recipes?|cook\w*|restaurants?|menu|meals?|breakfast|lunch"
    r"|dinner|snacks?|drinks?|ingredients?|sauces?|diet|medicines?|medications?|drugs?|dose"
    r"|supplements?|vitamins?|vaccines?|exercise|safe|(?:ok|okay|good) for me)\b", re.IGNORECASE)

# No tools, on purpose: whatever the reply or a memory says, it can only judge.
CHECK_CONFIG = types.GenerateContentConfig(
    system_instruction=(Path(__file__).resolve().parents[1] / "prompts" / "agents"
                        / "memory_check.txt").read_text(encoding="utf-8").strip(),
    response_mime_type="application/json",
    response_schema=types.Schema(
        type="OBJECT",
        properties={"conflict": types.Schema(type="BOOLEAN"),
                    "reason": types.Schema(type="STRING")},
        required=["conflict", "reason"],
    ),
)


def _line(item: dict) -> str:
    return " ".join(f"{item['title']}: {item['content']}".split())


def limiting(items: Sequence[dict]) -> list[dict]:
    """The memories that may rule something out for the user."""
    return [item for item in items if _LIMITS.search(_line(item))]


def small_talk(message: str) -> bool:
    """A greeting or thanks and nothing else: its answer needs no check."""
    return bool(_SMALL_TALK.fullmatch(message))


def about_what_is_safe(message: str) -> bool:
    """Whether a web answer to this may touch a memory the search cannot see."""
    return bool(_ABOUT_WHAT_IS_SAFE.search(message))


def names(items: Sequence[dict]) -> str:
    """The memories' titles for a fixed line, as plain text."""
    titles = [" ".join(re.sub(r"[\[\]()*_`<>#|~\\!]", "", item["title"]).split())[:MAX_NAME_CHARS]
              for item in items]
    more = f" and {len(titles) - MAX_NAMES} more" if len(titles) > MAX_NAMES else ""
    return ", ".join(titles[:MAX_NAMES]) + more


def unchecked_line(items: Sequence[dict]) -> str:
    return f"I couldn't check this against your saved memory: {names(items)}."


def web_line(items: Sequence[dict]) -> str:
    return f"This was not checked against your saved memory: {names(items)}."


def _facts(items: Sequence[dict]) -> list[str]:
    return [_line(item)[:MAX_FACT_CHARS] for item in items[:MAX_FACTS]]


async def judge(app_context: dict[str, Any], items: Sequence[dict], reply: str) -> str | None:
    """Why the reply conflicts with these memories, "" if it does not, or None
    if that could not be found out."""
    app_context["control"].checkpoint()  # no new model call after Stop
    payload = {"message": app_context["user_message"], "reply": reply, "facts": _facts(items)}
    started, before = time.monotonic(), flow.usage_now(app_context)
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_SECONDS):
            stream = await app_context["gemini_aio"].models.generate_content_stream(
                model=app_context["model"],
                contents=[types.Content(role="user", parts=[types.Part.from_text(
                    text=json.dumps(payload, ensure_ascii=False))])],
                config=CHECK_CONFIG,
            )
            _, _, raw, finish_reason = await _content_from_stream(stream, lambda event: None)
        flow.model_step(app_context, "memory_check", started, before, finish_reason, [])
        found = None if _incomplete_note(finish_reason) else json.loads(raw)
    except Exception as exc:  # the reply must not fail with its check
        logger.warning("Checking a reply against the memories failed: %s", type(exc).__name__)
        return None
    if not isinstance(found, dict) or not isinstance(found.get("conflict"), bool):
        logger.warning("Checking a reply against the memories gave no usable answer.")
        return None
    if not found["conflict"]:
        return ""
    return str(found.get("reason") or "").strip() or "It suggests something a fact rules out."


async def _rewrite(app_context, contents, items, reply: str, reason: str,
                   config: types.GenerateContentConfig) -> str | None:
    """The reply written again without the conflict, or None."""
    data = json.dumps({"draft": reply, "reason": reason, "facts": _facts(items)},
                      ensure_ascii=False)
    prompt = config.model_copy(update={
        "system_instruction": f"{config.system_instruction}\n\n{data}"})
    app_context["control"].checkpoint()
    try:
        async with asyncio.timeout(REWRITE_TIMEOUT_SECONDS):
            _, _, text, finish_reason, empty = await stream_model_call(
                app_context, contents=contents,
                config=_with_time(prompt, app_context["control"].time_context),
                writer=lambda event: None, agent="memory_rewrite",
            )
    except TurnStopped:
        raise
    except Exception as exc:
        logger.warning("Rewriting a reply failed: %s", type(exc).__name__)
        return None
    return None if empty or _incomplete_note(finish_reason) else text.strip()


async def checked(app_context, contents, items, reply: str,
                  rewrite_config: types.GenerateContentConfig) -> tuple[str, bool]:
    """(the text to show, whether it still is `reply`)."""
    outcome, calls = "ok", 1
    text, reason = reply, await judge(app_context, items, reply)
    if reason:
        calls, outcome = 2, "rewritten"
        text = await _rewrite(app_context, contents, items, reply, reason, rewrite_config)
        if text is not None:
            calls = 3
            reason = await judge(app_context, items, text)
        if reason:
            outcome = "refused"
            text = f"I couldn't find an answer that fits your saved memory: {names(items)}."
    if reason is None:
        outcome = "unchecked"
        text = f"{text}\n\n{unchecked_line(items)}"
    app_context["control"].checkpoint()  # nothing is shown after Stop
    logger.info("Memory check outcome=%s calls=%d", outcome, calls)
    spans.score("memory_check", outcome)
    return text, calls == 1
