"""The agent's flow in the logs: one line per model call and per tool call.

    Agent router call=1 ms=820 tokens=600/40 finish=STOP next=transfer_to_tasks
    Agent tasks call=1 ms=950 tokens=900/30 finish=STOP next=create_task
    Tool create_task ok ms=12
    Agent tasks call=2 ms=700 tokens=1000/25 finish=STOP next=answer

Names, numbers and outcome codes only: never the message, the model's text,
tool arguments or a tool's error text. The lines share the turn's trace id;
the same fields are in each record's `step` extra.
"""

import logging
import time
from typing import Any

from shared_common.common import spans

logger = logging.getLogger(__name__)


def usage_now(app_context: dict) -> tuple[int, int]:
    """The turn's token totals so far (0, 0 when the client is not metered)."""
    usage = getattr(app_context.get("gemini_aio"), "usage", None)
    return (usage.tokens_in, usage.tokens_out) if usage is not None else (0, 0)


def model_step(app_context: dict, agent: str, started: float, before: tuple[int, int],
               finish: Any, calls: list[Any], *, empty: bool = False) -> None:
    """Log one model call of `agent`: its number, time, tokens and what came next."""
    counts = app_context.setdefault("flow_calls", {})
    counts[agent] = counts.get(agent, 0) + 1
    tokens_in, tokens_out = usage_now(app_context)
    names = [getattr(call, "name", None) or "?" for call in calls]
    step = {
        "agent": agent,
        "call": counts[agent],
        "ms": int((time.monotonic() - started) * 1000),
        "tokens_in": tokens_in - before[0],
        "tokens_out": tokens_out - before[1],
        "finish": getattr(finish, "name", None) or (str(finish) if finish else "-"),
        "next": names or ["empty" if empty else "answer"],
    }
    call = getattr(getattr(app_context.get("gemini_aio"), "usage", None), "last_call", None)
    if call is not None:  # the step it is in the trace, if one is recorded
        call.set(agent=agent, call=step["call"], finish=step["finish"])
    logger.info(
        "Agent %s call=%d ms=%d tokens=%d/%d finish=%s next=%s",
        agent, step["call"], step["ms"], step["tokens_in"], step["tokens_out"],
        step["finish"], ",".join(step["next"]), extra={"step": step},
    )


def tool_step(name: str, outcome: str, ms: int, reason: str = "") -> None:
    """Log one tool call: ok, error (its result told the model it failed) or
    refused (a limit stopped it from running; `reason` says which)."""
    step = {"tool": name, "outcome": outcome, "ms": ms, **({"reason": reason} if reason else {})}
    logger.info("Tool %s %s ms=%d%s", name, outcome, ms, f" reason={reason}" if reason else "",
                extra={"step": step})
    turn = spans.current()
    if outcome == "error" and turn is not None:
        spans.score("tool_errors", turn.scores.get("tool_errors", 0) + 1)
