"""The task list node: one sentence and a card marker, written by code.

There is no model call here. The marker names which tasks to show; the browser
draws the card from the live list, so the reply never goes stale.
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from backend.llm import ports
from backend.llm.graph.nodes import app_context_from
from backend.llm.graph.state import AgentState
from backend.llm.journal_tools import today_for

SHOW = ("pending", "completed", "all")
MARKER = re.compile(r"\n*\[\[tasks:(?:pending|completed|all)\]\]")


def _count(number: int, kind: str = "") -> str:
    return f"{number} {kind + ' ' if kind else ''}task{'' if number == 1 else 's'}"


def _overdue(task: dict, today: str) -> bool:
    if task.get("due_at_utc"):
        return datetime.fromisoformat(task["due_at_utc"]) < datetime.now(timezone.utc)
    return bool(task.get("legacy_due_date")) and task["legacy_due_date"] < today


def sentence(tasks: list[dict], show: str, today: str) -> str:
    """What the reply says above the card; `today` is the user's date."""
    pending = [task for task in tasks if not task["completed"]]
    done = len(tasks) - len(pending)
    if show == "completed":
        return f"You have completed {_count(done)}." if done else "You have no completed tasks yet."
    if show == "all":
        return f"You have {_count(len(tasks))}: {len(pending)} pending and {done} completed."
    if not pending:
        return "You have no pending tasks."
    late = sum(_overdue(task, today) for task in pending)
    return (f"You have {_count(len(pending), 'pending')}"
            f"{f', {late} of them overdue' if late else ''}.")


def answer(user_id: int, query: dict) -> str:
    show = str(query.get("show") or "").strip().lower()
    show = show if show in SHOW else "pending"
    tasks = ports.data().get_tasks(user_id)
    if not tasks:  # nothing to draw a card from
        return "You have no tasks yet."
    return f"{sentence(tasks, show, today_for(user_id).isoformat())}\n\n[[tasks:{show}]]"


async def task_list_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    writer = get_stream_writer()
    app_context = app_context_from(config)
    app_context["control"].checkpoint()
    reply = await asyncio.to_thread(
        answer, app_context["user_id"], dict(state.get("journal_query") or {}))
    if state.get("emitted_text"):
        reply = f"\n\n{reply}"
    writer({"kind": "chunk", "text": reply})
    return {"messages": [AIMessage(content=reply)], "emitted_text": True}
