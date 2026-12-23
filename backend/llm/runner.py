"""Runs the LangGraph agent for one turn."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from backend.llm import ports, proposals
from backend.llm.graph.confirm import CONFIRM
from backend.llm.graph.task_list import MARKER
from backend.llm.graph.graph import get_agent_graph
from backend.llm.graph.supervisor import MAX_HANDOFFS
from backend.llm.client import build_initial_contents_async
from backend.llm.config import MAX_TOOL_ROUNDS
from backend.llm.turn_control import TurnControl

logger = logging.getLogger(__name__)

TurnEvent = (
    tuple[str, str]
    | tuple[str, str, dict]
)


async def run_turn_async(
    message: str,
    gemini_client,
    gemini_aio,
    model: str,
    history: list[dict[str, str]],
    user_id: int,
    request_id: str,
    *,
    control: TurnControl | None = None,
    images: list[dict] | None = None,
    data: ports.ChatData | None = None,
    checkpointer=None,
    thread_id: str | None = None,
) -> AsyncIterator[TurnEvent]:
    """Run one turn and yield the same events ChatService already consumes.

    `gemini_aio` (``client.aio``) makes the model calls; `gemini_client` is
    the sync client that tools use inside their worker threads.

    `data` is the host's ``ports.ChatData`` for this turn (else the host's
    default). `checkpointer` and `thread_id` save the graph state (else the
    host's default for the conversation, if any).
    """
    if data is not None:
        token = ports._current.set(data)
    try:
        # aclosing: closing this generator closes the turn now, in this loop.
        async with contextlib.aclosing(_run_turn(
            message, gemini_client, gemini_aio, model, history, user_id, request_id,
            control=control, images=images, data=data,
            checkpointer=checkpointer, thread_id=thread_id,
        )) as events:
            async for event in events:
                yield event
    finally:
        if data is not None:
            try:
                ports._current.reset(token)
            except ValueError:  # closed from another context: nothing to restore
                pass


def without_task_cards(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """The history as the model reads it: without card markers, which it would copy."""
    return [{**item, "content": MARKER.sub("", item["content"])}
            if item["role"] == "assistant" else item for item in history]


async def _run_turn(message, gemini_client, gemini_aio, model, history, user_id, request_id,
                    *, control, images, data, checkpointer, thread_id):
    # Prepares user's message and conversation history.
    initial_contents = await build_initial_contents_async(
        message,
        gemini_aio,
        model,
        without_task_cards(history),
        images,
    )
    # Image bytes live only in the Gemini contents, never in app_context.
    # application context
    app_context = {
        "user_id": user_id,
        "user_message": message,
        "history": history,
        "confirmation_token": secrets.token_urlsafe(8),
        "gemini_client": gemini_client,
        "gemini_aio": gemini_aio,
        "model": model,
        "request_id": request_id,
        "control": control or TurnControl(),
        "data": data,
    }
    control = app_context["control"]
    # The graph state is saved per conversation; a turn with no conversation
    # (a direct call, e.g. in tests) is not saved anywhere.
    if checkpointer is None and thread_id is None and control.conversation_id is not None:
        checkpointer, thread_id = ports.default_checkpoints(user_id, control.conversation_id)
    saver_thread = thread_id if checkpointer is not None else None
    graph = get_agent_graph(checkpointer if saver_thread is not None else None)
    graph_config = {
        "configurable": {
            "thread_id": saver_thread or request_id or secrets.token_urlsafe(12),
            # Plain dict of runtime objects: LangGraph copies only plain
            # str/int/float/bool configurable values into checkpoints.
            "app_context": app_context,
        },
        # Every tool round is two steps; the supervisor adds a router step
        # and up to two steps (hand-off + final answer) per specialist, plus
        # two for one refused round each once the rounds have run out.
        "recursion_limit": (MAX_TOOL_ROUNDS * 2) + 3 + (MAX_HANDOFFS * 4) + 2,
    }
    app_context["conversation_id"] = control.conversation_id
    app_context["can_park"] = saver_thread is not None
    if saver_thread is not None:
        await _carry_proposals(graph, graph_config, control)

    stream = graph.astream(
        turn_input(initial_contents, request_id, control.dismissed),
        config=graph_config,
        stream_mode="custom",
    )
    shown: list[str] = []
    try:
        async for event in stream:
            if not isinstance(event, dict):
                continue
            kind = event.get("kind")
            if kind == "chunk":
                shown.append(event["text"])
                yield ("chunk", event["text"])
            elif kind == "tool_result":
                yield ("tool_result", event["tool"], event["result"])
            elif kind == "status":
                yield ("status", event["step"], event.get("count", 0))
            elif kind == "final":
                shown.append(event["text"])
                yield ("final", event["text"])
        reply = "".join(shown)
        closing = control.closing_text(reply)
        if closing:
            yield ("chunk", f"\n\n{closing}" if reply else closing)
    finally:
        await stream.aclose()
        if saver_thread is not None:
            await asyncio.to_thread(_keep_latest_checkpoint, graph, saver_thread)


async def _carry_proposals(graph, config, control: TurnControl) -> None:
    """Give a new message's turn the chat's pending proposals, so it can
    correct one; only those it touches stay pending after it. Any run
    starts the graph afresh, which ends the others."""
    previous = await graph.aget_state(config)
    values = previous.values or {}
    control.dismissed[:] = list(values.get("dismissed") or [])
    if not control.can_confirm or CONFIRM not in (previous.next or ()):
        return
    control.proposals[:] = [p for p in values.get("proposals") or []
                            if not proposals.expired(p)]


def turn_input(contents, request_id: str, dismissed=()) -> dict[str, Any]:
    """A fresh state for a new turn.

    A saved conversation state carries the last turn's fields, so every one
    of them is reset here; `messages` is cleared through its reducer. The
    model's input always comes from SQLite history, never the saved state.
    """
    return {
        "contents": contents,
        "agent_contents": list(contents),
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
        "round_index": 0,
        "agent_calls": 0,
        "emitted_text": False,
        "request_id": request_id,
        "route": [],
        "active_agent": "",
        "handoff_note": "",
        "journal_query": {},
        "proposals": [],
        "last_outcome": None,
        "dismissed": list(dismissed),
    }


def _keep_latest_checkpoint(graph, thread_id: str) -> None:
    """Keep one saved state per conversation: its latest turn."""
    try:
        graph.checkpointer.keep_latest(thread_id)
    except Exception:  # the record is optional; never fail the turn for it
        logger.warning("Could not prune saved agent state.", exc_info=True)


__all__ = ["run_turn_async", "turn_input", "TurnEvent"]
