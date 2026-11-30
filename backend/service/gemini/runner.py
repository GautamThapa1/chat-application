"""Compatibility-shaped synchronous runner around the LangGraph agent."""

from __future__ import annotations

import logging
import secrets
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from backend.service.gemini.agent.graph import checkpoints_enabled, get_agent_graph
from backend.service.gemini.agent.supervisor import MAX_HANDOFFS
from backend.service.gemini.client import build_initial_contents
from backend.service.gemini.config import MAX_TOOL_ROUNDS
from backend.service.turn_control import TurnControl

logger = logging.getLogger(__name__)

TurnEvent = (
    tuple[str, str]
    | tuple[str, str, dict]
)


def run_turn(
    message: str,
    gemini_client,
    model: str,
    history: list[dict[str, str]],
    user_id: int,
    request_id: str,
    *,
    control: TurnControl | None = None,
) -> Iterator[TurnEvent]:
    """Run one turn and yield the same events ChatService already consumes."""
    # Prepares user's message and conversation history.
    initial_contents = build_initial_contents(
        message,
        gemini_client,
        model,
        history,
    )
    # application context
    app_context = {
        "user_id": user_id,
        "user_message": message,
        "history": history,
        "confirmation_token": secrets.token_urlsafe(8),
        "gemini_client": gemini_client,
        "model": model,
        "request_id": request_id,
        "control": control or TurnControl(),
    }
    control = app_context["control"]
    # The graph state is saved per conversation; a turn with no conversation
    # (a direct call, e.g. in tests) is not saved anywhere.
    saver_thread = None
    if checkpoints_enabled() and control.conversation_id is not None:
        from backend.service.checkpoint_store import thread_id_for

        saver_thread = thread_id_for(user_id, control.conversation_id)
    graph = get_agent_graph(checkpoints=saver_thread is not None)
    graph_config = {
        "configurable": {
            "thread_id": saver_thread or request_id or secrets.token_urlsafe(12),
            # Plain dict of runtime objects: LangGraph copies only plain
            # str/int/float/bool configurable values into checkpoints.
            "app_context": app_context,
        },
        # Every tool round is two steps; the supervisor adds a router step
        # and up to two steps (hand-off + final answer) per specialist.
        "recursion_limit": (MAX_TOOL_ROUNDS * 2) + 3 + (MAX_HANDOFFS * 2) + 1,
    }

    stream = graph.stream(
        turn_input(initial_contents, request_id),
        config=graph_config,
        stream_mode="custom",
    )
    try:
        # these event are streamed, keeps on comming in stream mode
        for event in stream:
            if not isinstance(event, dict):
                continue
            kind = event.get("kind")
            if kind == "chunk":
                yield ("chunk", event["text"])
            elif kind == "tool_result":
                yield ("tool_result", event["tool"], event["result"])
            elif kind == "final":
                yield ("final", event["text"])
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()
        if saver_thread is not None:
            _keep_latest_checkpoint(graph, saver_thread)


def turn_input(contents, request_id: str) -> dict[str, Any]:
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
    }


def _keep_latest_checkpoint(graph, thread_id: str) -> None:
    """Keep one saved state per conversation: its latest turn."""
    try:
        graph.checkpointer.keep_latest(thread_id)
    except Exception:  # the record is optional; never fail the turn for it
        logger.warning("Could not prune saved agent state.", exc_info=True)


__all__ = ["run_turn", "turn_input", "TurnEvent"]
