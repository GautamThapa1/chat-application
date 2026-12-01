"""Runs the LangGraph agent for one turn (async, with a sync bridge)."""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import AsyncIterator, Iterator
from typing import Any

from langchain_core.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from backend.service.gemini.agent.graph import checkpoints_enabled, get_agent_graph
from backend.service.gemini.agent.supervisor import MAX_HANDOFFS
from backend.service.gemini.client import build_initial_contents_async
from backend.service.gemini.config import MAX_TOOL_ROUNDS
from backend.service.turn_control import TurnControl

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
) -> AsyncIterator[TurnEvent]:
    """Run one turn and yield the same events ChatService already consumes.

    `gemini_aio` (``client.aio``) makes the model calls; `gemini_client` is
    the sync client that tools use inside their worker threads.
    """
    # Prepares user's message and conversation history.
    initial_contents = await build_initial_contents_async(
        message,
        gemini_aio,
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
        "gemini_aio": gemini_aio,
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

    stream = graph.astream(
        turn_input(initial_contents, request_id),
        config=graph_config,
        stream_mode="custom",
    )
    try:
        async for event in stream:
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
        await stream.aclose()
        if saver_thread is not None:
            await asyncio.to_thread(_keep_latest_checkpoint, graph, saver_thread)


def run_turn(
    message: str,
    gemini_client,
    model: str,
    history: list[dict[str, str]],
    user_id: int,
    request_id: str,
    *,
    control: TurnControl | None = None,
    gemini_aio=None,
) -> Iterator[TurnEvent]:
    """`run_turn_async` driven from a private event loop, for sync callers.

    Without `gemini_aio`, uses ``gemini_client.aio``, or wraps a test fake
    that has no ``aio`` in an async face.
    """
    if gemini_aio is None:
        gemini_aio = getattr(gemini_client, "aio", None)
    if gemini_aio is None:
        from backend.service.gemini.fake_async import as_async_client

        gemini_aio = as_async_client(gemini_client)
    turn = run_turn_async(
        message, gemini_client, gemini_aio, model, history, user_id, request_id,
        control=control,
    )
    loop = asyncio.new_event_loop()
    try:
        while True:
            try:
                event = loop.run_until_complete(turn.__anext__())
            except StopAsyncIteration:
                return
            yield event
    finally:
        loop.run_until_complete(turn.aclose())
        loop.close()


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


__all__ = ["run_turn", "run_turn_async", "turn_input", "TurnEvent"]
