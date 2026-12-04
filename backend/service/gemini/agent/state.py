"""LangGraph state used for one synchronous Gemini chat turn.

With AGENT_CHECKPOINTS=1 this state is saved per conversation, but every
field is reset at the start of each turn (see ``runner.turn_input``): the
model's input is always rebuilt from the saved messages in SQLite.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from google.genai import types
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # The conversation for this turn (history + new user message), rebuilt
    # from SQLite every turn. Google GenAI Content is the canonical format.
    contents: list[types.Content]

    # The active agent's working copy: `contents` plus its own function calls
    # and results. Specialists never see each other's tool exchanges.
    agent_contents: list[types.Content]

    # LangChain messages exist only to give ToolNode/tool routing a standard
    # representation of Gemini's function calls and tool results. Cleared at
    # the start of every turn and every specialist hand-off.
    messages: Annotated[list[AnyMessage], add_messages]

    # Gemini responses that requested tools, across the whole turn (all agents).
    round_index: int

    # Gemini calls made by the active agent; 0 means its next call streams.
    agent_calls: int

    # True once reply text has been sent, so later text starts a new paragraph.
    emitted_text: bool

    # Used for diagnostic/stream correlation; never model-controlled.
    request_id: str

    # Supervisor mode: hand-offs still to run, as {"agent", "instruction"}.
    route: list[dict[str, str]]
    active_agent: str
    handoff_note: str
    # The journal question node's period, topic and so on, from the router.
    journal_query: dict[str, Any]


__all__ = ["AgentState"]
