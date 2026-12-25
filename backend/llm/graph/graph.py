"""Build the async LangGraph agent used by ChatServicer.

router -> handoff -> notes/tasks/search specialist, each with its own tools,
or the tool-less web node, -> next handoff, else park_records ->
confirm_records (journal and tracker saves wait there for the user) or END.

A checkpointer passed in by the host (chat's encrypted SqlCipherSaver)
saves the graph state per conversation.
"""

from __future__ import annotations

import functools
import json
import threading
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from backend.llm.graph.nodes import (
    AgentSpec,
    app_context_from,
    make_agent_node,
)
from backend.llm.graph.state import AgentState
from backend.llm import flow
from backend.llm.config import MAX_TOOL_CALLS_PER_ROUND, MAX_TOOL_ROUNDS
from backend.llm.gemini_chat import WRITE_TOOLS, allowed_now
from backend.llm.tools import build_tools
from shared_common.common import spans

_OVER_ROUND_LIMIT = (
    f"Not run: only {MAX_TOOL_CALLS_PER_ROUND} tool calls run per step. Send "
    "this call again in your next step if it is still needed."
)
_NO_ROUNDS_LEFT = (
    "Not run: no tool steps are left in this reply. Tell the user what was not done."
)


async def _run_tools_sequentially(
    state: AgentState,
    config: RunnableConfig,
    tool_node: ToolNode,
) -> dict[str, Any]:
    """Run the requested tools one after another: A, then B, then C.

    Calls over a limit get an error result instead of running.
    """
    messages = state.get("messages", [])
    if not messages or not isinstance(messages[-1], AIMessage):
        raise ValueError("Gemini graph expected a tool-call message.")

    tool_request = messages[-1]
    control = app_context_from(config)["control"]
    no_rounds_left = state.get("round_index", 0) > MAX_TOOL_ROUNDS
    results = []
    for index, call in enumerate(tool_request.tool_calls):
        signature = json.dumps([call["name"], call["args"]], sort_keys=True, default=str)
        if no_rounds_left or index >= MAX_TOOL_CALLS_PER_ROUND:
            if call["name"] in WRITE_TOOLS:
                control.not_run.add(signature)
            elif no_rounds_left:  # with rounds left the model can look again, in any words
                control.reads_cut.add(call["name"])
            reason = _NO_ROUNDS_LEFT if no_rounds_left else _OVER_ROUND_LIMIT
            flow.tool_step(call["name"], "refused", 0,
                           "no_rounds_left" if no_rounds_left else "over_call_limit")
            results.append(ToolMessage(
                content=json.dumps({"error": reason}),
                name=call["name"],
                tool_call_id=call["id"],
            ))
            continue
        control.not_run.discard(signature)
        single_call = AIMessage(
            content=tool_request.content,
            tool_calls=[call],
        )
        if allowed_now(call["name"], control):
            # The tool's name only, never its arguments; the browser owns the words.
            get_stream_writer()({"kind": "status", "step": call["name"]})
        result = await tool_node.ainvoke({"messages": [single_call]}, config)
        results.extend(result["messages"])
    return {"messages": results}


def _tools_node(spec: AgentSpec):
    tool_node = ToolNode(build_tools(spec.tool_names), handle_tool_errors=False)

    async def tools_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run_tools_sequentially(state, config, tool_node)

    return tools_node


# Nodes that only pass the turn on. The tools of an agent are steps themselves.
UNTRACED = ("handoff", "park_records", "confirm_records")


def _add_node(builder: StateGraph, name: str, node) -> None:
    """Add a node whose every visit is a step of the turn's trace."""

    @functools.wraps(node)
    async def traced(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        with spans.step(name, "agent"):
            return await node(state, config)

    builder.add_node(name, traced)


def build_graph(checkpointer=None):
    """Compile the agent graph."""
    from backend.llm.graph import (
        book_question, confirm, journal_question, supervisor, task_list, tracker_question, weather, web,
    )

    def after_specialist(state: AgentState) -> str:
        step = supervisor.after_specialist(state)
        return confirm.PARK if step == END else step

    builder = StateGraph(AgentState)
    builder.add_node(confirm.PARK, confirm.park_records_node)
    builder.add_node(confirm.CONFIRM, confirm.confirm_records_node)
    builder.add_conditional_edges(
        confirm.PARK, confirm.after_park, {confirm.CONFIRM: confirm.CONFIRM, END: END})
    builder.add_conditional_edges(
        confirm.CONFIRM, confirm.after_confirm, {confirm.CONFIRM: confirm.CONFIRM, END: END})
    _add_node(builder, "router", supervisor.router_node)
    builder.add_node("handoff", supervisor.handoff_node)
    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router", supervisor.after_router, {"handoff": "handoff", END: END}
    )
    builder.add_conditional_edges(
        "handoff", supervisor.after_handoff,
        {name: name for name in supervisor.ROUTABLE},
    )
    _add_node(builder, supervisor.WEB, web.web_node)
    builder.add_conditional_edges(
        supervisor.WEB, after_specialist,
        {"handoff": "handoff", confirm.PARK: confirm.PARK},
    )
    _add_node(builder, supervisor.TRACKER_QUESTION, tracker_question.tracker_question_node)
    builder.add_conditional_edges(
        supervisor.TRACKER_QUESTION, after_specialist,
        {"handoff": "handoff", confirm.PARK: confirm.PARK},
    )
    _add_node(builder, supervisor.WEATHER, weather.weather_node)
    builder.add_conditional_edges(
        supervisor.WEATHER, after_specialist,
        {"handoff": "handoff", confirm.PARK: confirm.PARK},
    )
    _add_node(builder, supervisor.TASK_LIST, task_list.task_list_node)
    builder.add_conditional_edges(
        supervisor.TASK_LIST, after_specialist,
        {"handoff": "handoff", confirm.PARK: confirm.PARK},
    )
    _add_node(builder, supervisor.BOOK_QUESTION, book_question.book_question_node)
    builder.add_conditional_edges(
        supervisor.BOOK_QUESTION, after_specialist,
        {"handoff": "handoff", confirm.PARK: confirm.PARK},
    )
    _add_node(builder, supervisor.QUESTION, journal_question.journal_question_node)
    builder.add_conditional_edges(
        supervisor.QUESTION, after_specialist,
        {"handoff": "handoff", confirm.PARK: confirm.PARK},
    )
    for name, spec in supervisor.SPECIALIST_SPECS.items():
        _add_node(builder, name, make_agent_node(spec))
        builder.add_node(f"{name}_tools", _tools_node(spec))
        builder.add_conditional_edges(
            name, after_specialist,
            {f"{name}_tools": f"{name}_tools", "handoff": "handoff",
             confirm.PARK: confirm.PARK},
        )
        builder.add_edge(f"{name}_tools", name)
    return builder.compile(checkpointer=checkpointer)


# One compiled graph per checkpointer object (None: no saved state). The saver
# is kept alongside its graph so its id is never reused while cached.
_graphs: dict[int, tuple[Any, Any]] = {}
_graphs_lock = threading.Lock()


def get_agent_graph(checkpointer=None):
    """The compiled graph for `checkpointer`, built once per saver object."""
    with _graphs_lock:
        key = id(checkpointer)
        if key not in _graphs:
            _graphs[key] = (checkpointer, build_graph(checkpointer))
        return _graphs[key][1]


__all__ = ["build_graph", "get_agent_graph"]
