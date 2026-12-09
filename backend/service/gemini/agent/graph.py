"""Build the async LangGraph agent used by ChatServicer.

router -> handoff -> notes/tasks/search specialist, each with its own tools,
or the tool-less web node, -> next handoff or END.

AGENT_CHECKPOINTS=1 compiles the graph with the encrypted SqlCipherSaver so
the graph state is saved per conversation.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from backend.service.gemini.agent.nodes import (
    AgentSpec,
    app_context_from,
    make_agent_node,
)
from backend.service.gemini.agent.state import AgentState
from backend.service.gemini import flow
from backend.service.gemini.config import MAX_TOOL_CALLS_PER_ROUND, MAX_TOOL_ROUNDS
from backend.service.gemini.tools import build_tools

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
            control.not_run.add(signature)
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
        result = await tool_node.ainvoke({"messages": [single_call]}, config)
        results.extend(result["messages"])
    return {"messages": results}


def _tools_node(spec: AgentSpec):
    tool_node = ToolNode(build_tools(spec.tool_names), handle_tool_errors=False)

    async def tools_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run_tools_sequentially(state, config, tool_node)

    return tools_node


def build_graph(checkpointer=None):
    """Compile the agent graph."""
    from backend.service.gemini.agent import (
        journal_question, supervisor, tracker_question, web,
    )

    builder = StateGraph(AgentState)
    builder.add_node("router", supervisor.router_node)
    builder.add_node("handoff", supervisor.handoff_node)
    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router", supervisor.after_router, {"handoff": "handoff", END: END}
    )
    builder.add_conditional_edges(
        "handoff", supervisor.after_handoff,
        {name: name for name in supervisor.ROUTABLE},
    )
    builder.add_node(supervisor.WEB, web.web_node)
    builder.add_conditional_edges(
        supervisor.WEB, supervisor.after_specialist,
        {"handoff": "handoff", END: END},
    )
    builder.add_node(supervisor.TRACKER_QUESTION, tracker_question.tracker_question_node)
    builder.add_conditional_edges(
        supervisor.TRACKER_QUESTION, supervisor.after_specialist,
        {"handoff": "handoff", END: END},
    )
    builder.add_node(supervisor.QUESTION, journal_question.journal_question_node)
    builder.add_conditional_edges(
        supervisor.QUESTION, supervisor.after_specialist,
        {"handoff": "handoff", END: END},
    )
    for name, spec in supervisor.SPECIALIST_SPECS.items():
        builder.add_node(name, make_agent_node(spec))
        builder.add_node(f"{name}_tools", _tools_node(spec))
        builder.add_conditional_edges(
            name, supervisor.after_specialist,
            {f"{name}_tools": f"{name}_tools", "handoff": "handoff", END: END},
        )
        builder.add_edge(f"{name}_tools", name)
    return builder.compile(checkpointer=checkpointer)


def checkpoints_enabled() -> bool:
    return os.environ.get("AGENT_CHECKPOINTS", "0").strip().lower() in {"1", "true", "yes"}


_graphs: dict[bool, Any] = {}
_graphs_lock = threading.Lock()


def get_agent_graph(checkpoints: bool | None = None):
    """The compiled graph, built once with and once without a checkpointer."""
    if checkpoints is None:
        checkpoints = checkpoints_enabled()
    with _graphs_lock:
        if checkpoints not in _graphs:
            saver = None
            if checkpoints:
                from backend.service.checkpoint_store import SqlCipherSaver

                saver = SqlCipherSaver()
            _graphs[checkpoints] = build_graph(saver)
        return _graphs[checkpoints]


__all__ = ["build_graph", "checkpoints_enabled", "get_agent_graph"]
