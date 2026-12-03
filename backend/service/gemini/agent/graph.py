"""Build the async LangGraph agent used by ChatServicer.

Two shapes, chosen by AGENT_MODE:

- ``single`` (default): assistant -> tools -> assistant, with every tool.
- ``supervisor``: router -> handoff -> notes/tasks/search specialist, each
  with its own tools, or the tool-less web node, -> next handoff or END.

AGENT_CHECKPOINTS=1 compiles the graph with the encrypted SqlCipherSaver so
the graph state is saved per conversation.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from backend.service.gemini.agent.nodes import ASSISTANT, AgentSpec, make_agent_node
from backend.service.gemini.agent.routing import route_after_gemini
from backend.service.gemini.agent.state import AgentState
from backend.service.gemini.tools import build_tools


async def _run_tools_sequentially(
    state: AgentState,
    config: RunnableConfig,
    tool_node: ToolNode,
) -> dict[str, Any]:
    """Run the requested tools one after another: A, then B, then C."""
    messages = state.get("messages", [])
    if not messages or not isinstance(messages[-1], AIMessage):
        raise ValueError("Gemini graph expected a tool-call message.")

    tool_request = messages[-1]
    results = []
    for call in tool_request.tool_calls:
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


def build_graph(mode: str = "single", checkpointer=None):
    """Compile the agent graph for `mode` ("single" or "supervisor")."""
    builder = StateGraph(AgentState)
    if mode == "single":
        builder.add_node("assistant", make_agent_node(ASSISTANT))
        builder.add_node("tools", _tools_node(ASSISTANT))
        builder.add_edge(START, "assistant")
        builder.add_conditional_edges(
            "assistant", route_after_gemini, {"tools": "tools", END: END}
        )
        builder.add_edge("tools", "assistant")
    elif mode == "supervisor":
        from backend.service.gemini.agent import supervisor, web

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
        for name, spec in supervisor.SPECIALIST_SPECS.items():
            builder.add_node(name, make_agent_node(spec))
            builder.add_node(f"{name}_tools", _tools_node(spec))
            builder.add_conditional_edges(
                name, supervisor.after_specialist,
                {f"{name}_tools": f"{name}_tools", "handoff": "handoff", END: END},
            )
            builder.add_edge(f"{name}_tools", name)
    else:
        raise ValueError(f"Unknown AGENT_MODE {mode!r}; use 'single' or 'supervisor'.")
    return builder.compile(checkpointer=checkpointer)


def agent_mode() -> str:
    return os.environ.get("AGENT_MODE", "single").strip().lower() or "single"


def checkpoints_enabled() -> bool:
    return os.environ.get("AGENT_CHECKPOINTS", "0").strip().lower() in {"1", "true", "yes"}


_graphs: dict[tuple[str, bool], Any] = {}
_graphs_lock = threading.Lock()


def get_agent_graph(checkpoints: bool | None = None):
    """The compiled graph for the current settings, built once per shape."""
    if checkpoints is None:
        checkpoints = checkpoints_enabled()
    key = (agent_mode(), checkpoints)
    with _graphs_lock:
        if key not in _graphs:
            saver = None
            if checkpoints:
                from backend.service.checkpoint_store import SqlCipherSaver

                saver = SqlCipherSaver()
            _graphs[key] = build_graph(key[0], saver)
        return _graphs[key]


__all__ = ["build_graph", "checkpoints_enabled", "get_agent_graph"]
