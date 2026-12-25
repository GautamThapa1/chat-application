"""Create LangGraph tools that delegate to the existing dispatcher."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from langchain_core.tools import StructuredTool
from langgraph.config import get_stream_writer
from langgraph.prebuilt import ToolRuntime

from backend.llm import gemini_chat as existing_tools
from backend.llm import flow
from backend.llm.schemas import tool_args_schema
from shared_common.common import spans


def make_dispatch_tool(tool_name: str) -> StructuredTool:
    """Wrap one existing dispatcher operation as a LangGraph tool.

    The model-visible argument schema comes from the original Google GenAI
    FunctionDeclaration. Application context and tool-call ID are injected by
    LangGraph and are never exposed as model-supplied arguments.
    """
    declaration = next(
        (
            item
            for item in existing_tools.FUNCTION_DECLARATIONS
            if item.name == tool_name
        ),
        None,
    )
    if declaration is None:
        raise KeyError(f"No existing Gemini tool named {tool_name!r}.")

    def execute_body(runtime: ToolRuntime, arguments: dict[str, Any]):
        """Blocking part of a tool call: database and embeddings."""
        configurable = runtime.config.get("configurable", {})
        app_context = configurable.get("app_context")
        if not isinstance(app_context, dict):
            raise RuntimeError("Missing authenticated application context for tool execution.")

        required_context = {
            "user_id",
            "user_message",
            "history",
            "confirmation_token",
            "gemini_client",
            "control",
        }
        missing = required_context - app_context.keys()
        if missing:
            raise RuntimeError(
                "Incomplete application context for tool execution: "
                + ", ".join(sorted(missing))
            )

        app_context["control"].checkpoint()  # no new tool after Stop
        return existing_tools.dispatch_tool_call(
            tool_name,
            arguments,
            app_context["user_id"],
            user_message=app_context["user_message"],
            history=app_context["history"],
            confirmation_token=app_context["confirmation_token"],
            gemini_client=app_context["gemini_client"],
            idempotency_key=runtime.tool_call_id,
            control=app_context["control"],
        )

    def finish(result, started: float, span) -> str:
        # The flow line: the tool's name and whether it worked, never its text.
        outcome = "error" if isinstance(result.response, dict) and "error" in result.response else "ok"
        span.finish(ok=outcome == "ok")
        flow.tool_step(tool_name, outcome, int((time.monotonic() - started) * 1000))
        # Stream the same ToolResult event the current gRPC service expects.
        # Written on the caller's side, never from the worker thread. Only the
        # browser's copy carries the `browser` fields (a note's text, an undo);
        # the model gets the plain response.
        shown = result.response
        if result.browser:
            shown = {**shown, **result.browser}
        get_stream_writer()(
            {
                "kind": "tool_result",
                "tool": tool_name,
                "result": shown,
            }
        )
        return json.dumps(result.response, ensure_ascii=False, default=str)

    def execute(*, runtime: ToolRuntime, **arguments: Any) -> str:
        started = time.monotonic()
        with spans.step(tool_name, "tool") as span:
            return finish(execute_body(runtime, arguments), started, span)

    async def aexecute(*, runtime: ToolRuntime, **arguments: Any) -> str:
        started = time.monotonic()
        with spans.step(tool_name, "tool") as span:
            return finish(await asyncio.to_thread(execute_body, runtime, arguments), started, span)

    execute.__name__ = f"langgraph_{tool_name}"
    execute.__doc__ = declaration.description or f"Execute {tool_name}."

    aexecute.__name__ = execute.__name__
    aexecute.__doc__ = execute.__doc__

    return StructuredTool.from_function(
        func=execute,
        coroutine=aexecute,
        name=tool_name,
        description=declaration.description or f"Execute {tool_name}.",
        args_schema=tool_args_schema(tool_name),
        infer_schema=False,
    )
