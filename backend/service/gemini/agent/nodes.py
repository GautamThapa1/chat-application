"""Gemini node: invoke Google GenAI and adapt function calls for ToolNode."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from google.genai import types
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.config import get_stream_writer
from langchain_core.runnables import RunnableConfig

from backend.service.gemini.adapter import (
    gemini_content_to_ai_message,
    tool_messages_to_gemini_content,
)
from backend.service.gemini.agent.state import AgentState
from backend.service.gemini.config import (
    FINAL_RESPONSE_CONFIG,
    MAX_TOOL_CALLS_PER_ROUND,
    MAX_TOOL_ROUNDS,
    TOOL_CONFIG,
)
from backend.service.gemini.tools.registry import ALL_TOOL_NAMES


@dataclass(frozen=True)
class AgentSpec:
    """One agent: its name, its prompt and tools, and its no-tools config."""

    name: str
    tool_names: tuple[str, ...]
    tool_config: types.GenerateContentConfig  # system prompt + its tools
    final_config: types.GenerateContentConfig  # system prompt, no tools


def _pending_tool_messages(messages: list[Any]) -> list[ToolMessage]:
    """Return ToolMessages produced after the most recent tool-call AIMessage.

    [
    ToolMessage(
        content="Sunny",
        tool_call_id="1",
        name="get_weather"
    ),

    ToolMessage(
        content="25°C",
        tool_call_id="2",
        name="get_temperature"
    )
    ]

    """
    last_tool_request_index = -1
    for index, message in enumerate(messages):
        if isinstance(message, AIMessage) and message.tool_calls:
            last_tool_request_index = index

    if last_tool_request_index < 0:
        return []

    return [
        message
        for message in messages[last_tool_request_index + 1 :]
        if isinstance(message, ToolMessage)
    ]


def _incomplete_note(finish_reason: Any) -> str:
    """A visible note for a reply the model did not finish, else ""."""
    if finish_reason in (
        None,
        types.FinishReason.STOP,
        types.FinishReason.FINISH_REASON_UNSPECIFIED,
    ):
        return ""
    if finish_reason == types.FinishReason.MAX_TOKENS:
        return "[This reply was cut off at the length limit.]"
    return "[This reply was stopped early and may be incomplete.]"


def _finish_reason(response: Any) -> Any:
    candidates = response.candidates or []
    return getattr(candidates[0], "finish_reason", None) if candidates else None


def _with_time(
    config: types.GenerateContentConfig, time_context: str, handoff_note: str = ""
):
    extra = []
    if handoff_note:
        extra.append(
            "\n# Your assignment\nThe coordinator handed this request to you. "
            "Do only this part; other assistants handle the rest:\n" + handoff_note
        )
    if time_context:
        extra.append(time_context)
    if not extra:
        return config
    instruction = "\n".join([config.system_instruction, *extra])
    return config.model_copy(update={"system_instruction": instruction})


def app_context_from(config: RunnableConfig) -> dict[str, Any]:
    app_context = config.get("configurable", {}).get("app_context")
    if not isinstance(app_context, dict):
        raise RuntimeError("Missing application context for the Gemini graph.")
    return app_context


async def _content_from_stream(
    stream: Any, writer, separator: str = ""
) -> tuple[types.Content, list[Any], str, Any]:
    """Returns everything Gemini sends in streamed response's content part.

    `separator` goes before the first text chunk, so a second agent's reply
    starts a new paragraph after the first one's. Thought parts are kept in
    the content but never streamed as reply text.
    """
    parts: list[Any] = []
    function_calls: list[Any] = []
    text_chunks: list[str] = []
    finish_reason = None

    try:
        async for chunk in stream:
            finish_reason = _finish_reason(chunk) or finish_reason
            candidates = chunk.candidates or []
            if not candidates or candidates[0].content is None:
                continue
            for part in candidates[0].content.parts or []:
                parts.append(part)
                if part.function_call is not None:
                    function_calls.append(part.function_call)
                elif part.text and not part.thought:
                    chunk_text = part.text
                    if not text_chunks and separator:
                        chunk_text = separator + chunk_text
                    text_chunks.append(chunk_text)
                    writer({"kind": "chunk", "text": chunk_text})
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            await aclose()

    content = types.Content(role="model", parts=parts)
    return content, function_calls, "".join(text_chunks), finish_reason


def _without_confirmation_request(text: str) -> str:
    """The reply minus any sentence in which the model asks for the phrase itself."""
    pieces = re.split(r"((?<=[.!?])[ \t]+|\n+)", text)  # sentences and separators
    kept = [
        sentence + separator
        for sentence, separator in zip(pieces[::2], [*pieces[1::2], ""])
        if "confirm clear " not in sentence.lower()
    ]
    return "".join(kept).strip()


def make_agent_node(spec: AgentSpec):
    """A Gemini node for one agent: stream its first call, then loop with tools."""

    async def agent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _agent_step(spec, state, config)

    agent_node.__name__ = f"{spec.name}_node"
    return agent_node


async def _agent_step(spec: AgentSpec, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Make the active agent's next Gemini call.

    - If tools are requested, convert the function calls into LangChain
      messages for ToolNode.
    - If not, the text is this agent's final answer.
    """
    writer = get_stream_writer()
    app_context = app_context_from(config)
    control = app_context["control"]
    control.checkpoint()  # no new model call after Stop

    gemini_aio = app_context["gemini_aio"]
    model = app_context["model"]
    request_id = app_context["request_id"]
    messages = list(state.get("messages", []))
    contents = list(state.get("agent_contents", []))
    round_index = state.get("round_index", 0)
    agent_calls = state.get("agent_calls", 0)
    emitted_text = state.get("emitted_text", False)
    handoff_note = state.get("handoff_note", "")

    def configured(base):
        return _with_time(base, control.time_context, handoff_note)

    pending_tools = _pending_tool_messages(messages)
    if agent_calls == 0:  # this agent's first call of the turn streams
        stream = await gemini_aio.models.generate_content_stream(
            model=model,
            contents=contents,
            config=configured(spec.tool_config),
        )
        content, calls, streamed_text, finish_reason = await _content_from_stream(
            stream, writer, "\n\n" if emitted_text else ""
        )
        emitted_text = emitted_text or bool(streamed_text)
        if not calls:  # no tool requested: this is the answer
            note = _incomplete_note(finish_reason)
            if note:
                note = f"\n\n{note}" if streamed_text else note
                writer({"kind": "chunk", "text": note})
                streamed_text += note
                emitted_text = True
            return {
                "messages": [AIMessage(content=streamed_text)],
                "agent_contents": contents,
                "agent_calls": agent_calls + 1,
                "round_index": round_index,
                "emitted_text": emitted_text,
            }
    else:  # a later call, after this agent's tools ran
        if not pending_tools:
            raise ValueError("Gemini graph expected tool results before the next model call.")

        function_response_content, confirmation_prompt = (
            tool_messages_to_gemini_content(pending_tools)
        )
        contents.append(function_response_content)

        # A confirmation request is returned without tools enabled, matching
        # the existing clear_notes/clear_tasks confirmation flow.
        generation_config = (
            spec.final_config if confirmation_prompt else spec.tool_config
        )
        stream = await gemini_aio.models.generate_content_stream(
            model=model,
            contents=contents,
            config=configured(generation_config),
        )
        # A confirmation reply is held back until the model's own wording of
        # the request is removed, so the user sees the phrase only once.
        content, calls, streamed_text, finish_reason = await _content_from_stream(
            stream,
            (lambda _: None) if confirmation_prompt else writer,
            "\n\n" if emitted_text and not confirmation_prompt else "",
        )

        if not calls:
            if not streamed_text.strip():
                raise ValueError("Gemini returned an empty tool response.")
            note = _incomplete_note(finish_reason)
            if confirmation_prompt:
                # The runner adds the prompt itself, after every agent is done.
                parts = [_without_confirmation_request(streamed_text), note]
                streamed_text = "\n\n".join(part for part in parts if part)
                if streamed_text:
                    if emitted_text:
                        streamed_text = f"\n\n{streamed_text}"
                    writer({"kind": "chunk", "text": streamed_text})
            elif note:
                extra = f"\n\n{note}"
                writer({"kind": "chunk", "text": extra})
                streamed_text += extra
            return {
                "messages": [AIMessage(content=streamed_text)],
                "agent_contents": contents,
                "agent_calls": agent_calls + 1,
                "round_index": round_index,
                "emitted_text": emitted_text or bool(streamed_text),
            }

        if confirmation_prompt:
            raise ValueError("Gemini attempted another tool call during a confirmation response.")
        # Text sent alongside a later tool call was streamed above.
        emitted_text = emitted_text or bool(streamed_text)

    if len(calls) > MAX_TOOL_CALLS_PER_ROUND:
        raise ValueError("Gemini requested too many tools at once.")
    if round_index >= MAX_TOOL_ROUNDS:
        raise ValueError("Gemini exceeded the maximum tool-call rounds.")

    contents.append(content)
    ai_message = gemini_content_to_ai_message(
        content,
        calls,
        request_id=request_id,
        round_index=round_index,
    )
    return {
        "messages": [ai_message],
        "agent_contents": contents,
        "agent_calls": agent_calls + 1,
        "round_index": round_index + 1,
        "emitted_text": emitted_text,
    }


# The single agent used when AGENT_MODE is not "supervisor": every tool.
ASSISTANT = AgentSpec(
    name="assistant",
    tool_names=tuple(ALL_TOOL_NAMES),
    tool_config=TOOL_CONFIG,
    final_config=FINAL_RESPONSE_CONFIG,
)


__all__ = ["ASSISTANT", "AgentSpec", "app_context_from", "make_agent_node"]
