"""Gemini node: invoke Google GenAI and adapt function calls for ToolNode."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from google.genai import types
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.config import get_stream_writer
from langchain_core.runnables import RunnableConfig

from backend.llm.adapter import (
    gemini_content_to_ai_message,
    tool_messages_to_gemini_content,
)
from backend.llm import document_tools, flow
from backend.llm.citations import render_citations
from backend.llm.graph import task_snapshot
from backend.llm.graph.state import AgentState
from backend.llm.turn_control import claims_a_card
from backend.llm.config import (
    MAX_TOOL_ROUNDS,
)
from shared_common.common import spans

logger = logging.getLogger(__name__)

# Shown when a model call brings no text and no tool call, twice, or once for
# a blocked prompt. The turn is saved with it rather than failing.
EMPTY_REPLY = "I couldn't produce an answer to that. Please rephrase it or try again."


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
    stream: Any, writer, separator: str = "", info: dict | None = None
) -> tuple[types.Content, list[Any], str, Any]:
    """Returns everything Gemini sends in streamed response's content part.

    `separator` goes before the first text chunk, so a second agent's reply
    starts a new paragraph after the first one's. Thought parts are kept in
    the content but never streamed as reply text. `info`, if given, receives
    the prompt's block reason and the number of thought parts.
    """
    parts: list[Any] = []
    function_calls: list[Any] = []
    text_chunks: list[str] = []
    finish_reason = None

    try:
        async for chunk in stream:
            finish_reason = _finish_reason(chunk) or finish_reason
            if info is not None:
                feedback = getattr(chunk, "prompt_feedback", None)
                blocked = getattr(feedback, "block_reason", None)
                if blocked:
                    info["block_reason"] = blocked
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
    if info is not None:
        info["parts"] = len(parts)
        info["thought_parts"] = sum(1 for part in parts if part.thought)
    return content, function_calls, "".join(text_chunks), finish_reason


async def stream_model_call(
    app_context, *, contents, config, writer, separator: str = "", agent: str = "agent"
) -> tuple[types.Content, list[Any], str, Any, bool]:
    """One streamed model call, made once more if it brings nothing.

    Returns what `_content_from_stream` does, plus `empty`: True when no try
    gave text or a tool call, so the caller answers with EMPTY_REPLY. A blocked
    prompt is not tried again. An empty try streams nothing, so a retry never
    repeats text. The log names counts and reasons only, never text.

    A try that times out before streaming anything is also made once more:
    the SDK retries only HTTP 503, and one request with no answer in 60 s
    failed a whole turn (seen live). A try that already streamed text is not
    repeated. The turn's own deadline arrives as CancelledError, not here.
    """
    attempts = 2
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            app_context["control"].checkpoint()  # no new model call after Stop
        info: dict[str, Any] = {}
        streamed = []

        def counting_writer(event):
            streamed.append(event)
            writer(event)

        started, before = time.monotonic(), flow.usage_now(app_context)
        try:
            stream = await app_context["gemini_aio"].models.generate_content_stream(
                model=app_context["model"], contents=contents, config=config,
            )
            content, calls, text, finish_reason = await _content_from_stream(
                stream, counting_writer, separator, info
            )
            flow.model_step(app_context, agent, started, before, finish_reason, calls,
                            empty=not (calls or text.strip()))
        except TimeoutError:
            if streamed or attempt == attempts:
                raise
            logger.warning("Gemini request timed out (attempt %d of %d); trying again.",
                           attempt, attempts)
            continue
        if calls or text.strip():
            return content, calls, text, finish_reason, False
        blocked = info.get("block_reason")
        logger.warning(
            "Gemini returned no text or tool call (attempt %d of %d; finish: %s; "
            "blocked: %s; parts: %d, thought parts: %d).",
            attempt, attempts, finish_reason, blocked,
            info.get("parts", 0), info.get("thought_parts", 0),
        )
        if blocked:
            break
    return content, calls, text, finish_reason, True


# Agents whose text is shown once, after code has checked it.
HELD_AGENTS = ("news", "trackers", "books", "journal", "documents")


def _held(writer):
    """A writer that keeps the model's text instead of streaming it, so code can
    write the citations first (the news specialist), and the text so far."""
    held: list[str] = []

    def hold(event):
        if event.get("kind") == "chunk":
            held.append(event["text"])
        else:
            writer(event)

    return hold, held


def _release(held: list[str], separator: str, control, writer) -> str:
    """Show the held text once, with its [n] turned into links (or dropped) and
    every other link removed; returns what was shown."""
    raw = "".join(held)
    raw = raw[len(separator):] if separator and raw.startswith(separator) else raw
    body = render_citations(raw, control.news_sources)
    if not body:
        return ""
    writer({"kind": "chunk", "text": separator + body})
    return separator + body


_TO_THE_MODEL = re.compile(r"\s+(?:Ask|Make no call|Tell|Say|Do not)\b.*", re.DOTALL)


def _release_card_text(kind: str, errors: list, held: list[str], separator: str,
                       control, writer) -> str:
    """Show a card specialist's held text once (trackers, books). If it points
    at a card but every call of that kind this turn was refused, show what was
    refused instead (the model's instructions to itself cut off), so the user
    is never told a card is waiting that was not made."""
    raw = "".join(held)
    raw = raw[len(separator):] if separator and raw.startswith(separator) else raw
    if (raw and errors and claims_a_card(raw)
            and not control.touched_proposals(kind) and not control.clear_cards):
        reason = _TO_THE_MODEL.sub("", errors[-1]).strip()
        raw = f"Nothing was changed. {reason}"
    if not raw:
        return ""
    writer({"kind": "chunk", "text": separator + raw})
    return separator + raw


def _release_documents(held: list[str], separator: str, control, writer, final: bool) -> str:
    """The documents answer with its citations, or the fixed sentence when
    nothing was found, whatever the model wrote. Words beside a tool call are
    dropped: a later search may still find something."""
    if not final:
        return ""
    fixed = document_tools.no_match_reply(control)
    shown = _release([separator + fixed] if fixed else held, separator, control, writer)
    if shown:
        control.quoted.append(shown.strip())
    return shown


def _release_held(agent: str, held: list[str], separator: str, control, writer,
                  final: bool = True) -> str:
    if agent == "documents":
        return _release_documents(held, separator, control, writer, final)
    if agent == "trackers":
        return _release_card_text("tracker", control.tracker_errors, held, separator,
                                  control, writer)
    if agent == "books":
        return _release_card_text("book", control.book_errors, held, separator,
                                  control, writer)
    if agent == "journal":
        return _release_card_text("journal", control.journal_errors, held, separator,
                                  control, writer)
    return _release(held, separator, control, writer)


NEWS_SOURCE_NOTE = 'From your stored feeds, not live. Say "search the web" for live news.'


def _source_note(agent: str, streamed_text: str, control, writer) -> str:
    """Under a stored-news answer, where it came from, and under a documents
    answer how much was read: written by code, so the model cannot drop or
    reword it."""
    if not streamed_text.strip():
        return ""
    line = {"news": NEWS_SOURCE_NOTE,
            "documents": document_tools.coverage_note(control)}.get(agent)
    if not line:
        return ""
    if agent == "documents":
        control.quoted.append(line)  # it holds a document's title
    note = f"\n\n{line}"
    writer({"kind": "chunk", "text": note})
    return note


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

    request_id = app_context["request_id"]
    messages = list(state.get("messages", []))
    contents = list(state.get("agent_contents", []))
    round_index = state.get("round_index", 0)
    agent_calls = state.get("agent_calls", 0)
    emitted_text = state.get("emitted_text", False)
    handoff_note = state.get("handoff_note", "")

    def configured(base):
        return _with_time(base, control.time_context, handoff_note)

    if spec.name == "tasks" and agent_calls == 0 and not control.task_snapshot:
        # The latest tasks, read now (Task 6b), right after the user's message:
        # Gemini takes a model function call only after a user turn or a
        # function response (seen live: 400 when it came first).
        control.task_snapshot.update(
            snapshot=await asyncio.to_thread(
                task_snapshot.fetch, app_context["user_id"], control),
            at=len(contents))

    def sent(contents):
        """What the model is sent: the tasks snapshot added, never stored."""
        if spec.name != "tasks" or not control.task_snapshot:
            return contents
        return task_snapshot.insert(
            contents, control.task_snapshot["snapshot"], control.task_snapshot["at"])

    pending_tools = _pending_tool_messages(messages)
    if agent_calls == 0:  # this agent's first call of the turn streams
        separator = "\n\n" if emitted_text else ""
        model_writer, held = _held(writer) if spec.name in HELD_AGENTS else (writer, None)
        content, calls, streamed_text, finish_reason, empty = await stream_model_call(
            app_context, contents=sent(contents), config=configured(spec.tool_config),
            writer=model_writer, separator=separator, agent=spec.name,
        )
        if held is not None and not empty:
            streamed_text = _release_held(spec.name, held, separator, control, writer,
                                          final=not calls)
            empty = not (calls or streamed_text)
        if empty:
            spans.score("reply_not_empty", False)
            streamed_text, finish_reason = separator + EMPTY_REPLY, None
            writer({"kind": "chunk", "text": streamed_text})
        emitted_text = emitted_text or bool(streamed_text)
        if not calls:  # no tool requested: this is the answer
            note = _incomplete_note(finish_reason)
            if note:
                note = f"\n\n{note}" if streamed_text else note
                writer({"kind": "chunk", "text": note})
                streamed_text += note
                emitted_text = True
            if not empty:
                streamed_text += _source_note(spec.name, streamed_text, control, writer)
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

        function_response_content, _ = tool_messages_to_gemini_content(pending_tools)
        contents.append(function_response_content)

        # Once the tool rounds ran out, the next call has no tools.
        no_tools = round_index > MAX_TOOL_ROUNDS
        if spec.name in ("news", "documents"):  # a cited answer, shown only when whole
            writer({"kind": "status", "step": "writing"})
        generation_config = spec.final_config if no_tools else spec.tool_config
        separator = "\n\n" if emitted_text else ""
        model_writer, held = _held(writer) if spec.name in HELD_AGENTS else (writer, None)
        content, calls, streamed_text, finish_reason, empty = await stream_model_call(
            app_context, contents=sent(contents), config=configured(generation_config),
            writer=model_writer, separator=separator, agent=spec.name,
        )
        if held is not None and not empty:
            streamed_text = _release_held(spec.name, held, separator, control, writer,
                                          final=not calls)
            empty = not (calls or streamed_text)
        if empty:
            spans.score("reply_not_empty", False)
            streamed_text, finish_reason = separator + EMPTY_REPLY, None
            writer({"kind": "chunk", "text": streamed_text})

        if not calls:
            note = _incomplete_note(finish_reason)
            if note:
                extra = f"\n\n{note}"
                writer({"kind": "chunk", "text": extra})
                streamed_text += extra
            if not empty:
                streamed_text += _source_note(spec.name, streamed_text, control, writer)
            return {
                "messages": [AIMessage(content=streamed_text)],
                "agent_contents": contents,
                "agent_calls": agent_calls + 1,
                "round_index": round_index,
                "emitted_text": emitted_text or bool(streamed_text),
            }

        if no_tools:
            raise ValueError("Gemini attempted a tool call when no tools were offered.")
        # Text sent alongside a later tool call was streamed above.
        emitted_text = emitted_text or bool(streamed_text)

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


__all__ = ["AgentSpec", "app_context_from", "make_agent_node"]
