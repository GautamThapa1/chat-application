"""Every chat turn ends with one summary log line: how it ended, how long it
took, how many model calls and tokens it used and which tools ran. Never text."""

import logging
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from backend.service.test_chat_stream import (  # noqa: F401  (fixture)
    _chunk, _Context, _GeminiClient, _request, _tool_call_chunk, chat_setup,
)

SECRET = "zebra-umbrella-7731"  # must never reach a log line


def with_usage(chunk, prompt, output):
    chunk.usage_metadata = SimpleNamespace(prompt_token_count=prompt, candidates_token_count=output)
    return chunk


def run(chat_setup, client, caplog, **request):
    _, token, conversation_id, handler_for = chat_setup
    with caplog.at_level(logging.INFO):
        events = list(handler_for(client).unary_stream(
            _request(conversation_id, mode="message", **request), _Context(token)))
    turns = [r for r in caplog.records if r.getMessage().startswith("Turn ")]
    assert len(turns) == 1, [r.getMessage() for r in caplog.records]
    return events, turns[0]


def test_a_finished_turn_logs_its_outcome_cost_and_tools(chat_setup, caplog):
    client = _GeminiClient([], calls=[
        [with_usage(_tool_call_chunk("list_notes"), 120, 8)],
        [_chunk("Here "), with_usage(_chunk("they are."), 300, 15)],
    ])
    _, line = run(chat_setup, client, caplog, message=f"show my notes {SECRET}")

    turn = line.turn
    assert turn["outcome"] == "completed" and turn["mode"] == "message"
    # The router's hand-off is a model call too (the fake answers it itself).
    assert turn["model_calls"] == 3
    assert (turn["tokens_in"], turn["tokens_out"]) == (420, 23)
    assert turn["tools"] == ["list_notes"]
    assert turn["ms"] >= 0
    assert line.getMessage().startswith("Turn completed mode=message ms=")
    assert all(SECRET not in r.getMessage() for r in caplog.records)


def test_a_failed_turn_logs_error(chat_setup, caplog):
    client = _GeminiClient([_chunk("par")], failure=RuntimeError("boom"))
    events, line = run(chat_setup, client, caplog)
    assert events[-1].WhichOneof("payload") == "error"
    assert line.turn["outcome"] == "error"


def test_a_rate_limited_turn_logs_rate_limited(chat_setup, caplog):
    failure = genai_errors.APIError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    client = _GeminiClient([], failure=failure)
    with pytest.raises(Exception):
        run(chat_setup, client, caplog)
    turns = [r for r in caplog.records if r.getMessage().startswith("Turn ")]
    assert [t.turn["outcome"] for t in turns] == ["rate_limited"]


# ---------- Privacy guard: no user text in any log line ----------

def test_no_user_text_reaches_the_logs_in_a_turn_with_tools(chat_setup, caplog):
    client = _GeminiClient([], calls=[
        [_tool_call_chunk("save_note", title=f"Note {SECRET}", content=f"Body {SECRET}")],
        [_tool_call_chunk("create_task", title=f"Task {SECRET}")],
        [_tool_call_chunk("save_memory", title=f"Memory {SECRET}", content=f"Fact {SECRET}")],
        [_chunk(f"Saved {SECRET}.")],
    ])
    _, token, conversation_id, handler_for = chat_setup
    with caplog.at_level(logging.DEBUG):
        events = list(handler_for(client).unary_stream(
            _request(conversation_id, mode="message", message=f"remember {SECRET}"),
            _Context(token)))
    assert events[-1].WhichOneof("payload") == "completed"
    assert SECRET in events[-1].completed.full_text, "the turn really used the marker"
    assert SECRET not in caplog.text


def test_a_rejected_request_logs_the_error_type_not_its_text(caplog):
    import asyncio

    from backend.service import chat_service

    class Context:
        async def abort(self, code, details):
            raise RuntimeError("aborted")

    with caplog.at_level(logging.DEBUG), pytest.raises(RuntimeError):
        asyncio.run(chat_service._abort_invalid(Context(), ValueError(f"bad value {SECRET}")))
    assert "ValueError" in caplog.text and SECRET not in caplog.text
