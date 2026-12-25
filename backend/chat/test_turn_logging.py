"""Every chat turn ends with one summary log line: how it ended, how long it
took, how many model calls and tokens it used and which tools ran. Never text."""

import logging
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from backend.chat.test_chat_stream import (  # noqa: F401  (fixture)
    _chunk, _Context, _GeminiClient, _request, _tool_call_chunk, chat_setup,
)

SECRET = "zebra-umbrella-7731"  # must never reach a log line


def with_usage(chunk, prompt, output, thoughts=None, cached=None):
    chunk.usage_metadata = SimpleNamespace(prompt_token_count=prompt, candidates_token_count=output,
                                           thoughts_token_count=thoughts,
                                           cached_content_token_count=cached)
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


def test_thinking_tokens_count_as_output(chat_setup, caplog):
    client = _GeminiClient([], calls=[
        [with_usage(_tool_call_chunk("list_notes"), 120, 8, thoughts=50)],
        # A stream repeats its running totals: only the last report counts. One
        # that has only thought so far has no candidates yet.
        [with_usage(_chunk("Here "), 300, None, thoughts=40),
         with_usage(_chunk("they are."), 300, 15, thoughts=70)],
    ])
    _, line = run(chat_setup, client, caplog)

    assert (line.turn["tokens_in"], line.turn["tokens_out"]) == (420, 143)
    steps = [r.step for r in caplog.records if getattr(r, "step", {}).get("agent") == "notes"]
    assert [step["tokens_out"] for step in steps] == [58, 85]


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

    from backend.chat import chat_service

    class Context:
        async def abort(self, code, details):
            raise RuntimeError("aborted")

    with caplog.at_level(logging.DEBUG), pytest.raises(RuntimeError):
        asyncio.run(chat_service._abort_invalid(Context(), ValueError(f"bad value {SECRET}")))
    assert "ValueError" in caplog.text and SECRET not in caplog.text


# ---------- The agent's flow: one line per model call and per tool call ----------

def test_a_turn_logs_its_flow_step_by_step(chat_setup, caplog):
    client = _GeminiClient([], calls=[
        [with_usage(_tool_call_chunk("list_notes"), 120, 8)],
        [_chunk("Here "), with_usage(_chunk("they are."), 300, 15)],
    ])
    _, line = run(chat_setup, client, caplog)
    flow = [r.getMessage() for r in caplog.records if r.getMessage().startswith(("Agent ", "Tool "))]
    assert [step.split(" ms=")[0] for step in flow] == [
        "Agent router call=1",
        "Agent notes call=1",
        "Tool list_notes ok",
        "Agent notes call=2",
    ]
    assert flow[0].endswith("next=transfer_to_notes")
    assert "tokens=120/8" in flow[1] and flow[1].endswith("next=list_notes")
    assert "tokens=300/15" in flow[3] and flow[3].endswith("next=answer")
    steps = [r.step for r in caplog.records if hasattr(r, "step")]
    assert steps[1] == {"agent": "notes", "call": 1, "ms": steps[1]["ms"], "tokens_in": 120,
                        "tokens_out": 8, "finish": steps[1]["finish"], "next": ["list_notes"]}


def test_a_tool_that_returns_an_error_is_logged_as_error_without_its_text(chat_setup, caplog):
    client = _GeminiClient([], calls=[
        [_tool_call_chunk("delete_note", note_id=999)],  # an id never seen this turn
        [_chunk("I could not find that note.")],
    ])
    run(chat_setup, client, caplog)
    tools = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Tool ")]
    assert [t.split(" ms=")[0] for t in tools] == ["Tool delete_note error"]
    assert "999" not in caplog.text and "list_notes first" not in caplog.text


def test_no_user_text_reaches_the_logs_when_stop_is_claimed(chat_setup, caplog):
    import asyncio

    import grpc

    from backend.generated import chat_pb2
    from backend.internal_auth import InternalInterceptor
    from backend.chat.chat_service import ChatServicer

    _, token, conversation_id, _ = chat_setup
    servicer = ChatServicer()
    details = type("Details", (), {"method": "/chat.ChatService/ClaimStop"})()

    async def continuation(_details):
        return grpc.unary_unary_rpc_method_handler(servicer.ClaimStop)

    async def claim(conversation):
        handler = await InternalInterceptor().intercept_service(continuation, details)
        request = chat_pb2.ClaimStopRequest(
            conversation_id=conversation, request_id=f"r-{SECRET}")
        return await handler.unary_unary(request, _Context(token))

    with caplog.at_level(logging.DEBUG):
        assert asyncio.run(claim(conversation_id)).outcome == "claimed"
        with pytest.raises(Exception):
            asyncio.run(claim(conversation_id + 999))  # NOT_FOUND
    assert "ClaimStop claimed" in caplog.text
    assert SECRET not in caplog.text


@pytest.mark.parametrize("fails", [False, True])
def test_no_user_text_reaches_the_logs_when_the_service_saves_a_stop(
    chat_setup, caplog, monkeypatch, fails,
):
    from backend.chat import db

    user_id, token, conversation_id, handler_for = chat_setup
    if fails:
        def broken(*args, **kwargs):
            raise ValueError(f"cannot save {SECRET}")
        monkeypatch.setattr(db, "save_conversation", broken)
    client = _GeminiClient([_chunk(f"Partial {SECRET}"), _chunk("ignored")])
    context = _Context(token)
    with caplog.at_level(logging.DEBUG):
        events = handler_for(client).unary_stream(
            _request(conversation_id, message=f"Hello {SECRET}"), context)
        next(events)
        next(events)
        db.claim_stop(user_id, conversation_id, "request-1")
        context.cancel()
        assert list(events) == []
    # Chat refuses the failed save as INVALID_ARGUMENT, never with its text.
    expected = ("Stop save failed: INVALID_ARGUMENT" if fails
                else "Stop saved by the turn: saved")
    assert expected in caplog.text
    assert SECRET not in caplog.text
