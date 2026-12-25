"""A turn records its own shape: agents, model calls and tools, with no code of
their own in the features (spans.py)."""

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.chat.test_chat_stream import (  # noqa: F401  (fixture)
    _chunk, _Context, _GeminiClient, _request, _tool_call_chunk, chat_setup,
)
from backend.chat.test_turn_logging import SECRET, with_usage
from backend.llm import usage as usage_module
from backend.llm.graph import graph
from shared_common.common import spans

ROOT = Path(__file__).resolve().parents[2]


def record(chat_setup, client, **request):
    _, token, conversation_id, handler_for = chat_setup
    with spans.recording("turn") as rec:
        events = list(handler_for(client).unary_stream(
            _request(conversation_id, mode="message", **request), _Context(token)))
    return rec, events


def under(rec, parent):
    return [s for s in rec.spans if s.parent == parent.id]


def test_a_turn_with_a_tool_records_its_shape(chat_setup):
    rec, _ = record(chat_setup, _GeminiClient([], calls=[
        [with_usage(_tool_call_chunk("list_notes"), 120, 8)],
        [_chunk("Here "), with_usage(_chunk("they are."), 300, 15)],
    ]), message=f"show my notes {SECRET}")
    # Records runs inside this test's process, so its own steps show too.
    top = [s for s in under(rec, rec.spans[0]) if s.name != "open_db"]
    assert [(s.name, s.kind) for s in top] == [
        ("router", "agent"), ("notes", "agent"), ("list_notes", "tool"), ("notes", "agent")]
    assert all(s.ok for s in rec.spans)
    calls = [s for s in rec.spans if s.kind == "generation"]
    assert [rec.spans[c.parent].name for c in calls] == ["router", "notes", "notes"]
    last = calls[-1].attrs
    assert {k: last[k] for k in ("agent", "model", "tokens_in", "tokens_out", "call")} == {
        "agent": "notes", "model": "test-model", "tokens_in": 300, "tokens_out": 15, "call": 2}
    assert last["first_ms"] >= 0
    assert SECRET not in repr([(s.name, s.attrs) for s in rec.spans])


def test_a_tool_that_answers_an_error_is_marked_failed(chat_setup):
    rec, _ = record(chat_setup, _GeminiClient([], calls=[
        [_tool_call_chunk("update_note", note_id=999, title="x", content="y")],
        [_chunk("That note is gone.")],
    ]))
    [tool] = [s for s in rec.spans if s.kind == "tool"]
    assert (tool.name, tool.ok) == ("update_note", False)


def test_a_tool_that_raises_is_closed_and_failed(chat_setup, monkeypatch):
    from backend.llm import gemini_chat

    def boom(*args, **kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(gemini_chat, "dispatch_tool_call", boom)
    rec, events = record(chat_setup, _GeminiClient([], calls=[[_tool_call_chunk("list_notes")]]))
    assert events[-1].WhichOneof("payload") == "error"
    [tool] = [s for s in rec.spans if s.kind == "tool"]
    assert tool.end is not None and tool.ok is False


def test_a_model_call_that_breaks_is_failed(chat_setup):
    rec, _ = record(chat_setup, _GeminiClient([_chunk("par")], failure=RuntimeError("boom")))
    calls = [s for s in rec.spans if s.kind == "generation"]
    assert calls[-1].ok is False and "tokens_in" not in calls[-1].attrs


def test_a_stop_in_the_middle_of_a_call_closes_every_span(chat_setup):
    _, token, conversation_id, handler_for = chat_setup
    context = _Context(token)
    with spans.recording("turn") as rec:
        events = handler_for(_GeminiClient([_chunk("one "), _chunk("two "), _chunk("three")])
                             ).unary_stream(_request(conversation_id, mode="message"), context)
        for event in events:
            if event.WhichOneof("payload") == "chunk":
                break
        events.close()  # what a cancelled reader does
    assert all(s.end is not None for s in rec.spans)
    assert [s.ok for s in rec.spans if s.kind == "generation"] == [False]


def test_every_graph_node_is_traced(monkeypatch):
    traced = []
    real = graph._add_node

    def noting(builder, name, node):
        traced.append(name)
        real(builder, name, node)

    monkeypatch.setattr(graph, "_add_node", noting)
    nodes = set(graph.build_graph().get_graph().nodes) - {"__start__", "__end__"}
    tools = {name for name in nodes if name.endswith("_tools")}
    assert nodes - tools - set(graph.UNTRACED) == set(traced)
    assert "router" in traced and "documents" in traced


def test_only_the_metered_client_makes_model_calls():
    """A call that goes round it would be missing from the usage and the trace."""
    known = {"backend/llm/usage.py", "backend/llm/gemini_keys.py", "backend/llm/fake_async.py"}
    stray = []
    for path in (ROOT / "backend" / "llm").rglob("*.py"):
        name = str(path.relative_to(ROOT))
        if path.name.startswith("test_") or name in known:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr.startswith("generate_content")
                    and "gemini_aio" not in ast.unparse(node.func)):
                stray.append(f"{name}: {ast.unparse(node.func)}")
    # The old synchronous run_turn, which the app does not use.
    assert sorted(stray) == [
        "backend/llm/gemini_chat.py: gemini_client.models.generate_content",
        "backend/llm/gemini_chat.py: gemini_client.models.generate_content_stream"]


@pytest.mark.asyncio
async def test_the_weather_request_is_a_step(monkeypatch):
    import httpx

    from backend.llm import weather

    monkeypatch.setattr(weather, "_transport",
                        httpx.MockTransport(lambda request: httpx.Response(500)))
    with spans.recording("turn") as rec:
        with pytest.raises(weather.WeatherError):
            await weather._get("https://example.test/v1", {"name": SECRET})
    assert [(s.name, s.ok) for s in rec.spans[1:]] == [("weather_request", False)]


def test_cached_and_thinking_tokens_are_kept_apart():
    """Part of what went in and of what came out, not on top of them."""
    async def call(usage):
        client = usage_module.metered(SimpleNamespace(models=_Stream(
            with_usage(_chunk("Hi."), 5000, 10, thoughts=30, cached=4096))), usage)
        async for _ in await client.models.generate_content_stream(model="test-model"):
            pass

    usage = usage_module.TurnUsage()
    with spans.recording("turn") as rec:
        asyncio.run(call(usage))
    assert (usage.tokens_in, usage.tokens_cached, usage.tokens_out) == (5000, 4096, 40)
    assert {k: rec.spans[1].attrs[k] for k in ("tokens_in", "tokens_cached", "tokens_out",
                                               "tokens_thinking")} == {
        "tokens_in": 5000, "tokens_cached": 4096, "tokens_out": 40, "tokens_thinking": 30}


class _Stream:
    def __init__(self, *chunks):
        self.chunks = chunks

    async def generate_content_stream(self, **_):
        async def chunks():
            for chunk in self.chunks:
                yield chunk
        return chunks()
