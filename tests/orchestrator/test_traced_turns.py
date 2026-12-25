"""A whole chat turn as Langfuse gets it: real auth and chat servers, a fake
Gemini and a stand-in Langfuse."""

import asyncio
import contextlib
import json
import socket
from types import SimpleNamespace

import grpc
import pytest

from backend.auth import server as auth_server
from backend.auth import store as auth_store
from backend.chat import db, local_users
from backend.chat.chat_service import create_server
from backend.chat.grpc_test_support import ThreadedServer, internal_metadata
from backend.chat.test_chat_stream_integration import _chunk, _Client, _text_response, _tool_call
from backend.generated import auth_pb2, auth_pb2_grpc, chat_pb2, chat_pb2_grpc
from backend.llm.fake_async import as_async_client
from backend.orchestrator import proposals, tracing, turns
from backend.orchestrator.grpc_session import SessionStub
from backend.orchestrator.rpc_spans import AsyncSpans, SyncSpans
from backend.chat import usage_store
from backend.chat.test_turn_logging import with_usage
from shared_common.common import spans
from shared_common.common.log import trace_context
from tests.langfuse_stand_in import Langfuse
from tests.orchestrator.test_chat_titles import Gemini
from tests.records_inprocess import records_stubs

SECRET = "zebra-umbrella-7731"


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def app(tmp_path, monkeypatch):
    """`send(client, ...)` runs one turn as the browser's session and returns its
    events; `langfuse` is what it sent (once `send` is back)."""
    monkeypatch.setenv("DATABASE_KEY", "traced-test-key")
    monkeypatch.setenv("ADMIN_USER_IDS", "")
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setattr(auth_store, "DB_PATH", str(tmp_path / "auth.db"))
    db.init_db()
    auth_store.init_db()
    chat_port, auth_port = _port(), _port()
    servers = [ThreadedServer(lambda: create_server(port=chat_port, host="127.0.0.1")),
               ThreadedServer(lambda: auth_server.create_server(port=auth_port, host="127.0.0.1"))]
    plain = grpc.insecure_channel(f"127.0.0.1:{chat_port}")
    sync_stub = chat_pb2_grpc.ChatServiceStub(grpc.intercept_channel(plain, SyncSpans()))
    monkeypatch.setattr(proposals, "_backend", proposals.ChatBackend(sync_stub))
    with grpc.insecure_channel(f"127.0.0.1:{auth_port}") as channel:
        auth = auth_pb2_grpc.AuthServiceStub(channel)
        user = auth.Register(auth_pb2.RegisterRequest(
            username="traced_user", password="long-enough-1")).user_id
        token = auth.Login(auth_pb2.LoginRequest(
            username="traced_user", password="long-enough-1")).session_token
    local_users.ensure(user, "UTC")  # chat's own row for them
    box = SimpleNamespace(langfuse=Langfuse(), conversation=db.create_conversation(user, "Chat")["id"],
                          user=user)

    def send(client, *, traced=True, stop_after=None, on_title=None, message="Hello",
             request_id="r1", **fields):
        request = chat_pb2.ChatTurnRequest(conversation_id=box.conversation, message=message,
                                           request_id=request_id, **fields)
        tracer = tracing.Tracer(box.langfuse.host, "key", "project", interval=0.05)

        async def go():
            async with grpc.aio.insecure_channel(
                    f"127.0.0.1:{chat_port}", interceptors=[AsyncSpans()]) as chat_channel, \
                    grpc.aio.insecure_channel(
                        f"127.0.0.1:{auth_port}", interceptors=[AsyncSpans()]) as auth_channel:
                stub = chat_pb2_grpc.ChatServiceStub(chat_channel)
                runner = turns.TurnRunner(
                    chat_aio=stub, chat_sync=sync_stub, gemini_client=client,
                    gemini_aio=as_async_client(client), model="test-model", on_title=on_title,
                    tracer=tracer if traced else None, **records_stubs())
                state = SimpleNamespace(grpc_stub=stub, turn_runner=runner,
                                        auth_stub=auth_pb2_grpc.AuthServiceStub(auth_channel))
                events = []

                async def read():
                    stopped = False
                    async with contextlib.aclosing(aiter(
                            SessionStub(state, token).StreamMessage(request))) as stream:
                        async for event in stream:
                            events.append(event)
                            if event.WhichOneof("payload") == stop_after and not stopped:
                                stopped = True
                                await stub.ClaimStop(chat_pb2.ClaimStopRequest(
                                    conversation_id=box.conversation, request_id=request_id),
                                    metadata=internal_metadata(user))
                                asyncio.current_task().cancel()

                try:
                    with trace_context("trace-1"):
                        await asyncio.ensure_future(read())
                except (asyncio.CancelledError, turns.TurnRejected) as exc:
                    events.append(type(exc).__name__)
                await runner.drain()
                return events

        tracer.start()
        events = asyncio.run(go())
        tracer.stop()
        return events

    box.send = send
    yield box
    plain.close()
    for server in servers:
        server.stop()
    box.langfuse.close()


def kinds(events):
    return [e if isinstance(e, str) else e.WhichOneof("payload") for e in events]


def roots(app):
    return [s for s in app.langfuse.spans() if "parentSpanId" not in s]


def test_a_whole_turn_makes_one_trace(app, monkeypatch):
    monkeypatch.setattr(spans, "QUICK_SECONDS", 0)  # a fast computer still shows each step
    events = app.send(_Client([_chunk("Hello "), _chunk("there.")]))
    assert kinds(events)[-1] == "completed"
    [root] = roots(app)
    found = app.langfuse.spans()
    names = [s["name"] for s in found]
    assert {s["traceId"] for s in found} == {root["traceId"]}
    for name in ("auth.AuthenticateSession", "chat.GetTurnContext", "prepare_turn", "router",
                 "model_call", "chat.SaveTurn", "save_turn"):
        assert name in names, name
    parent = {s["spanId"]: s["name"] for s in found}
    above = {s["name"]: parent[s["parentSpanId"]] for s in found if s is not root and
             "parentSpanId" in s}
    assert above["router"] == "chat_turn" and above["model_call"] == "router"
    assert above["chat.SaveTurn"] == "chat_turn"
    have = root["attributes"]
    assert have["langfuse.trace.metadata.mode"] == "message"
    assert have["langfuse.trace.metadata.outcome"] == "completed"
    assert have["langfuse.trace.metadata.log_trace"] == "trace-1"
    assert have["langfuse.observation.metadata.model_calls"] == "1"
    assert int(have["langfuse.observation.metadata.first_ms"]) >= 0
    assert all(s["status"] == {} for s in found)
    assert {s["name"]: s["value"] for s in app.langfuse.scores()} == {
        "reply_not_empty": 1, "tool_errors": 0}


@pytest.mark.parametrize("outcome", ["completed", "stopped", "error", "limited"])
def test_each_ending_is_one_trace_and_the_same_events(app, monkeypatch, outcome):
    fields = {}
    if outcome == "limited":
        monkeypatch.setenv("DAILY_MESSAGE_LIMIT", "1")
        app.send(_Client([_chunk("Hi.")]), traced=False, request_id="first")
    if outcome == "stopped":
        fields["stop_after"] = "chunk"

    def client():
        chunks = [_chunk("One "), _chunk("two.")]
        if outcome == "error":
            return _Client(_breaks(chunks))
        return _Client(chunks)

    plain = app.send(client(), traced=False, request_id="plain", **fields)
    assert app.langfuse.requests == []
    if outcome == "completed":
        monkeypatch.setenv("DAILY_MESSAGE_LIMIT", "0")
    traced = app.send(client(), request_id="traced", **fields)
    assert kinds(traced) == kinds(plain)
    [root] = roots(app)
    assert root["attributes"]["langfuse.trace.metadata.outcome"] == outcome
    assert root["status"] == ({"code": 2} if outcome == "error" else {})


class _breaks:
    """Chunks, then a failure."""
    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks
        raise RuntimeError(SECRET)


def test_naming_a_chat_is_its_own_trace_in_the_same_session(app):
    async def on_title(*args):
        pass

    app.conversation = db.create_conversation(app.user)["id"]
    app.send(Gemini(), on_title=on_title, message="Help me plan my weekly budget")
    turn, naming = sorted(roots(app), key=lambda s: s["name"] != "chat_turn")
    assert (turn["name"], naming["name"]) == ("chat_turn", "chat_title")
    assert turn["traceId"] != naming["traceId"]
    session = "langfuse.session.id"
    assert turn["attributes"][session] == naming["attributes"][session]
    mine = [s["name"] for s in app.langfuse.spans() if s["traceId"] == naming["traceId"]]
    assert "model_call" in mine and "chat.NameConversation" in mine


def test_no_user_text_reaches_langfuse(app):
    from backend.llm import ports
    from tests.test_documents_tool import Port, passage

    documents = Port()
    documents.found = [passage(7, 0, title=SECRET, body=SECRET)]
    documents.titles = [SECRET]
    ports.set_default_documents(documents)
    try:
        calls = iter([
            _tool_call("save_note", {"title": SECRET, "content": SECRET}),
            _tool_call("update_note", {"note_id": 999, "title": SECRET, "content": SECRET}),
            _text_response(f"{SECRET} is saved."),
        ])
        app.send(_Client([_tool_call("save_note", {"title": SECRET, "content": SECRET})],
                         generated=calls), message=f"Save a note: {SECRET}")
        app.send(_Client([_tool_call("search_documents", {"query": SECRET})],
                         generated=iter([_text_response(f"{SECRET} [1]")])),
                 request_id="r2", message=SECRET)
        app.send(_Client([_tool_call("list_memories", {})],
                         generated=iter([_text_response(SECRET)])),
                 request_id="r3", message=f"What do you know about {SECRET}?")
        app.send(_Client(_breaks([_chunk(SECRET)])), request_id="r4", message=SECRET)
    finally:
        ports.set_default_documents(None)
    names = [s["name"] for s in app.langfuse.spans()]
    for tool in ("save_note", "update_note", "search_documents", "list_memories"):
        assert tool in names, tool
    sent = b"".join(r["body"] + json.dumps(r["headers"]).encode() for r in app.langfuse.requests)
    assert sent and SECRET.encode() not in sent and b"traced_user" not in sent
    assert SECRET.split("-")[0].encode() not in sent


@pytest.mark.parametrize("step", ["_context", "_reserve"])
def test_a_stop_while_the_turn_loads_is_a_stop(app, monkeypatch, step):
    async def stopped(self, *args):
        asyncio.current_task().cancel()
        await asyncio.sleep(1)

    monkeypatch.setattr(turns.TurnRunner, step, stopped)
    assert kinds(app.send(_Client([_chunk("Hi.")]))) == ["CancelledError"]
    [root] = roots(app)
    assert root["attributes"]["langfuse.trace.metadata.outcome"] == "stopped"
    assert root["status"] == {}


def test_a_failure_before_the_turn_starts_stays_an_error(app, monkeypatch):
    async def broken(self, *args):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(turns.TurnRunner, "_context", broken)
    app.send(_Client([_chunk("Hi.")]), stop_after="error")  # closed at the error itself
    [root] = roots(app)
    assert root["attributes"]["langfuse.trace.metadata.outcome"] == "error"


def test_a_turn_saves_its_cached_tokens_for_the_usage_page(app):
    app.send(_Client([with_usage(_chunk("Hi."), 5000, 10, cached=4096)]))
    [row] = usage_store.report(1)["users"]
    assert row["tokens_cached"] == 4096 and row["tokens_in"] >= 5000
