"""Every call the web app makes to a service is a step of the turn's trace, with
the service's own steps under it."""

import asyncio
import contextlib
import socket

import grpc
import pytest

from backend import internal_auth
from backend.chat.grpc_test_support import ThreadedServer
from backend.orchestrator.rpc_spans import AsyncSpans, SyncSpans
from shared_common.common import spans

TOKEN = "internal-test-token"
WHO = (("x-internal-token", TOKEN), ("x-user-id", "7"))


@pytest.fixture
def service():
    """`.port`, and `.asked`: the x-steps value each call came with."""
    asked = []

    def noted(context):
        asked.append(dict(context.invocation_metadata()).get("x-steps"))

    async def find(request, context):
        noted(context)
        with spans.step("open_db"):
            return b"found"

    async def missing(request, context):
        noted(context)
        await context.abort(grpc.StatusCode.NOT_FOUND, "No such note.")

    async def slow(request, context):
        noted(context)
        await asyncio.sleep(30)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    def create():
        server = grpc.aio.server(interceptors=[
            internal_auth.InternalInterceptor(internal_token=TOKEN)])
        server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler("notes.NoteService", {
            name: grpc.unary_unary_rpc_method_handler(handler)
            for name, handler in (("Find", find), ("Missing", missing), ("Slow", slow))}),))
        server.add_insecure_port(f"127.0.0.1:{port}")
        return server

    running = ThreadedServer(create)
    running.port, running.asked = port, asked
    yield running
    running.stop()


def asynchronous(service, scenario):
    async def run():
        async with grpc.aio.insecure_channel(
                f"127.0.0.1:{service.port}", interceptors=[AsyncSpans()]) as channel:
            await scenario(channel)

    asyncio.run(run())


@contextlib.contextmanager
def synchronous(service):
    with grpc.insecure_channel(f"127.0.0.1:{service.port}") as channel:
        yield grpc.intercept_channel(channel, SyncSpans())


def shape(rec):
    return [(s.name, s.kind, rec.spans[s.parent].name, s.ok) for s in rec.spans[1:]]


FOUND = [("notes.Find", "rpc", "turn", True), ("Find", "service", "notes.Find", True),
         ("open_db", "service", "Find", True)]


def test_an_async_call_and_the_services_steps_are_recorded(service, monkeypatch):
    monkeypatch.setattr(spans, "QUICK_SECONDS", 0)
    async def scenario(channel):
        with spans.recording("turn") as rec:
            assert await channel.unary_unary("/notes.NoteService/Find")(b"", metadata=WHO) == b"found"
        assert shape(rec) == FOUND
    asynchronous(service, scenario)


def test_a_sync_call_and_the_services_steps_are_recorded(service, monkeypatch):
    monkeypatch.setattr(spans, "QUICK_SECONDS", 0)
    with synchronous(service) as channel, spans.recording("turn") as rec:
        assert channel.unary_unary("/notes.NoteService/Find")(b"", metadata=WHO) == b"found"
    assert shape(rec) == FOUND


def test_a_refusal_reaches_the_caller_unchanged_and_is_marked_failed(service):
    async def scenario(channel):
        with spans.recording("turn") as rec:
            with pytest.raises(grpc.aio.AioRpcError) as refused:
                await channel.unary_unary("/notes.NoteService/Missing")(b"", metadata=WHO)
        assert (refused.value.code(), refused.value.details()) == (
            grpc.StatusCode.NOT_FOUND, "No such note.")
        assert shape(rec) == [("notes.Missing", "rpc", "turn", False)]
    asynchronous(service, scenario)
    with synchronous(service) as channel, spans.recording("turn") as rec:
        with pytest.raises(grpc.RpcError) as refused:
            channel.unary_unary("/notes.NoteService/Missing")(b"", metadata=WHO)
    assert (refused.value.code(), refused.value.details()) == (
        grpc.StatusCode.NOT_FOUND, "No such note.")
    assert shape(rec) == [("notes.Missing", "rpc", "turn", False)]


def test_a_timeout_is_still_a_deadline_error(service):
    async def scenario(channel):
        with spans.recording("turn") as rec:
            with pytest.raises(grpc.aio.AioRpcError) as late:
                await channel.unary_unary("/notes.NoteService/Slow")(
                    b"", metadata=WHO, timeout=0.2)
        assert late.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        assert shape(rec) == [("notes.Slow", "rpc", "turn", False)]
    asynchronous(service, scenario)


def test_a_cancelled_call_ends_its_step(service):
    async def scenario(channel):
        with spans.recording("turn") as rec:
            call = asyncio.ensure_future(_ask(channel))
            while not service.asked:
                await asyncio.sleep(0.01)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            await asyncio.sleep(0.05)
            assert rec.spans[1].end is not None and rec.spans[1].ok is False
    asynchronous(service, scenario)


async def _ask(channel):
    return await channel.unary_unary("/notes.NoteService/Slow")(b"", metadata=WHO)


def test_nothing_is_asked_for_outside_a_recording(service):
    async def scenario(channel):
        assert await channel.unary_unary("/notes.NoteService/Find")(b"", metadata=WHO) == b"found"
    asynchronous(service, scenario)
    with synchronous(service) as channel:
        assert channel.unary_unary("/notes.NoteService/Find")(b"", metadata=WHO) == b"found"
    assert service.asked == [None, None]


def test_a_failure_in_tracing_does_not_fail_the_call(service, monkeypatch, caplog):
    def fail(*args):
        raise RuntimeError("private words")

    monkeypatch.setattr(spans, "attach", fail)

    async def scenario(channel):
        with spans.recording("turn"):
            assert await channel.unary_unary("/notes.NoteService/Find")(b"", metadata=WHO) == b"found"
    asynchronous(service, scenario)
    with synchronous(service) as channel, spans.recording("turn"):
        assert channel.unary_unary("/notes.NoteService/Find")(b"", metadata=WHO) == b"found"
    assert caplog.text.count("RuntimeError") == 2 and "private words" not in caplog.text
