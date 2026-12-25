"""SessionStub: every call asks auth who the user is, then calls as that user."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import contextlib
import grpc
import pytest

from backend.orchestrator.grpc_session import SessionStub
from shared_common.common.log import trace_context
from tests.orchestrator.fake_auth import USER_METADATA, FakeAuth


def _state(**rpcs):
    return SimpleNamespace(grpc_stub=SimpleNamespace(**rpcs), auth_stub=FakeAuth())


@pytest.mark.asyncio
async def test_every_call_authenticates_and_carries_the_user():
    state = _state(SaveNote=AsyncMock(return_value="result"))

    result = await SessionStub(state, "tok-123").SaveNote("request")

    assert result == "result"
    assert state.auth_stub.authenticated == ["tok-123"]
    state.grpc_stub.SaveNote.assert_awaited_once_with("request", metadata=USER_METADATA)


@pytest.mark.asyncio
async def test_extra_keyword_arguments_are_passed_through():
    state = _state(ListTasks=AsyncMock())

    await SessionStub(state, "tok").ListTasks("req", timeout=5)

    state.grpc_stub.ListTasks.assert_awaited_once_with(
        "req", metadata=USER_METADATA, timeout=5)


@pytest.mark.asyncio
async def test_trace_id_is_added_to_call_metadata():
    state = _state(DeleteNote=AsyncMock())

    with trace_context("trace-123"):
        await SessionStub(state, "tok").DeleteNote("request")

    state.grpc_stub.DeleteNote.assert_awaited_once_with(
        "request", metadata=USER_METADATA + (("x-trace-id", "trace-123"),))


@pytest.mark.asyncio
async def test_a_stream_authenticates_when_read_and_can_be_cancelled_first():
    seen = []

    def stream_message(request, metadata):
        seen.append(metadata)

        async def events():
            yield "started"
        return events()

    state = _state(StreamMessage=stream_message)
    stream = SessionStub(state, "tok").StreamMessage("turn")
    assert seen == [] and state.auth_stub.authenticated == []  # nothing sent yet
    assert [event async for event in stream] == ["started"]
    assert seen == [USER_METADATA] and state.auth_stub.authenticated == ["tok"]

    cancelled = SessionStub(state, "tok").StreamMessage("turn")
    cancelled.cancel()
    assert [event async for event in cancelled] == []


@pytest.mark.asyncio
async def test_a_refused_session_never_reaches_the_service():
    state = _state(SaveNote=AsyncMock())

    with pytest.raises(grpc.aio.AioRpcError) as refused:
        await SessionStub(state, "").SaveNote("request")

    assert refused.value.code() == grpc.StatusCode.UNAUTHENTICATED
    state.grpc_stub.SaveNote.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_auth_check_has_a_deadline():
    state = _state(ClaimStop=AsyncMock())
    seen = {}

    async def authenticate(request, metadata=None, timeout=None):
        seen["timeout"] = timeout
        return await FakeAuth().AuthenticateSession(request, metadata=metadata)

    state.auth_stub.AuthenticateSession = authenticate
    await SessionStub(state, "tok").ClaimStop("req", timeout=2)
    assert seen["timeout"] == 2  # the caller's deadline covers the auth hop too
    await SessionStub(state, "tok").ClaimStop("req")
    assert seen["timeout"] == 5  # and there is always one


@pytest.mark.asyncio
async def test_a_turn_goes_to_the_turn_runner_as_the_session_user():
    seen = []

    class Runner:
        def trace(self, request):
            return contextlib.nullcontext()

        async def stream(self, request, who):
            seen.append((request, who.user_id))
            yield "started"

    state = _state(StreamMessage=None)
    state.turn_runner = Runner()
    stream = SessionStub(state, "tok").StreamMessage("turn")
    assert seen == [] and state.auth_stub.authenticated == []  # nothing run yet
    assert [event async for event in stream] == ["started"]
    assert state.auth_stub.authenticated == ["tok"]
    assert seen[0][0] == "turn" and seen[0][1] == int(dict(USER_METADATA)["x-user-id"])

    cancelled = SessionStub(state, "tok").StreamMessage("turn")
    cancelled.cancel()
    assert [event async for event in cancelled] == []
