import asyncio
import json
from unittest.mock import Mock

import grpc
import pytest
from fastapi import WebSocketDisconnect

from backend.generated import chat_pb2
from backend.orchestrator import websocket as websocket_module
from backend.orchestrator.websocket import hub
from shared_common.common.log import get_trace_id


class FakeWebSocket:
    def __init__(self, messages):
        self.messages = list(messages)
        self.sent_messages = []
        self.close_codes = []
        self.accepted = False

    async def accept(self):
        self.accepted = True

    async def receive_text(self):
        await asyncio.sleep(0.01)
        if self.messages:
            return self.messages.pop(0)
        # Stay until a running reply has ended, as an open tab does. Leaving
        # after 10 ms lost the final event on a stalled CI machine.
        for _ in range(200):
            if hub.get(1, 3) is None:
                break
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.01)  # the hub frees the chat just before that event
        raise WebSocketDisconnect(code=1000)

    async def send_json(self, data):
        self.sent_messages.append(data)

    async def close(self, code=1000):
        self.close_codes.append(code)


class LiveWebSocket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()

    async def accept(self):
        pass

    async def receive_text(self):
        frame = await self.incoming.get()
        if frame is None:
            raise WebSocketDisconnect(code=1000)
        return frame

    async def send_json(self, data):
        await self.outgoing.put(data)

    def push(self, payload):
        self.incoming.put_nowait(json.dumps(payload))

    def disconnect(self):
        self.incoming.put_nowait(None)

    async def next_event(self, wanted=None):
        while True:
            event = await asyncio.wait_for(self.outgoing.get(), timeout=1)
            if wanted is None or event["type"] == wanted:
                return event


class FakeCall:
    def __init__(self, events, order=None):
        self._events = events
        self.cancelled = False
        self._order = order

    def __aiter__(self):
        return self._events.__aiter__()

    def cancel(self):
        self.cancelled = True
        if self._order is not None:
            self._order.append("cancel")


class FakeStub:
    def __init__(self, stream_factory=None):
        self.requests = []
        self.calls = []
        self.trace_ids = []
        if stream_factory is None:
            stream_factory = lambda request: events(
                started(), chunk("ok", 0), completed("ok")
            )

        self.order = []
        self.claims = []
        self.claim_outcome = "claimed"
        self.claim_error = None

        def stream_message(request):
            self.requests.append(request)
            self.trace_ids.append(get_trace_id())
            call = FakeCall(stream_factory(request), self.order)
            self.calls.append(call)
            return call

        self.StreamMessage = Mock(side_effect=stream_message)
        self.saved = []
        self.save_error = None
        self.save_failures = None  # None: every attempt fails while save_error is set
        self.save_attempts = 0
        self.save_outcome = "saved"
        self.drafts = []
        self.draft_attempts = 0
        self.draft_failures = 0
        self.draft_outcome = "saved"

    async def ClaimStop(self, request, timeout=None):
        self.order.append("claim")
        self.claims.append((request, timeout))
        if self.claim_error is not None:
            raise self.claim_error
        return chat_pb2.ClaimStopResponse(outcome=self.claim_outcome)

    async def SaveStoppedDraft(self, request, timeout=None):
        self.order.append("save")
        self.draft_attempts += 1
        if self.draft_attempts <= self.draft_failures:
            raise RuntimeError("database is busy")
        self.drafts.append(request)
        return chat_pb2.SaveStoppedDraftResponse(outcome=self.draft_outcome)

    async def SaveConversation(self, request, timeout=None):
        self.order.append("save")
        self.save_attempts += 1
        if self.save_error is not None and (
            self.save_failures is None or self.save_attempts <= self.save_failures
        ):
            raise self.save_error
        self.saved.append(request)
        return chat_pb2.SaveConversationResponse(
            success=True, outcome=self.save_outcome
        )


def started():
    return chat_pb2.ChatEvent(started=chat_pb2.Started())


def chunk(content, offset=0):
    return chat_pb2.ChatEvent(
        chunk=chat_pb2.TextChunk(content=content, offset=offset)
    )


def tool_result(index, tool, result):
    return chat_pb2.ChatEvent(
        tool_result=chat_pb2.ToolResult(
            index=index,
            tool=tool,
            result_json=json.dumps(result),
        )
    )


def completed(text):
    return chat_pb2.ChatEvent(
        completed=chat_pb2.Completed(full_text=text)
    )


def chat_error(message):
    return chat_pb2.ChatEvent(error=chat_pb2.ChatError(message=message))


def events(*items):
    async def generate():
        for item in items:
            yield item

    return generate()


def create_message(content, request_id="request-1", conversation_id=3, **fields):
    return json.dumps({
        "type": "message",
        "content": content,
        "request_id": request_id,
        "conversation_id": conversation_id,
        **fields,
    })


TERMINALS = {"complete", "cancelled", "error"}


def ended(websocket) -> bool:
    """A final event was sent. The hub frees a conversation before sending it
    (so a resend is not told "still answering"), so an empty hub alone does not
    mean the event went out: seen on CI, where a test read only "start"."""
    return any(m.get("type") in TERMINALS for m in websocket.sent_messages)


async def wait_until(condition, timeout=5):  # generous: parallel runs share the CPU
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


def start_endpoint(websocket, stub, user_id=1):
    return asyncio.create_task(
        websocket_module.websocket_endpoint(websocket, stub, user_id=user_id)
    )


@pytest.fixture(autouse=True)
def clear_hub():
    hub.reset()
    yield
    hub.reset()


@pytest.mark.asyncio
async def test_websocket_maps_stream_events_and_completed_suffix():
    result = {"note_id": 5, "status": "saved"}
    stub = FakeStub(lambda request: events(
        started(),
        chunk("Hello ", 0),
        tool_result(0, "save_note", result),
        chunk("world", 6),
        completed("Hello world!"),
    ))
    websocket = FakeWebSocket([create_message("Hello")])

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))

    assert websocket.accepted
    assert [event["type"] for event in websocket.sent_messages] == [
        "start", "chunk", "tool_result", "chunk", "chunk", "complete",
    ]
    assert websocket.sent_messages[2] == {
        "type": "tool_result",
        "conversation_id": 3,
        "request_id": "request-1",
        "index": 0,
        "tool": "save_note",
        "result": result,
    }
    assert [
        (event["content"], event["offset"])
        for event in websocket.sent_messages
        if event["type"] == "chunk"
    ] == [("Hello ", 0), ("world", 6), ("!", 11)]
    request = stub.requests[0]
    assert request.conversation_id == 3
    assert request.message == "Hello"
    assert request.request_id == "request-1"
    assert request.mode == "message"


@pytest.mark.asyncio
async def test_in_band_stream_error_is_redacted_after_partial_text(caplog):
    stub = FakeStub(lambda request: events(
        started(), chunk("partial", 0), chat_error("generation failed")
    ))
    websocket = FakeWebSocket([create_message("Hello")])

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))

    assert [event["type"] for event in websocket.sent_messages] == [
        "start", "chunk", "error",
    ]
    assert websocket.sent_messages[-1]["error"] == (
        "Something went wrong. Please try again."
    )
    assert "generation failed" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["in_band", "rpc"])
async def test_failed_regeneration_shows_only_the_generic_error(failure):
    secret = "sqlite3.OperationalError: /data/chat.db is locked"

    async def stream(request):
        yield started()
        yield chunk("partial", 0)
        if failure == "in_band":
            yield chat_error(secret)
        else:
            raise grpc.aio.AioRpcError(
                grpc.StatusCode.INTERNAL, grpc.aio.Metadata(),
                grpc.aio.Metadata(), details=secret,
            )

    stub = FakeStub(lambda request: stream(request))
    websocket = FakeWebSocket([create_message(
        "", mode="regenerate", assistant_message_id=12,
    )])

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))

    assert stub.requests[0].mode == "regenerate"
    error = websocket.sent_messages[-1]
    assert error["type"] == "error"
    assert error["error"] == "Something went wrong. Please try again."
    assert secret not in json.dumps(websocket.sent_messages)


@pytest.mark.asyncio
async def test_grpc_stream_error_redacts_rpc_details(caplog):
    failure = grpc.aio.AioRpcError(
        grpc.StatusCode.NOT_FOUND,
        grpc.aio.Metadata(),
        grpc.aio.Metadata(),
        details="Conversation not found.",
    )

    async def stream(request):
        yield started()
        raise failure

    stub = FakeStub(lambda request: stream(request))
    websocket = FakeWebSocket([create_message("Hello")])

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))

    assert [event["type"] for event in websocket.sent_messages] == [
        "start", "error",
    ]
    assert websocket.sent_messages[-1]["error"] == (
        "Something went wrong. Please try again."
    )
    assert "Conversation not found." not in caplog.text


@pytest.mark.asyncio
async def test_stream_without_terminal_event_reports_error():
    stub = FakeStub(lambda request: events(started(), chunk("partial", 0)))
    websocket = FakeWebSocket([create_message("Hello")])

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))

    assert websocket.sent_messages[-1]["type"] == "error"
    assert websocket.sent_messages[-1]["error"] == (
        "Something went wrong. Please try again."
    )


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (
            grpc.StatusCode.UNAVAILABLE,
            "The assistant is temporarily unavailable. Please try again.",
        ),
        (
            grpc.StatusCode.RESOURCE_EXHAUSTED,
            "The assistant is busy right now. Please try again shortly.",
        ),
        (
            grpc.StatusCode.INTERNAL,
            "Something went wrong. Please try again.",
        ),
    ],
)
def test_grpc_status_uses_a_friendly_error_message(code, message):
    assert websocket_module._friendly_grpc_error(code) == message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "message", "fields"),
    [
        ("edit", "edited prompt", {"message_id": 8}),
        ("regenerate", "", {"assistant_message_id": 12}),
    ],
)
async def test_websocket_passes_edit_and_regenerate_fields(mode, message, fields):
    stub = FakeStub()
    websocket = FakeWebSocket([
        create_message(message, mode=mode, **fields),
    ])

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))

    request = stub.requests[0]
    assert request.mode == mode
    assert request.message == message
    assert request.message_id == fields.get("message_id", 0)
    assert request.assistant_message_id == fields.get("assistant_message_id", 0)


@pytest.mark.asyncio
async def test_explicit_cancel_cancels_the_grpc_stream():
    parked = asyncio.Event()
    release = asyncio.Event()

    async def stream(request):
        yield started()
        yield chunk("partial", 0)
        parked.set()
        await release.wait()
        yield completed("partial response")

    stub = FakeStub(lambda request: stream(request))
    websocket = LiveWebSocket()
    task = start_endpoint(websocket, stub)
    websocket.push(json.loads(create_message("Hello")))

    assert (await websocket.next_event("chunk"))["content"] == "partial"
    await asyncio.wait_for(parked.wait(), timeout=1)
    websocket.push({"type": "cancel", "request_id": "request-1"})

    cancelled = await websocket.next_event("cancelled")
    assert cancelled["request_id"] == "request-1"
    assert stub.calls[0].cancelled
    assert hub.get(1, 3) is None

    websocket.disconnect()
    await asyncio.wait_for(task, timeout=1)


async def stop_reply(stub, websocket, *, wait_for_chunk=True, **fields):
    """Send a message, stop it, and return what was saved when "cancelled" arrived."""
    task = start_endpoint(websocket, stub)
    websocket.push(json.loads(create_message("Hello", **fields)))
    await websocket.next_event("chunk" if wait_for_chunk else "start")
    websocket.push({"type": "cancel", "request_id": "request-1"})
    await websocket.next_event("cancelled")
    saved = list(stub.saved)
    websocket.disconnect()
    await asyncio.wait_for(task, timeout=1)
    return saved


def endless_stream(*first_events):
    async def stream(request):
        for event in first_events:
            yield event
        await asyncio.Event().wait()

    return FakeStub(lambda request: stream(request))


@pytest.mark.asyncio
async def test_cancel_saves_the_partial_reply_before_announcing_it():
    stub = endless_stream(started(), chunk("partial", 0))

    saved = await stop_reply(stub, LiveWebSocket())

    assert [
        (r.conversation_id, r.user_content, r.assistant_content, r.request_id)
        for r in saved
    ] == [(3, "Hello", "partial", "request-1")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("outcome", "draft"), [
    ("saved", None), ("already_completed", "completed"),
])
async def test_stop_says_when_the_reply_had_already_finished(outcome, draft):
    stub = endless_stream(started(), chunk("partial", 0))
    stub.save_outcome = outcome
    socket = LiveWebSocket()
    sent = []
    send_json = socket.send_json

    async def record(data):
        sent.append(data)
        await send_json(data)

    socket.send_json = record

    await stop_reply(stub, socket)

    cancelled = [m for m in sent if m["type"] == "cancelled"]
    assert [m.get("draft") for m in cancelled] == [draft]


@pytest.mark.asyncio
async def test_cancel_before_any_text_saves_nothing():
    stub = endless_stream(started())

    assert await stop_reply(stub, LiveWebSocket(), wait_for_chunk=False) == []


@pytest.mark.asyncio
async def test_cancelled_regeneration_keeps_the_old_answer():
    stub = endless_stream(started(), chunk("partial", 0))

    saved = await stop_reply(
        stub, LiveWebSocket(), mode="regenerate", assistant_message_id=12
    )

    assert saved == []


@pytest.mark.asyncio
async def test_cancel_is_announced_even_if_saving_fails():
    stub = endless_stream(started(), chunk("partial", 0))
    stub.save_error = RuntimeError("database is down")

    assert await stop_reply(stub, LiveWebSocket()) == []
    assert stub.save_attempts == 2
    assert hub.get(1, 3) is None


@pytest.mark.asyncio
async def test_a_stopped_message_whose_save_failed_says_so():
    # The partial text is gone: the browser must not show a plain "Stopped".
    stub = endless_stream(started(), chunk("partial", 0))
    stub.save_error = RuntimeError("database is down")
    socket = LiveWebSocket()
    sent = []
    send_json = socket.send_json

    async def record(data):
        sent.append(data)
        await send_json(data)

    socket.send_json = record

    await stop_reply(stub, socket)

    cancelled = [m for m in sent if m["type"] == "cancelled"]
    assert [m.get("draft") for m in cancelled] == ["failed"]


@pytest.mark.asyncio
async def test_a_failed_stop_save_is_retried():
    # This is the only save of a stopped reply, so one failure must not lose it.
    stub = endless_stream(started(), chunk("partial", 0))
    stub.save_error = RuntimeError("database is busy")
    stub.save_failures = 1

    saved = await stop_reply(stub, LiveWebSocket())

    assert [r.assistant_content for r in saved] == ["partial"]
    assert stub.save_attempts == 2


@pytest.mark.asyncio
async def test_a_second_stop_does_not_interrupt_the_save():
    stub = endless_stream(started(), chunk("partial", 0))
    saving, release = asyncio.Event(), asyncio.Event()
    save = stub.SaveConversation

    async def slow_save(request, timeout=None):
        saving.set()
        await release.wait()
        await save(request, timeout=timeout)

    stub.SaveConversation = slow_save
    websocket = LiveWebSocket()
    task = start_endpoint(websocket, stub)
    websocket.push(json.loads(create_message("Hello")))
    await websocket.next_event("chunk")
    stop = {"type": "cancel", "request_id": "request-1"}
    websocket.push(stop)
    await asyncio.wait_for(saving.wait(), timeout=1)
    websocket.push(stop)
    websocket.push({"type": "ping"})
    await websocket.next_event("pong")  # the second stop has been handled
    release.set()
    await websocket.next_event("cancelled")

    assert [r.assistant_content for r in stub.saved] == ["partial"]
    websocket.disconnect()
    await asyncio.wait_for(task, timeout=1)


@pytest.mark.asyncio
async def test_disconnect_does_not_cancel_generation_and_sync_resumes_events():
    parked = asyncio.Event()
    release = asyncio.Event()

    async def stream(request):
        yield started()
        yield chunk("Hel", 0)
        parked.set()
        await release.wait()
        yield chunk("lo", 3)
        yield completed("Hello")

    stub = FakeStub(lambda request: stream(request))
    first = LiveWebSocket()
    first_task = start_endpoint(first, stub)
    first.push(json.loads(create_message("Hello")))
    await first.next_event("chunk")
    await asyncio.wait_for(parked.wait(), timeout=1)
    first.disconnect()
    await asyncio.wait_for(first_task, timeout=1)

    assert not stub.calls[0].cancelled
    generation = hub.get(1, 3)
    assert generation is not None
    assert generation.text == "Hel"

    second = LiveWebSocket()
    second_task = start_endpoint(second, stub)
    second.push({"type": "sync"})
    active = await second.next_event("active")
    assert active["generations"][0]["content"] == "Hel"

    release.set()
    assert (await second.next_event("chunk"))["content"] == "lo"
    assert (await second.next_event("complete"))["request_id"] == "request-1"
    assert hub.get(1, 3) is None

    second.disconnect()
    await asyncio.wait_for(second_task, timeout=1)


@pytest.mark.asyncio
async def test_invalid_payload_does_not_call_stream():
    websocket = FakeWebSocket([json.dumps({
        "type": "message",
        "content": 123,
        "request_id": "bad",
        "conversation_id": 3,
    })])
    stub = FakeStub()

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)

    assert websocket.sent_messages == [{
        "type": "error",
        "request_id": "bad",
        "error": "Invalid message payload.",
    }]
    stub.StreamMessage.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [
    {"content": "x" * 10_001},
    {"content": "hi", "request_id": "r" * 65},
])
async def test_websocket_rejects_oversized_message_or_request_id(fields):
    fields = {"request_id": "request-1", **fields}
    websocket = FakeWebSocket([create_message(**fields)])
    stub = FakeStub()

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)

    assert websocket.sent_messages == [{
        "type": "error",
        "request_id": fields["request_id"],
        "error": "Invalid message payload.",
    }]
    stub.StreamMessage.assert_not_called()


@pytest.mark.asyncio
async def test_websocket_accepts_message_and_request_id_at_the_limit():
    websocket = FakeWebSocket([create_message("x" * 10_000, request_id="r" * 64)])
    stub = FakeStub()

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)

    stub.StreamMessage.assert_called_once()


@pytest.mark.asyncio
async def test_session_is_revalidated_for_each_message():
    websocket = FakeWebSocket([create_message("Hello")])
    revalidations = 0

    async def revalidate():
        nonlocal revalidations
        revalidations += 1
        return 1

    await websocket_module.websocket_endpoint(
        websocket,
        FakeStub(),
        user_id=1,
        revalidate_session=revalidate,
    )
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))

    assert revalidations == 1


@pytest.mark.asyncio
async def test_expired_session_closes_websocket_before_stream_call():
    async def revalidate():
        return None

    websocket = FakeWebSocket([create_message("Hello")])
    stub = FakeStub()
    await websocket_module.websocket_endpoint(
        websocket,
        stub,
        user_id=1,
        revalidate_session=revalidate,
    )

    assert websocket.close_codes == [1008]
    stub.StreamMessage.assert_not_called()


@pytest.mark.asyncio
async def test_conversation_is_released_after_completion():
    gate = asyncio.Event()

    async def stream(request):
        yield started()
        await gate.wait()
        yield completed("done")

    stub = FakeStub(lambda request: stream(request))
    websocket = LiveWebSocket()
    task = start_endpoint(websocket, stub)
    websocket.push(json.loads(create_message("first", "r1")))
    await websocket.next_event("start")

    websocket.push(json.loads(create_message("second", "r2")))
    refused = await websocket.next_event("error")
    assert refused["request_id"] == "r2"
    assert "previous message" in refused["error"]
    assert len(stub.requests) == 1

    gate.set()
    assert (await websocket.next_event("complete"))["request_id"] == "r1"
    websocket.push(json.loads(create_message("second", "r2")))
    assert (await websocket.next_event("start"))["request_id"] == "r2"
    await wait_until(lambda: len(stub.requests) == 2)

    websocket.disconnect()
    await asyncio.wait_for(task, timeout=1)
    await wait_until(lambda: hub.get(1, 3) is None)


@pytest.mark.asyncio
async def test_concurrent_generations_have_independent_trace_ids():
    stub = FakeStub()
    websocket = LiveWebSocket()
    task = start_endpoint(websocket, stub)
    websocket.push(json.loads(create_message(
        "first", "r1", conversation_id=3,
    )))
    websocket.push(json.loads(create_message(
        "second", "r2", conversation_id=4,
    )))

    await wait_until(lambda: len(stub.trace_ids) == 2)
    assert len(set(stub.trace_ids)) == 2
    assert "-" not in stub.trace_ids

    websocket.disconnect()
    await asyncio.wait_for(task, timeout=1)
    await wait_until(lambda: hub.get(1, 3) is None and hub.get(1, 4) is None)
    assert get_trace_id() == "-"


@pytest.mark.asyncio
async def test_cancelled_edit_saves_nothing():
    stub = endless_stream(started(), chunk("partial", 0))
    assert await stop_reply(stub, LiveWebSocket(), mode="edit", message_id=11) == []


@pytest.mark.asyncio
async def test_chunk_offsets_count_utf16_units_like_the_browser():
    stub = FakeStub(lambda request: events(
        started(), chunk("Hi 🎉", 0), chunk(" there", 4), completed("Hi 🎉 there!"),
    ))
    websocket = LiveWebSocket()
    task = start_endpoint(websocket, stub)
    websocket.push(json.loads(create_message("Hello")))
    offsets = [(await websocket.next_event("chunk"))["offset"] for _ in range(3)]
    websocket.disconnect()
    await asyncio.wait_for(task, timeout=1)

    assert offsets == [0, 5, 11]


@pytest.mark.asyncio
async def test_blank_message_is_rejected():
    stub = FakeStub()
    websocket = FakeWebSocket([create_message("   ")])
    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)

    assert websocket.sent_messages[0]["error"] == "Invalid message payload."
    stub.StreamMessage.assert_not_called()


# ---- stopped edits and regenerations become drafts ------------------------ #
DRAFT_MODES = {
    "edit": {"mode": "edit", "message_id": 11},
    "regenerate": {"mode": "regenerate", "assistant_message_id": 12},
}


def revised():
    return chat_pb2.ChatEvent(started=chat_pb2.Started(revision="rev-1"))


async def stop_draft(stub, mode, *, wait_for_chunk=True):
    websocket = LiveWebSocket()
    task = start_endpoint(websocket, stub)
    content = "  Edited  " if mode == "edit" else ""
    websocket.push(json.loads(create_message(content, **DRAFT_MODES[mode])))
    await websocket.next_event("chunk" if wait_for_chunk else "start")
    websocket.push({"type": "cancel", "request_id": "request-1"})
    event = await websocket.next_event("cancelled")
    saved = list(stub.drafts)  # what was saved before the browser was told
    websocket.disconnect()
    await asyncio.wait_for(task, timeout=1)
    return event, saved


@pytest.mark.asyncio
@pytest.mark.parametrize("mode, target, prompt", [("edit", 11, "Edited"), ("regenerate", 12, "")])
async def test_a_stopped_reply_is_saved_as_a_draft_before_announcing_it(mode, target, prompt):
    stub = endless_stream(revised(), chunk("partial", 0))

    event, saved = await stop_draft(stub, mode)

    [draft] = saved
    assert (draft.conversation_id, draft.mode, draft.target_message_id, draft.prompt,
            draft.content, draft.request_id, draft.revision) == (
        3, mode, target, prompt, "partial", "request-1", "rev-1")
    assert event["draft"] == "saved"
    assert stub.save_attempts == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", DRAFT_MODES)
@pytest.mark.parametrize("text", [None, "   "])
async def test_a_stop_without_text_saves_no_draft(mode, text):
    events_ = [revised()] + ([chunk(text, 0)] if text else [])
    stub = endless_stream(*events_)

    event, saved = await stop_draft(stub, mode, wait_for_chunk=bool(text))

    assert saved == []
    assert "draft" not in event


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", DRAFT_MODES)
@pytest.mark.parametrize("failures, expected", [(1, "saved"), (2, "failed")])
async def test_draft_save_is_retried_and_failure_is_reported(mode, failures, expected):
    stub = endless_stream(revised(), chunk("partial", 0))
    stub.draft_failures = failures

    event, saved = await stop_draft(stub, mode)

    assert stub.draft_attempts == 2
    assert event["draft"] == expected
    assert len(saved) == (1 if expected == "saved" else 0)
    assert hub.get(1, 3) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome, expected", [
    ("already_completed", "completed"), ("stale", "failed"),
])
async def test_the_announcement_reflects_the_draft_outcome(outcome, expected):
    stub = endless_stream(revised(), chunk("partial", 0))
    stub.draft_outcome = outcome

    event, _ = await stop_draft(stub, "regenerate")

    assert event["draft"] == expected
    assert stub.draft_attempts == 1


# ---- image attachments ---------------------------------------------------- #
@pytest.mark.asyncio
@pytest.mark.parametrize("content, ids", [("Look", [4, 5]), ("", [4]), ("Hi", [])])
async def test_websocket_forwards_attachment_ids(content, ids):
    stub = FakeStub()
    websocket = FakeWebSocket([create_message(content, attachment_ids=ids)])

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))

    request = stub.requests[0]
    assert (request.message, list(request.attachment_ids)) == (content, ids)


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [
    {"attachment_ids": [1, 2, 3, 4]},
    {"attachment_ids": [2, 2]},
    {"attachment_ids": [0]},
    {"attachment_ids": [True]},
    {"attachment_ids": ["1"]},
    {"attachment_ids": 1},
    {"attachment_ids": [1], "mode": "edit", "message_id": 8},
    {"attachment_ids": [1], "mode": "regenerate", "assistant_message_id": 9},
])
async def test_websocket_rejects_more_than_three_or_duplicate_ids(fields):
    stub = FakeStub()
    websocket = FakeWebSocket([create_message("Hi", **fields)])

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)

    assert websocket.sent_messages == [{
        "type": "error", "request_id": "request-1", "error": "Invalid message payload.",
    }]
    stub.StreamMessage.assert_not_called()


@pytest.mark.asyncio
async def test_blank_edit_is_left_to_the_service():
    stub = FakeStub()
    websocket = FakeWebSocket([create_message(" ", mode="edit", message_id=8)])

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))

    stub.StreamMessage.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("code, shown", [
    (grpc.StatusCode.FAILED_PRECONDITION, "An attached image is no longer available."),
    (grpc.StatusCode.INVALID_ARGUMENT, "Something went wrong. Please try again."),
])
async def test_only_attachment_errors_reach_the_browser(code, shown):
    async def stream(request):
        raise grpc.aio.AioRpcError(
            code, grpc.aio.Metadata(), grpc.aio.Metadata(),
            details="An attached image is no longer available.",
        )
        yield  # pragma: no cover

    stub = FakeStub(lambda request: stream(request))
    websocket = FakeWebSocket([create_message("Hi", attachment_ids=[4])])

    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))

    assert websocket.sent_messages[-1]["type"] == "error"
    assert websocket.sent_messages[-1]["error"] == shown


@pytest.mark.asyncio
async def test_stop_saves_the_attachment_ids_with_the_partial_reply():
    stub = endless_stream(started(), chunk("partial", 0))

    saved = await stop_reply(stub, LiveWebSocket(), attachment_ids=[4, 5])

    assert [list(r.attachment_ids) for r in saved] == [[4, 5]]


STOP = {"type": "cancel", "request_id": "request-1"}


@pytest.mark.asyncio
async def test_stop_claims_before_cancelling():
    stub = endless_stream(started(), chunk("partial", 0))

    saved = await stop_reply(stub, LiveWebSocket())

    # The shown text is saved right after the claim, before cancelling, so a
    # crash of this process after the claim loses nothing; saved once.
    assert stub.order == ["claim", "save", "cancel"]
    request, timeout = stub.claims[0]
    assert (request.conversation_id, request.request_id) == (3, "request-1")
    assert timeout == websocket_module._CLAIM_STOP_TIMEOUT_SECONDS == 2
    assert [r.assistant_content for r in saved] == ["partial"]


@pytest.mark.asyncio
async def test_stop_after_the_reply_saved_lets_it_complete():
    release = asyncio.Event()

    async def stream(request):
        yield started()
        yield chunk("done", 0)
        await release.wait()
        yield completed("done")

    stub = FakeStub(lambda request: stream(request))
    stub.claim_outcome = "already_completed"
    websocket = LiveWebSocket()
    task = start_endpoint(websocket, stub)
    websocket.push(json.loads(create_message("Hello")))
    await websocket.next_event("chunk")
    websocket.push(STOP)
    await wait_until(lambda: stub.claims)
    await asyncio.sleep(0.05)
    release.set()

    await websocket.next_event("complete")
    assert not stub.calls[0].cancelled
    assert stub.saved == []
    websocket.disconnect()
    await asyncio.wait_for(task, timeout=1)


@pytest.mark.asyncio
async def test_stop_still_cancels_when_the_claim_fails():
    stub = endless_stream(started(), chunk("partial", 0))
    stub.claim_error = RuntimeError("secret detail")

    saved = await stop_reply(stub, LiveWebSocket())

    assert stub.order == ["claim", "cancel", "save"]  # no claim: the backup save only
    assert [r.assistant_content for r in saved] == ["partial"]


@pytest.mark.asyncio
async def test_stream_ending_quietly_after_a_claimed_stop_saves_the_partial():
    release = asyncio.Event()
    save_started = asyncio.Event()

    async def stream(request):
        yield started()
        yield chunk("partial", 0)
        await release.wait()  # then ends with no terminal event

    stub = FakeStub(lambda request: stream(request))

    async def slow_save(request, timeout=None):
        save_started.set()
        await asyncio.sleep(0.1)
        stub.saved.append(request)
        return chat_pb2.SaveConversationResponse(outcome="saved")

    async def claim(request, timeout=None):
        stub.order.append("claim")
        release.set()  # the service's save sees the claim and ends the stream
        await save_started.wait()  # the claim answer arrives during our save
        return chat_pb2.ClaimStopResponse(outcome="claimed")

    stub.SaveConversation = slow_save
    stub.ClaimStop = claim
    websocket = LiveWebSocket()
    task = start_endpoint(websocket, stub)
    websocket.push(json.loads(create_message("Hello")))
    await websocket.next_event("chunk")
    websocket.push(STOP)

    event = await websocket.next_event()
    while event["type"] not in ("cancelled", "error", "complete"):
        event = await websocket.next_event()
    assert event["type"] == "cancelled"
    assert [r.assistant_content for r in stub.saved] == ["partial"]
    websocket.disconnect()
    await asyncio.wait_for(task, timeout=1)


@pytest.mark.asyncio
async def test_second_stop_does_not_claim_again():
    stub = endless_stream(started(), chunk("partial", 0))
    websocket = LiveWebSocket()
    task = start_endpoint(websocket, stub)
    websocket.push(json.loads(create_message("Hello")))
    await websocket.next_event("chunk")
    websocket.push(STOP)
    websocket.push(STOP)
    websocket.push({"type": "ping"})
    await websocket.next_event("pong")
    await websocket.next_event("cancelled")

    assert stub.order.count("claim") == 1
    websocket.disconnect()
    await asyncio.wait_for(task, timeout=1)


async def fail_unseen(stub=None, **fields):
    """Run a reply that fails with no socket connected."""
    async def stream(request):
        yield started()
        yield chunk("partial", 0)
        yield tool_result(0, "save_note", {"status": "saved"})
        yield chat_error("sqlite3.OperationalError: secret")

    stub = stub or FakeStub(lambda request: stream(request))
    websocket = FakeWebSocket([create_message("my prompt", **fields)])
    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))
    return stub


async def sync_active(user_id=1):
    live = LiveWebSocket()
    task = start_endpoint(live, FakeStub(), user_id=user_id)
    live.push({"type": "sync"})
    event = await live.next_event("active")
    live.disconnect()
    await asyncio.wait_for(task, timeout=1)
    return event


@pytest.mark.asyncio
async def test_failed_regeneration_is_listed_on_sync():
    await fail_unseen(mode="regenerate", assistant_message_id=12)

    active = await sync_active()

    assert active["generations"] == []
    assert active["failed"] == [{
        "conversation_id": 3,
        "request_id": "request-1",
        "mode": "regenerate",
        "prompt": "my prompt",
        "message_id": None,
        "assistant_message_id": 12,
        "error": "Something went wrong. Please try again.",
        "tool_results": [
            {"tool": "save_note", "result": {"status": "saved"}},
        ],
    }]
    assert "secret" not in json.dumps(active)
    assert (await sync_active(user_id=2))["failed"] == []


@pytest.mark.asyncio
async def test_seen_failure_drops_it():
    await fail_unseen()
    live = LiveWebSocket()
    task = start_endpoint(live, FakeStub())

    live.push({"type": "seen_failure", "request_id": "other"})
    live.push({"type": "seen_failure", "request_id": "request-1"})
    live.push({"type": "seen_failure", "request_id": 5})
    live.push({"type": "sync"})
    active = await live.next_event("active")
    live.disconnect()
    await asyncio.wait_for(task, timeout=1)

    assert active["failed"] == []


@pytest.mark.asyncio
async def test_seen_failure_of_another_user_is_ignored():
    await fail_unseen()
    live = LiveWebSocket()
    task = start_endpoint(live, FakeStub(), user_id=2)
    live.push({"type": "seen_failure", "request_id": "request-1"})
    live.disconnect()
    await asyncio.wait_for(task, timeout=1)

    assert len((await sync_active())["failed"]) == 1


@pytest.mark.asyncio
async def test_seen_failure_is_not_rate_limited(monkeypatch):
    monkeypatch.setattr(
        websocket_module, "message_limit_retry_after", lambda user_id: 30
    )
    await fail_unseen()
    live = LiveWebSocket()
    task = start_endpoint(live, FakeStub())
    live.push({"type": "seen_failure", "request_id": "request-1"})
    live.push({"type": "sync"})
    active = await live.next_event()
    live.disconnect()
    await asyncio.wait_for(task, timeout=1)

    assert active["type"] == "active"
    assert active["failed"] == []


@pytest.mark.asyncio
async def test_new_generation_drops_the_old_failure():
    await fail_unseen()
    assert len((await sync_active())["failed"]) == 1

    release = asyncio.Event()

    async def stream(request):
        yield started()
        await release.wait()
        yield completed("ok")

    stub = FakeStub(lambda request: stream(request))
    live = LiveWebSocket()
    task = start_endpoint(live, stub)
    live.push(json.loads(create_message("again", request_id="request-2")))
    await live.next_event("start")

    active = await sync_active()
    assert active["failed"] == []
    assert len(active["generations"]) == 1

    release.set()
    await live.next_event("complete")
    live.disconnect()
    await asyncio.wait_for(task, timeout=1)
    assert (await sync_active())["failed"] == []


@pytest.mark.asyncio
async def test_failure_expires(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(websocket_module, "_clock", lambda: now[0])
    await fail_unseen()

    now[0] += 899
    assert len((await sync_active())["failed"]) == 1
    now[0] += 2
    assert (await sync_active())["failed"] == []


@pytest.mark.asyncio
async def test_cancelled_and_completed_are_not_recorded():
    stub = FakeStub()
    await websocket_module.websocket_endpoint(
        FakeWebSocket([create_message("fine", request_id="done")]),
        stub, user_id=1,
    )
    await wait_until(lambda: hub.get(1, 3) is None)
    assert (await sync_active())["failed"] == []

    stub = endless_stream(started(), chunk("par", 0))
    await stop_reply(stub, LiveWebSocket())
    await wait_until(lambda: hub.get(1, 3) is None)

    assert (await sync_active())["failed"] == []


@pytest.mark.asyncio
async def test_status_events_reach_the_socket_and_are_never_saved():
    status = chat_pb2.ChatEvent(status=chat_pb2.Status(step="reading", count=4))
    stub = FakeStub(lambda request: events(started(), status, chunk("Hi", 0), completed("Hi")))
    websocket = FakeWebSocket([create_message("Hello")])
    await websocket_module.websocket_endpoint(websocket, stub, user_id=1)
    await wait_until(lambda: hub.get(1, 3) is None and ended(websocket))
    assert websocket.sent_messages[1] == {
        "type": "status", "conversation_id": 3, "request_id": "request-1",
        "step": "reading", "count": 4}
    assert [m["type"] for m in websocket.sent_messages] == ["start", "status", "chunk", "complete"]
