from tests import records_data
from tests import records_inprocess as rec
from tests.records_inprocess import records_stubs
import asyncio
import contextlib
import json
import socket
import sqlite3
import time
from types import SimpleNamespace

import grpc
import httpx
import pytest
import pytest_asyncio
from google.genai import types

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2, chat_pb2_grpc
from backend.chat import chat_service, db
from backend.llm import gemini_chat
from backend.chat.grpc_test_support import internal_metadata
from backend.internal_auth import InternalInterceptor
from backend.chat.chat_service import ChatServicer
from backend.llm.fake_async import router_handoff, as_async_client
from backend.chat.grpc_test_support import iterate_async
from backend.llm.turn_control import TurnControl


class _Abort(Exception):
    def __init__(self, code, details):
        self.code = code
        super().__init__(details)


class _Context:
    def __init__(self, token):
        # `token` is the user id the orchestrator sends (it was a session token).
        self._metadata = internal_metadata(token)
        self._callbacks = []

    def invocation_metadata(self):
        return self._metadata

    def add_done_callback(self, callback):
        self._callbacks.append(callback)

    async def abort(self, code, details):
        raise _Abort(code, details)

    def cancel(self):
        for callback in self._callbacks:
            callback(self)


class _Models:
    def __init__(self, responses, *, failure=None, calls=None):
        self.responses = responses
        self.calls = list(calls) if calls is not None else None
        self.failure = failure
        self.inputs = []
        self.stream_calls = []

    def count_tokens(self, *, model, contents):
        self.inputs.append(
            (
                model,
                [
                    part.text
                    for content in contents
                    for part in content.parts or []
                ],
            )
        )
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, *, model, contents, config):
        upcoming = self.calls[0] if self.calls else self.responses
        handoff = router_handoff(config, upcoming)
        if handoff is not None:
            return iter([handoff])
        self.stream_calls.append((model, contents, config))

        responses = self.calls.pop(0) if self.calls is not None else self.responses

        def stream():
            yield from responses
            if self.failure is not None:
                raise self.failure

        return stream()

    def generate_content(self, **kwargs):
        raise AssertionError(f"Unexpected non-streaming Gemini call: {kwargs!r}")


class _GeminiClient:
    def __init__(self, responses, *, failure=None, calls=None):
        self.models = _Models(responses, failure=failure, calls=calls)


class _ChatServer:
    """Chat's gRPC server on a free local port, for the turn's RPCs."""

    def __init__(self):
        import socket

        from backend.chat.chat_service import create_server
        from backend.chat.grpc_test_support import ThreadedServer

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self._server = ThreadedServer(lambda: create_server(
            port=self.port, host="127.0.0.1"))
        self.sync_channel = grpc.insecure_channel(f"127.0.0.1:{self.port}")
        grpc.channel_ready_future(self.sync_channel).result(timeout=5)

    def close(self):
        self.sync_channel.close()
        self._server.stop()


async def _orchestrated_turn(server, client, request, context):
    """One turn, run as the orchestrator runs it. A refusal is the context's
    abort (as the old stream's was); cancelling the context is the Stop."""
    import threading

    from backend.generated import chat_pb2_grpc
    from backend.orchestrator import turns
    from backend.orchestrator.grpc_session import Identity

    user_id = int(dict(context.invocation_metadata())["x-user-id"])
    cancelled = threading.Event()
    context.add_done_callback(lambda _context: cancelled.set())
    async with grpc.aio.insecure_channel(f"127.0.0.1:{server.port}") as channel:
        runner = turns.TurnRunner(
            chat_aio=chat_pb2_grpc.ChatServiceStub(channel),
            chat_sync=chat_pb2_grpc.ChatServiceStub(server.sync_channel),
            gemini_client=client, gemini_aio=as_async_client(client), model="test-model",
            **records_stubs())
        try:
            # aclosing: closing this stream at a yield closes the turn too, so
            # its cleanup (a claimed Stop's save) runs now.
            async with contextlib.aclosing(runner.stream(
                    request, Identity(user_id=user_id, timezone="UTC"), cancelled)) as events:
                async for event in events:
                    yield event
        except turns.TurnRejected as exc:
            await context.abort(exc.code(), exc.details())
        finally:
            if runner._background:  # let a dropped turn's state be forgotten
                await asyncio.wait(set(runner._background), timeout=5)


@pytest.fixture
def chat_setup(tmp_path, monkeypatch):
    servers = []
    yield from _chat_setup(tmp_path, monkeypatch, servers)
    for server in servers:
        server.close()


def _chat_setup(tmp_path, monkeypatch, servers):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    db.init_db()
    user_id = make_user("stream_user", "correct-horse")
    token = user_id  # the identity a call carries
    conversation = db.create_conversation(user_id, "New chat")

    # Turns run in the orchestrator (plan 3): each one goes through its
    # TurnRunner, against a real chat server in this process.
    server = _ChatServer()
    servers.append(server)

    def handler_for(client):
        return SimpleNamespace(
            unary_stream=lambda request, context: iterate_async(
                lambda: _orchestrated_turn(server, client, request, context)
            )
        )

    yield user_id, token, conversation["id"], handler_for


def _chunk(text):
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=text)],
                )
            )
        ]
    )


def _request(conversation_id, **kwargs):
    return chat_pb2.ChatTurnRequest(
        conversation_id=conversation_id,
        message=kwargs.pop("message", "Hello"),
        request_id=kwargs.pop("request_id", "request-1"),
        **kwargs,
    )


def test_stream_message_emits_chunks_and_persists_the_completed_turn(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    client = _GeminiClient([_chunk("Hello "), _chunk("there.")])
    handler = handler_for(client)

    events = list(
        handler.unary_stream(
            _request(conversation_id, mode="message"),
            _Context(token),
        )
    )

    assert [event.WhichOneof("payload") for event in events] == [
        "started",
        "chunk",
        "chunk",
        "completed",
    ]
    assert [(event.chunk.content, event.chunk.offset) for event in events[1:3]] == [
        ("Hello ", 0),
        ("there.", 6),
    ]
    assert events[-1].completed.full_text == "Hello there."
    assert [
        (row["role"], row["content"])
        for row in db.get_conversation_messages(user_id, conversation_id)
    ] == [
        ("user", "Hello"),
        ("assistant", "Hello there."),
    ]


def test_stream_message_aborts_before_started_for_missing_conversation(chat_setup):
    _, token, conversation_id, handler_for = chat_setup
    handler = handler_for(_GeminiClient([_chunk("unused")]))

    with pytest.raises(_Abort) as error:
        list(
            handler.unary_stream(
                _request(conversation_id + 100, mode="message"),
                _Context(token),
            )
        )

    assert error.value.code == grpc.StatusCode.NOT_FOUND


@pytest.mark.parametrize("fields", [
    {"message": "x" * (db.MAX_MESSAGE_CHARS + 1)},
    {"request_id": "r" * (db.MAX_REQUEST_ID_CHARS + 1)},
])
def test_stream_message_rejects_oversized_message_or_request_id(chat_setup, fields):
    _, token, conversation_id, handler_for = chat_setup
    handler = handler_for(_GeminiClient([_chunk("unused")]))

    with pytest.raises(_Abort) as error:
        list(handler.unary_stream(
            _request(conversation_id, mode="message", **fields), _Context(token)))

    assert error.value.code == grpc.StatusCode.INVALID_ARGUMENT


def test_stream_message_accepts_message_and_request_id_at_the_limit(chat_setup):
    _, token, conversation_id, handler_for = chat_setup
    handler = handler_for(_GeminiClient([_chunk("ok")]))

    events = list(handler.unary_stream(
        _request(
            conversation_id, mode="message",
            message="x" * db.MAX_MESSAGE_CHARS,
            request_id="r" * db.MAX_REQUEST_ID_CHARS,
        ),
        _Context(token),
    ))

    assert events[-1].WhichOneof("payload") == "completed"


def test_stream_message_redacts_pre_generation_errors(
    chat_setup, monkeypatch, caplog
):
    _, token, conversation_id, handler_for = chat_setup

    def fail_history_load(*args):
        raise RuntimeError("private database detail")

    monkeypatch.setattr(db, "get_conversation", fail_history_load)
    handler = handler_for(_GeminiClient([]))
    events = list(
        handler.unary_stream(
            _request(conversation_id, mode="message"),
            _Context(token),
        )
    )

    assert len(events) == 1
    assert events[0].WhichOneof("payload") == "error"
    assert events[0].error.message == "Something went wrong. Please try again."
    assert "private database detail" in caplog.text


def test_stream_message_reports_generation_errors_in_band(chat_setup, caplog):
    _, token, conversation_id, handler_for = chat_setup
    client = _GeminiClient(
        [_chunk("Partial text")],
        failure=RuntimeError("model unavailable"),
    )
    handler = handler_for(client)

    events = list(
        handler.unary_stream(
            _request(conversation_id, mode="message"),
            _Context(token),
        )
    )

    assert [event.WhichOneof("payload") for event in events] == [
        "started",
        "chunk",
        "error",
    ]
    assert events[-1].error.message == "Something went wrong. Please try again."
    assert "model unavailable" in caplog.text


def test_a_gemini_rate_limit_ends_the_stream_as_resource_exhausted(chat_setup):
    from google.genai import errors

    user_id, token, conversation_id, handler_for = chat_setup
    limit = {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}
    handler = handler_for(_GeminiClient([], failure=errors.ClientError(429, limit)))

    with pytest.raises(_Abort) as aborted:
        list(handler.unary_stream(_request(conversation_id, mode="message"), _Context(token)))

    # The orchestrator shows this status as "The assistant is busy right now."
    assert aborted.value.code == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert db.get_conversation_messages(user_id, conversation_id) == []


def test_a_gemini_overload_ends_the_stream_as_busy_too(chat_setup):
    # Seen live: "This model is currently experiencing high demand" (503)
    # after the SDK's own retry. Waiting helps, as after a rate limit.
    from google.genai import errors

    user_id, token, conversation_id, handler_for = chat_setup
    busy = {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}}
    handler = handler_for(_GeminiClient([], failure=errors.ServerError(503, busy)))

    with pytest.raises(_Abort) as aborted:
        list(handler.unary_stream(_request(conversation_id, mode="message"), _Context(token)))

    assert aborted.value.code == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert db.get_conversation_messages(user_id, conversation_id) == []


def test_stream_message_serializes_tool_results_with_sequential_indexes(
    chat_setup, monkeypatch
):
    user_id, token, conversation_id, handler_for = chat_setup

    async def run_turn_async(
        message, client, aio, model, history, actual_user_id, request_id, **kwargs
    ):
        assert message == "Use tools"
        assert isinstance(client, _GeminiClient)
        assert aio is not None
        assert model == "test-model"
        assert history == []
        assert actual_user_id == user_id
        assert request_id == "tool-request"
        yield "tool_result", "save_note", {"note_id": 4}
        yield "tool_result", "list_notes", {"notes": []}
        yield "final", "Done."

    monkeypatch.setattr(
        "backend.llm.runner.run_turn_async", run_turn_async
    )
    handler = handler_for(_GeminiClient([]))

    events = list(
        handler.unary_stream(
            _request(
                conversation_id,
                message="Use tools",
                request_id="tool-request",
                mode="message",
            ),
            _Context(token),
        )
    )
    tool_events = [
        event.tool_result
        for event in events
        if event.WhichOneof("payload") == "tool_result"
    ]

    assert [(event.index, event.tool) for event in tool_events] == [
        (0, "save_note"),
        (1, "list_notes"),
    ]
    assert [json.loads(event.result_json) for event in tool_events] == [
        {"note_id": 4},
        {"notes": []},
    ]
    assert events[-1].completed.full_text == "Done."


def test_stream_message_leaves_saving_a_stopped_reply_to_the_caller(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    handler = handler_for(_GeminiClient([_chunk("Partial text"), _chunk("ignored")]))
    context = _Context(token)
    events = handler.unary_stream(
        _request(conversation_id, mode="message"),
        context,
    )

    assert next(events).WhichOneof("payload") == "started"
    assert next(events).chunk.content == "Partial text"
    context.cancel()
    # Stop ends the stream quietly: no completed event, nothing saved.
    assert list(events) == []

    # No Stop was claimed (a plain disconnect): nothing is saved.
    assert db.get_conversation_messages(user_id, conversation_id) == []


def test_a_claimed_stop_seen_between_events_saves_the_partial_reply(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    handler = handler_for(_GeminiClient([_chunk("Partial text"), _chunk("ignored")]))
    context = _Context(token)
    events = handler.unary_stream(
        _request(conversation_id, mode="message", message="Hello  "), context,
    )

    assert next(events).WhichOneof("payload") == "started"
    assert next(events).chunk.content == "Partial text"
    db.claim_stop(user_id, conversation_id, "request-1")
    context.cancel()
    assert list(events) == []

    # The prompt as sent (the browser compares it), and the text so far.
    assert [(m["role"], m["content"]) for m in db.get_conversation_messages(
        user_id, conversation_id)] == [("user", "Hello  "), ("assistant", "Partial text")]


@pytest.mark.parametrize("claim, expected", [
    (True, [("user", "Hello"), ("assistant", "Partial text")]),
    (False, []),
])
def test_a_stream_closed_at_a_yield_keeps_only_a_claimed_stop(chat_setup, claim, expected):
    # gRPC may cancel while the handler waits at a yield: aclose() throws
    # GeneratorExit there, not CancelledError.
    user_id, token, conversation_id, handler_for = chat_setup
    handler = handler_for(_GeminiClient([_chunk("Partial text"), _chunk("ignored")]))
    events = handler.unary_stream(_request(conversation_id), _Context(token))

    assert next(events).WhichOneof("payload") == "started"
    assert next(events).chunk.content == "Partial text"
    if claim:
        db.claim_stop(user_id, conversation_id, "request-1")
    events.close()

    assert [(m["role"], m["content"]) for m in db.get_conversation_messages(
        user_id, conversation_id)] == expected


def test_stream_message_edit_reuses_the_existing_user_row(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    db.save_conversation(
        user_id, conversation_id, "Original question", "Old answer", "seed"
    )
    user_message_id = db.get_conversation_messages(user_id, conversation_id)[0]["id"]
    client = _GeminiClient([_chunk("Edited answer")])
    handler = handler_for(client)

    events = list(
        handler.unary_stream(
            _request(
                conversation_id,
                message="Edited question",
                request_id="edit-request",
                mode="edit",
                message_id=user_message_id,
            ),
            _Context(token),
        )
    )

    assert events[-1].completed.full_text == "Edited answer"
    assert client.models.inputs[0][1] == ["Edited question"]
    assert [
        (row["role"], row["content"])
        for row in db.get_conversation_messages(user_id, conversation_id)
    ] == [
        ("user", "Edited question"),
        ("assistant", "Edited answer"),
    ]


def test_stream_message_regenerate_replaces_the_target_response(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    db.save_conversation(
        user_id, conversation_id, "First question", "First answer", "first"
    )
    db.save_conversation(
        user_id, conversation_id, "Second question", "Second answer", "second"
    )
    messages = db.get_conversation_messages(user_id, conversation_id)
    first_assistant_id = messages[1]["id"]
    client = _GeminiClient([_chunk("Regenerated answer")])
    handler = handler_for(client)

    events = list(
        handler.unary_stream(
            _request(
                conversation_id,
                message="ignored replacement text",
                request_id="regenerate-request",
                mode="regenerate",
                assistant_message_id=first_assistant_id,
            ),
            _Context(token),
        )
    )

    assert events[-1].completed.full_text == "Regenerated answer"
    assert client.models.inputs[0][1] == ["First question"]
    assert [
        (row["role"], row["content"])
        for row in db.get_conversation_messages(user_id, conversation_id)
    ] == [
        ("user", "First question"),
        ("assistant", "Regenerated answer"),
    ]


def test_failed_regeneration_hides_the_error_and_keeps_the_old_answer(
    chat_setup, caplog
):
    user_id, token, conversation_id, handler_for = chat_setup
    db.save_conversation(user_id, conversation_id, "Question", "Old answer", "seed")
    assistant_id = db.get_conversation_messages(user_id, conversation_id)[-1]["id"]
    client = _GeminiClient(
        [_chunk("Half a new")],
        failure=RuntimeError("private model detail"),
    )

    events = list(handler_for(client).unary_stream(
        _request(conversation_id, request_id="regen", mode="regenerate",
                 assistant_message_id=assistant_id),
        _Context(token),
    ))

    assert [event.WhichOneof("payload") for event in events] == [
        "started", "chunk", "error",
    ]
    assert events[-1].error.message == "Something went wrong. Please try again."
    assert "private model detail" in caplog.text
    assert [
        (row["role"], row["content"])
        for row in db.get_conversation_messages(user_id, conversation_id)
    ] == [("user", "Question"), ("assistant", "Old answer")]


def test_stop_before_saving_keeps_the_old_answer(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    db.save_conversation(user_id, conversation_id, "Question", "Old answer", "seed")
    assistant_id = db.get_conversation_messages(user_id, conversation_id)[-1]["id"]
    context = _Context(token)
    events = handler_for(_GeminiClient([_chunk("New answer")])).unary_stream(
        _request(conversation_id, request_id="regen", mode="regenerate",
                 assistant_message_id=assistant_id),
        context,
    )

    assert next(events).WhichOneof("payload") == "started"
    assert next(events).chunk.content == "New answer"
    context.cancel()
    assert list(events) == []
    assert db.get_conversation_messages(user_id, conversation_id)[-1]["content"] == "Old answer"


@pytest.mark.parametrize("limit, failure", [(-1, None), (180, httpx.ReadTimeout("slow"))])
def test_timeouts_end_with_an_error_and_save_nothing(chat_setup, monkeypatch, limit, failure):
    user_id, token, conversation_id, handler_for = chat_setup
    monkeypatch.setattr("backend.orchestrator.turns.TURN_TIMEOUT_SECONDS", limit)
    client = _GeminiClient([], failure=failure)

    events = list(handler_for(client).unary_stream(
        _request(conversation_id, mode="message"), _Context(token)))

    assert events[-1].WhichOneof("payload") == "error"
    assert db.get_conversation_messages(user_id, conversation_id) == []


@pytest.mark.parametrize("outcome", ["failed", "stopped", "blank"])
def test_unsuccessful_edit_keeps_the_original_messages(chat_setup, outcome):
    user_id, token, conversation_id, handler_for = chat_setup
    db.save_conversation(user_id, conversation_id, "Original", "Old answer", "seed")
    before = db.get_conversation_messages(user_id, conversation_id)
    failure = RuntimeError("down") if outcome == "failed" else None
    context = _Context(token)
    events = handler_for(_GeminiClient([_chunk("Partial")], failure=failure)).unary_stream(
        _request(conversation_id, message="   " if outcome == "blank" else "Edited",
                 request_id="edit", mode="edit", message_id=before[0]["id"]),
        context,
    )

    if outcome == "failed":
        list(events)
    elif outcome == "blank":
        with pytest.raises(_Abort):
            list(events)
    else:
        next(events)
        next(events)
        context.cancel()
        assert list(events) == []

    assert db.get_conversation_messages(user_id, conversation_id) == before


def _tool_call_chunk(name, **args):
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))],
                )
            )
        ]
    )


def _run_after_tools(chat_setup, calls):
    user_id, token, conversation_id, handler_for = chat_setup
    handler = handler_for(_GeminiClient([], calls=calls))
    events = list(
        handler.unary_stream(_request(conversation_id, mode="message"), _Context(token))
    )
    chunks = [e.chunk.content for e in events if e.WhichOneof("payload") == "chunk"]
    return events, chunks


def test_call_after_tools_streams_in_chunks(chat_setup):
    events, chunks = _run_after_tools(
        chat_setup,
        [
            [_tool_call_chunk("list_notes")],
            [_chunk("A"), _chunk("B"), _chunk("C")],
        ],
    )

    assert chunks == ["A", "B", "C"]
    assert events[-1].completed.full_text == "ABC"


def test_a_delete_all_reply_streams_with_no_typed_phrase(chat_setup):
    events, chunks = _run_after_tools(
        chat_setup,
        [
            [_tool_call_chunk("clear_notes")],
            [_chunk("Press Delete all on the card.")],
        ],
    )

    # A card confirms it: the reply streams as usual and asks for no phrase.
    assert events[-1].completed.full_text == "".join(chunks) == "Press Delete all on the card."



def test_after_tools_stream_keeps_incomplete_note(chat_setup):
    last = _chunk("cut")
    last.candidates[0].finish_reason = types.FinishReason.MAX_TOKENS
    events, chunks = _run_after_tools(
        chat_setup,
        [[_tool_call_chunk("list_notes")], [_chunk("A"), last]],
    )

    assert events[-1].completed.full_text.endswith(
        "[This reply was cut off at the length limit.]"
    )


def _turn_calls():
    return [
        [_tool_call_chunk("list_notes")],
        [_chunk("A"), _chunk("B")],
    ]


@pytest.mark.asyncio
async def test_run_turn_async_yields_turn_events(chat_setup):
    from backend.llm import runner

    user_id, _, conversation_id, _ = chat_setup

    def control():
        return TurnControl(conversation_id=conversation_id)

    fake = _GeminiClient([], calls=_turn_calls())
    actual = [
        tuple(event)
        async for event in runner.run_turn_async(
            "hi", fake, as_async_client(fake), "m", [], user_id, "req-async",
            control=control(),
        )
    ]

    assert [kind for kind, *_ in actual] == [
        "status", "status", "tool_result", "chunk", "chunk"]


def test_thought_parts_are_not_streamed(chat_setup):
    thought = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=types.Content(
                    role="model", parts=[types.Part(text="thinking...", thought=True)]
                )
            )
        ]
    )
    events, chunks = _run_after_tools(
        chat_setup,
        [[_tool_call_chunk("list_notes")], [thought, _chunk("Answer")]],
    )

    assert chunks == ["Answer"]
    assert events[-1].completed.full_text == "Answer"


# --- Stop, cancellation and the turn time limit, over a real grpc.aio server.


class _AioModels:
    """A native async fake: each call plays a script, optionally then hangs."""

    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = 0
        self.saw_cancel = False
        self.finished = asyncio.Event()

    async def count_tokens(self, *, model, contents):
        return SimpleNamespace(total_tokens=1)

    async def generate_content_stream(self, *, model, contents, config):
        self.calls += 1
        responses, hang = self.scripts.pop(0)

        async def stream():
            try:
                for response in responses:
                    yield response
                if hang:
                    await asyncio.Event().wait()  # never fires
            except asyncio.CancelledError:
                self.saw_cancel = True
                raise
            finally:
                self.finished.set()

        return stream()


class _TurnCall:
    """A turn run by the orchestrator's TurnRunner as a task, read like a
    streaming gRPC call. cancel() cancels the task, as a Stop does now."""

    def __init__(self, runner, request, who):
        self._events: asyncio.Queue = asyncio.Queue()
        self._task = asyncio.ensure_future(self._pump(runner, request, who))

    async def _pump(self, runner, request, who):
        try:
            async with contextlib.aclosing(runner.stream(request, who)) as events:
                async for event in events:
                    await self._events.put(event)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            await self._events.put(exc)
        finally:
            self._events.put_nowait(grpc.aio.EOF)

    async def read(self):
        item = await self._events.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        while (item := await self.read()) is not grpc.aio.EOF:
            yield item

    def cancel(self):
        return self._task.cancel()


class _TurnStub:
    """Chat's stub, with StreamMessage run in the orchestrator (plan 3)."""

    def __init__(self, chat_stub, runner, who):
        self._chat, self._runner, self._who = chat_stub, runner, who

    def StreamMessage(self, request, metadata=None, **_kwargs):
        return _TurnCall(self._runner, request, self._who)

    def __getattr__(self, name):
        return getattr(self._chat, name)


@pytest_asyncio.fixture
async def aio_chat(chat_setup):
    from backend.orchestrator import turns
    from backend.orchestrator.grpc_session import Identity

    user_id, token, conversation_id, _ = chat_setup
    models = _AioModels([])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = chat_service.create_server(port=port, host="127.0.0.1")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    sync_channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    chat_stub = chat_pb2_grpc.ChatServiceStub(channel)
    runner = turns.TurnRunner(
        chat_aio=chat_stub, chat_sync=chat_pb2_grpc.ChatServiceStub(sync_channel),
        gemini_client=SimpleNamespace(models=None), gemini_aio=SimpleNamespace(models=models),
        model="test-model", **records_stubs())
    try:
        yield SimpleNamespace(
            user_id=user_id,
            conversation_id=conversation_id,
            models=models,
            stub=_TurnStub(chat_stub, runner, Identity(user_id=user_id, timezone="UTC")),
            metadata=internal_metadata(token),
        )
    finally:
        sync_channel.close()
        await channel.close()
        await server.stop(grace=None)


def _payload(event):
    return event.WhichOneof("payload")


@pytest.mark.asyncio
async def test_stop_aborts_in_flight_gemini_call(aio_chat):
    aio_chat.models.scripts = [([_chunk("Partial")], True)]
    call = aio_chat.stub.StreamMessage(
        _request(aio_chat.conversation_id), metadata=aio_chat.metadata
    )
    assert _payload(await call.read()) == "started"
    assert _payload(await call.read()) == "chunk"

    call.cancel()
    await asyncio.wait_for(aio_chat.models.finished.wait(), 1.0)

    assert aio_chat.models.saw_cancel
    await asyncio.sleep(0.1)
    assert db.get_conversation_messages(
        aio_chat.user_id, aio_chat.conversation_id) == []


@pytest.mark.asyncio
async def test_stop_during_tool_keeps_write_and_starts_nothing(aio_chat, monkeypatch):
    aio_chat.models.scripts = [
        ([_tool_call_chunk("transfer_to_notes", instruction="save")], False),
        ([_tool_call_chunk("save_note", title="Kept", content="Body")], False),
        ([_chunk("Saved it.")], False),
    ]
    real_dispatch = gemini_chat.dispatch_tool_call
    tool_started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def slow_dispatch(*args, **kwargs):
        loop.call_soon_threadsafe(tool_started.set)
        time.sleep(0.3)
        return real_dispatch(*args, **kwargs)

    monkeypatch.setattr(gemini_chat, "dispatch_tool_call", slow_dispatch)
    call = aio_chat.stub.StreamMessage(
        _request(aio_chat.conversation_id), metadata=aio_chat.metadata
    )
    assert _payload(await call.read()) == "started"
    await asyncio.wait_for(tool_started.wait(), 2.0)

    call.cancel()
    for _ in range(50):  # the tool thread finishes its write (in records)
        await asyncio.sleep(0.1)
        if rec.notes(aio_chat.user_id, "Kept"):
            break

    assert [note["title"] for note in rec.notes(aio_chat.user_id, "Kept")] == ["Kept"]
    assert aio_chat.models.calls == 2  # the router and the specialist
    assert db.get_conversation_messages(
        aio_chat.user_id, aio_chat.conversation_id) == []


@pytest.mark.asyncio
async def test_cancel_during_save_never_half_writes(aio_chat, monkeypatch):
    aio_chat.models.scripts = [([_chunk("Whole answer")], False)]
    real_save = db.save_conversation
    save_started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def slow_save(*args, **kwargs):
        loop.call_soon_threadsafe(save_started.set)
        time.sleep(0.3)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(db, "save_conversation", slow_save)
    call = aio_chat.stub.StreamMessage(
        _request(aio_chat.conversation_id), metadata=aio_chat.metadata
    )
    await asyncio.wait_for(save_started.wait(), 2.0)

    call.cancel()
    await asyncio.sleep(0.6)

    # The shield lets a started save finish: both messages, never one.
    assert [
        row["role"] for row in db.get_conversation_messages(
            aio_chat.user_id, aio_chat.conversation_id)
    ] == ["user", "assistant"]


@pytest.mark.asyncio
async def test_a_cancelled_handler_retrieves_its_failed_save(aio_chat, monkeypatch):
    """A Stop claimed first makes the shielded save raise ReplyStopped after
    the handler was cancelled: the error is retrieved, never left for asyncio
    to log as "Task exception was never retrieved"."""
    import gc

    aio_chat.models.scripts = [([_chunk("Whole answer")], False)]
    save_started = asyncio.Event()
    loop = asyncio.get_running_loop()
    reported = []
    loop.set_exception_handler(lambda _loop, context: reported.append(context["message"]))

    def stopped_save(*args, **kwargs):
        loop.call_soon_threadsafe(save_started.set)
        time.sleep(0.3)
        raise db.ReplyStopped()

    monkeypatch.setattr(db, "save_conversation", stopped_save)
    call = aio_chat.stub.StreamMessage(
        _request(aio_chat.conversation_id), metadata=aio_chat.metadata
    )
    try:
        await asyncio.wait_for(save_started.wait(), 2.0)
        call.cancel()
        await asyncio.sleep(0.6)
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(None)
    assert not [m for m in reported if "never retrieved" in m]


def _messages(aio_chat):
    return [(m["role"], m["content"]) for m in db.get_conversation_messages(
        aio_chat.user_id, aio_chat.conversation_id)]


async def _claim_and_cancel(aio_chat, request, until):
    """Stop as the orchestrator does: claim, then cancel the stream; then wait
    until the service's shielded save has done what `until()` checks (a fixed
    0.3 s pause was too short on a loaded CI machine)."""
    call = aio_chat.stub.StreamMessage(request, metadata=aio_chat.metadata)
    assert _payload(await call.read()) == "started"
    assert _payload(await call.read()) == "chunk"
    db.claim_stop(aio_chat.user_id, aio_chat.conversation_id, request.request_id)
    call.cancel()
    await asyncio.wait_for(aio_chat.models.finished.wait(), 5.0)
    async with asyncio.timeout(5):
        while not until():
            await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_a_claimed_stop_is_saved_by_the_service(aio_chat):
    # The orchestrator may crash right after its claim: the service keeps the text.
    image = _upload(aio_chat.user_id, aio_chat.conversation_id)
    aio_chat.models.scripts = [([_chunk("Partial")], True)]

    await _claim_and_cancel(aio_chat, _request(
        aio_chat.conversation_id, attachment_ids=[image]),
        until=lambda: len(_messages(aio_chat)) == 2)

    assert _linked(aio_chat.user_id, aio_chat.conversation_id) == [
        ("user", "Hello", [image]), ("assistant", "Partial", []),
    ]
    # The orchestrator's backup save then finds the stop already saved.
    response = await aio_chat.stub.SaveConversation(chat_pb2.SaveConversationRequest(
        conversation_id=aio_chat.conversation_id, user_content="Hello",
        assistant_content="Parti", request_id="request-1", attachment_ids=[image],
    ), metadata=aio_chat.metadata)
    assert response.outcome == "saved"
    assert _messages(aio_chat) == [("user", "Hello"), ("assistant", "Partial")]


@pytest.mark.asyncio
async def test_a_claimed_stop_of_a_regeneration_is_saved_as_a_draft(aio_chat):
    db.save_conversation(aio_chat.user_id, aio_chat.conversation_id,
                         "Hello", "Old answer", "first")
    answer = _messages_with_ids(aio_chat)[-1]
    aio_chat.models.scripts = [([_chunk("New partial")], True)]

    await _claim_and_cancel(aio_chat, _request(
        aio_chat.conversation_id, mode="regenerate", request_id="again",
        assistant_message_id=answer), until=lambda: _drafts(aio_chat))

    assert _messages(aio_chat) == [("user", "Hello"), ("assistant", "Old answer")]
    drafts = db.list_stopped_drafts(aio_chat.user_id, aio_chat.conversation_id)
    assert [(d["mode"], d["target_message_id"], d["content"]) for d in drafts] == [
        ("regenerate", answer, "New partial")]


def _drafts(aio_chat):
    return db.list_stopped_drafts(aio_chat.user_id, aio_chat.conversation_id)


def _messages_with_ids(aio_chat):
    return [m["id"] for m in db.get_conversation_messages(
        aio_chat.user_id, aio_chat.conversation_id)]


@pytest.mark.asyncio
async def test_a_claimed_stop_of_an_edit_is_saved_as_a_draft(aio_chat):
    db.save_conversation(aio_chat.user_id, aio_chat.conversation_id,
                         "Hello", "Old answer", "first")
    question = _messages_with_ids(aio_chat)[0]
    aio_chat.models.scripts = [([_chunk("New partial")], True)]

    await _claim_and_cancel(aio_chat, _request(
        aio_chat.conversation_id, mode="edit", request_id="again",
        message="Hello again ", message_id=question), until=lambda: _drafts(aio_chat))

    assert _messages(aio_chat) == [("user", "Hello"), ("assistant", "Old answer")]
    drafts = db.list_stopped_drafts(aio_chat.user_id, aio_chat.conversation_id)
    assert [(d["mode"], d["prompt"], d["content"]) for d in drafts] == [
        ("edit", "Hello again", "New partial")]


@pytest.mark.asyncio
async def test_a_stop_claimed_during_the_final_save_keeps_the_full_reply(
    aio_chat, monkeypatch,
):
    # The claim beats the service's save of the finished reply (ReplyStopped):
    # the whole text is kept as the stopped reply.
    aio_chat.models.scripts = [([_chunk("Whole answer")], False)]
    real_save = db.save_conversation
    claimed = []

    def claim_first(user_id, conversation_id, *args, **kwargs):
        if not claimed:
            claimed.append(True)
            db.claim_stop(user_id, conversation_id, "request-1")
        return real_save(user_id, conversation_id, *args, **kwargs)

    monkeypatch.setattr(db, "save_conversation", claim_first)
    events = [
        _payload(event) async for event in aio_chat.stub.StreamMessage(
            _request(aio_chat.conversation_id), metadata=aio_chat.metadata, timeout=3)
    ]

    assert "completed" not in events  # the Stop's own ending, not a completion
    assert _messages(aio_chat) == [("user", "Hello"), ("assistant", "Whole answer")]


@pytest.mark.asyncio
async def test_a_failed_service_stop_save_leaves_the_backup_to_the_orchestrator(
    aio_chat, monkeypatch, caplog,
):
    aio_chat.models.scripts = [([_chunk("Partial")], True)]

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db, "save_conversation", broken)
    await _claim_and_cancel(aio_chat, _request(aio_chat.conversation_id),
                            until=lambda: "Stop save failed" in caplog.text)

    assert "Stop save failed: UNKNOWN" in caplog.text
    assert _messages(aio_chat) == []


@pytest.mark.asyncio
async def test_turn_timeout_sends_error(aio_chat, monkeypatch):
    monkeypatch.setattr("backend.orchestrator.turns.TURN_TIMEOUT_SECONDS", 0.2)
    aio_chat.models.scripts = [([_chunk("Slow")], True)]

    started = time.monotonic()
    events = [
        event async for event in aio_chat.stub.StreamMessage(
            _request(aio_chat.conversation_id), metadata=aio_chat.metadata,
            timeout=3,  # so a missing turn limit fails rather than hangs
        )
    ]

    assert time.monotonic() - started < 2.0
    assert [_payload(event) for event in events].count("error") == 1
    assert _payload(events[-1]) == "error"
    assert events[-1].error.message == "Something went wrong. Please try again."
    assert db.get_conversation_messages(
        aio_chat.user_id, aio_chat.conversation_id) == []


# --- Image attachments on a chat turn (Task 6).
from backend.chat import attachments  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"p" * 32


def _upload(user_id, conversation_id, key="img"):
    return attachments.save_attachment_idempotent(
        user_id, conversation_id, key, f"{key}.png", PNG
    )["id"]


def _linked(user_id, conversation_id):
    return [
        (row["role"], row["content"], [a["id"] for a in row["attachments"]])
        for row in db.get_conversation_messages(user_id, conversation_id)
    ]


def test_stream_saves_an_image_only_message_and_links_it(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    image = _upload(user_id, conversation_id)

    events = list(handler_for(_GeminiClient([_chunk("A cat.")])).unary_stream(
        _request(conversation_id, message="", mode="message", attachment_ids=[image]),
        _Context(token),
    ))

    assert events[-1].WhichOneof("payload") == "completed"
    assert _linked(user_id, conversation_id) == [
        ("user", "", [image]), ("assistant", "A cat.", []),
    ]
    assert db.get_conversation(user_id, conversation_id)["title"] == "Image"


def test_stream_rejects_blank_text_without_an_image(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup

    with pytest.raises(_Abort) as error:
        list(handler_for(_GeminiClient([_chunk("unused")])).unary_stream(
            _request(conversation_id, message="  ", mode="message"), _Context(token)))

    assert error.value.code == grpc.StatusCode.INVALID_ARGUMENT
    assert db.get_conversation_messages(user_id, conversation_id) == []


@pytest.mark.parametrize("case", ["foreign", "linked", "other_conversation", "duplicate"])
def test_stream_rejects_foreign_or_linked_or_other_conversation_attachment(chat_setup, case):
    user_id, token, conversation_id, handler_for = chat_setup
    if case == "foreign":
        other = make_user("other_user", "correct-horse")
        image = _upload(other, db.create_conversation(other)["id"])
    elif case == "other_conversation":
        image = _upload(user_id, db.create_conversation(user_id)["id"])
    else:
        image = _upload(user_id, conversation_id)
    if case == "linked":
        db.save_conversation(user_id, conversation_id, "Q", "A", "seed",
                             attachment_ids=[image])
    before = db.get_conversation_messages(user_id, conversation_id)
    ids = [image, image] if case == "duplicate" else [image]

    with pytest.raises(_Abort) as error:
        list(handler_for(_GeminiClient([_chunk("unused")])).unary_stream(
            _request(conversation_id, mode="message", attachment_ids=ids),
            _Context(token)))

    assert error.value.code == grpc.StatusCode.FAILED_PRECONDITION
    assert str(error.value) != "Invalid request."  # a message the user can read
    assert db.get_conversation_messages(user_id, conversation_id) == before


def test_stream_reports_expired_attachment(chat_setup, monkeypatch):
    user_id, token, conversation_id, handler_for = chat_setup
    image = _upload(user_id, conversation_id)
    monkeypatch.setattr(attachments, "ORPHAN_TTL_SECONDS", -10)

    with pytest.raises(_Abort) as error:
        list(handler_for(_GeminiClient([_chunk("unused")])).unary_stream(
            _request(conversation_id, mode="message", attachment_ids=[image]),
            _Context(token)))

    assert error.value.code == grpc.StatusCode.FAILED_PRECONDITION
    assert str(error.value) == "An attached image is no longer available."


def test_failed_generation_leaves_attachment_unlinked(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    image = _upload(user_id, conversation_id)
    client = _GeminiClient([_chunk("Half")], failure=RuntimeError("down"))

    events = list(handler_for(client).unary_stream(
        _request(conversation_id, mode="message", attachment_ids=[image]),
        _Context(token)))

    assert events[-1].WhichOneof("payload") == "error"
    assert db.get_conversation_messages(user_id, conversation_id) == []
    # Still pending (message_id NULL), so it can be sent again or purged.
    assert attachments.load_for_turn(user_id, conversation_id, [image])[0]["id"] == image


def test_prepare_turn_loads_the_images_of_a_new_message(chat_setup):
    user_id, _, conversation_id, _ = chat_setup
    image = _upload(user_id, conversation_id)

    *_, images = chat_service._prepare_turn(
        _request(conversation_id, mode="message", attachment_ids=[image]), user_id, "message")

    assert images == [{"id": image, "mime": "image/png", "data": PNG}]


def test_prepare_turn_gives_a_new_message_its_own_create_seed(chat_setup):
    user_id, _, conversation_id, _ = chat_setup

    def seed(text):
        *_, seed, _images = chat_service._prepare_turn(
            _request(conversation_id, mode="message", message=text), user_id, "message")
        return seed

    assert seed("boiler") == seed("boiler")
    assert seed("dentist") != seed("boiler")


def test_regenerate_reuses_message_attachments(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    image = _upload(user_id, conversation_id)
    db.save_conversation(user_id, conversation_id, "", "Old", "seed", attachment_ids=[image])
    assistant_id = db.get_conversation_messages(user_id, conversation_id)[1]["id"]
    request = _request(conversation_id, request_id="regen", mode="regenerate",
                       assistant_message_id=assistant_id)

    *_, images = chat_service._prepare_turn(request, user_id, "regenerate")
    events = list(handler_for(_GeminiClient([_chunk("New")])).unary_stream(
        request, _Context(token)))

    assert images == [{"id": image, "mime": "image/png", "data": PNG}]
    assert events[-1].WhichOneof("payload") == "completed"
    assert _linked(user_id, conversation_id) == [
        ("user", "", [image]), ("assistant", "New", []),
    ]


def test_edit_with_blank_text_needs_linked_images(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    image = _upload(user_id, conversation_id)
    db.save_conversation(user_id, conversation_id, "With image", "A1", "s1",
                         attachment_ids=[image])
    db.save_conversation(user_id, conversation_id, "No image", "A2", "s2")
    rows = db.get_conversation_messages(user_id, conversation_id)
    with_image, without_image = rows[0]["id"], rows[2]["id"]

    with pytest.raises(_Abort) as error:
        list(handler_for(_GeminiClient([_chunk("unused")])).unary_stream(
            _request(conversation_id, message=" ", request_id="e1", mode="edit",
                     message_id=without_image), _Context(token)))
    assert error.value.code == grpc.StatusCode.INVALID_ARGUMENT

    request = _request(conversation_id, message=" ", request_id="e2", mode="edit",
                       message_id=with_image)
    *_, images = chat_service._prepare_turn(request, user_id, "edit")
    events = list(handler_for(_GeminiClient([_chunk("Edited")])).unary_stream(
        request, _Context(token)))

    assert [image_["id"] for image_ in images] == [image]
    assert events[-1].WhichOneof("payload") == "completed"
    assert _linked(user_id, conversation_id) == [
        ("user", "", [image]), ("assistant", "Edited", []),
    ]


@pytest.mark.asyncio
async def test_stop_with_partial_text_links_attachments(aio_chat):
    image = _upload(aio_chat.user_id, aio_chat.conversation_id)

    response = await aio_chat.stub.SaveConversation(chat_pb2.SaveConversationRequest(
        conversation_id=aio_chat.conversation_id, user_content="",
        assistant_content="Partial", request_id="stopped", attachment_ids=[image],
    ), metadata=aio_chat.metadata)

    assert response.outcome == "saved"
    assert _linked(aio_chat.user_id, aio_chat.conversation_id) == [
        ("user", "", [image]), ("assistant", "Partial", []),
    ]
    conversation = await aio_chat.stub.GetConversation(
        chat_pb2.GetConversationRequest(conversation_id=aio_chat.conversation_id),
        metadata=aio_chat.metadata)
    assert [
        [(a.id, a.mime, a.filename, a.size_bytes) for a in m.attachments]
        for m in conversation.messages
    ] == [[(image, "image/png", "img.png", len(PNG))], []]


@pytest.mark.asyncio
async def test_save_conversation_rejects_blank_text_without_an_image(aio_chat):
    with pytest.raises(grpc.aio.AioRpcError) as error:
        await aio_chat.stub.SaveConversation(chat_pb2.SaveConversationRequest(
            conversation_id=aio_chat.conversation_id, user_content=" ",
            assistant_content="Partial", request_id="stopped",
        ), metadata=aio_chat.metadata)

    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert db.get_conversation_messages(aio_chat.user_id, aio_chat.conversation_id) == []


@pytest.mark.asyncio
async def test_save_conversation_reports_an_unusable_attachment(aio_chat):
    image = _upload(aio_chat.user_id, aio_chat.conversation_id)
    db.save_conversation(aio_chat.user_id, aio_chat.conversation_id, "Q", "A", "seed",
                         attachment_ids=[image])

    with pytest.raises(grpc.aio.AioRpcError) as error:
        await aio_chat.stub.SaveConversation(chat_pb2.SaveConversationRequest(
            conversation_id=aio_chat.conversation_id, user_content="Again",
            assistant_content="Partial", request_id="stopped", attachment_ids=[image],
        ), metadata=aio_chat.metadata)

    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert len(db.get_conversation_messages(aio_chat.user_id, aio_chat.conversation_id)) == 2


@pytest.mark.asyncio
async def test_stopped_edit_draft_allows_blank_prompt_only_with_linked_images(aio_chat):
    user_id, conversation_id = aio_chat.user_id, aio_chat.conversation_id
    image = _upload(user_id, conversation_id)
    db.save_conversation(user_id, conversation_id, "With image", "A1", "s1",
                         attachment_ids=[image])
    db.save_conversation(user_id, conversation_id, "No image", "A2", "s2")
    rows = db.get_conversation_messages(user_id, conversation_id)
    revision = db.conversation_revision(user_id, conversation_id)

    def draft(target, request_id):
        return aio_chat.stub.SaveStoppedDraft(chat_pb2.SaveStoppedDraftRequest(
            conversation_id=conversation_id, mode="edit", target_message_id=target,
            prompt="", content="Partial", request_id=request_id, revision=revision,
        ), metadata=aio_chat.metadata)

    with pytest.raises(grpc.aio.AioRpcError) as error:
        await draft(rows[2]["id"], "d1")
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    assert (await draft(rows[0]["id"], "d2")).outcome == "saved"


@pytest.mark.asyncio
async def test_an_update_streams_its_undo_to_the_browser_but_not_to_the_model(chat_setup):
    from backend.llm import runner

    user_id, _, conversation_id, _ = chat_setup
    note_id = records_data.save_note(user_id, "Pet", "Dog Miso")
    fake = _GeminiClient([], calls=[
        [_tool_call_chunk("list_notes")],
        [_tool_call_chunk("update_note", note_id=note_id, title="Pet", content="Cat Luna")],
        [_chunk("Done")],
    ])
    events = [
        tuple(event)
        async for event in runner.run_turn_async(
            "my pet is a cat now", fake, as_async_client(fake), "m", [], user_id, "req-undo",
            control=TurnControl(conversation_id=conversation_id),
        )
    ]

    [update] = [e for e in events if e[0] == "tool_result" and e[1] == "update_note"]
    assert update[2]["status"] == "📝 Note updated"
    assert update[2]["undo"] == {
        "before": {"title": "Pet", "content": "Dog Miso"},
        "after": {"title": "Pet", "content": "Cat Luna"},
    }
    _, contents, _ = fake.models.stream_calls[-1]
    [seen] = [
        part.function_response.response
        for content in contents for part in content.parts or []
        if part.function_response and part.function_response.name == "update_note"
    ]
    assert "undo" not in json.dumps(seen) and "Miso" not in json.dumps(seen)


@pytest.mark.asyncio
async def test_a_saved_note_shows_its_text_to_the_browser_only(chat_setup):
    from backend.llm import runner

    user_id, _, conversation_id, _ = chat_setup
    fake = _GeminiClient([], calls=[
        [_tool_call_chunk("save_note", title="Pet", content="Dog Miso")],
        [_chunk("Saved")],
    ])
    events = [
        tuple(event)
        async for event in runner.run_turn_async(
            "note my pet", fake, as_async_client(fake), "m", [], user_id, "req-note",
            control=TurnControl(conversation_id=conversation_id),
        )
    ]

    [saved] = [e for e in events if e[0] == "tool_result" and e[1] == "save_note"]
    assert saved[2]["status"] == "📝 Note added"
    assert saved[2]["content"] == "Dog Miso"
    _, contents, _ = fake.models.stream_calls[-1]
    [seen] = [
        part.function_response.response
        for content in contents for part in content.parts or []
        if part.function_response and part.function_response.name == "save_note"
    ]
    assert "content" not in json.dumps(seen)
