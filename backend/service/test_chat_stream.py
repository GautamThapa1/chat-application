import asyncio
import json
from types import SimpleNamespace

import grpc
import httpx
import pytest
from google.genai import types

from backend.generated import chat_pb2
from backend.service import db
from backend.service.auth_interceptor import AuthInterceptor, SESSION_METADATA_KEY
from backend.service.chat_service import ChatServicer
from backend.service.gemini.fake_async import as_async_client
from backend.service.grpc_test_support import iterate_async
from backend.service.turn_control import TurnControl


class _Abort(Exception):
    def __init__(self, code, details):
        self.code = code
        super().__init__(details)


class _Context:
    def __init__(self, token):
        self._metadata = ((SESSION_METADATA_KEY, token),)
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


@pytest.fixture
def chat_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    monkeypatch.setenv(
        "QDRANT_COLLECTION_PREFIX",
        f"test_{tmp_path.name.replace('-', '_')}",
    )
    db.init_db()
    user_id = db.register_user("stream_user", "correct-horse")
    token = db.create_session(user_id)
    conversation = db.create_conversation(user_id, "New chat")

    def handler_for(client):
        servicer = ChatServicer(
            gemini_client=client, model="test-model", gemini_aio=as_async_client(client)
        )
        details = type("Details", (), {"method": "/chat.ChatService/StreamMessage"})()

        async def continuation(_details):
            return grpc.unary_stream_rpc_method_handler(servicer.StreamMessage)

        handler = asyncio.run(AuthInterceptor().intercept_service(continuation, details))
        # The tests step the async stream synchronously, one event per next().
        return SimpleNamespace(
            unary_stream=lambda request, context: iterate_async(
                lambda: handler.unary_stream(request, context)
            )
        )

    return user_id, token, conversation["id"], handler_for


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
        "backend.service.chat_service.gemini_chat.run_turn_async", run_turn_async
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
    with pytest.raises(GeneratorExit):
        next(events)

    # The orchestrator saves it through SaveConversation: one save, one owner.
    assert db.get_conversation_messages(user_id, conversation_id) == []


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
    with pytest.raises(GeneratorExit):
        next(events)
    assert db.get_conversation_messages(user_id, conversation_id)[-1]["content"] == "Old answer"


@pytest.mark.parametrize("limit, failure", [(-1, None), (180, httpx.ReadTimeout("slow"))])
def test_timeouts_end_with_an_error_and_save_nothing(chat_setup, monkeypatch, limit, failure):
    user_id, token, conversation_id, handler_for = chat_setup
    monkeypatch.setattr("backend.service.chat_service.TURN_TIMEOUT_SECONDS", limit)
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
        with pytest.raises(GeneratorExit):
            next(events)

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


def test_after_tools_stream_appends_confirmation_prompt(chat_setup):
    events, chunks = _run_after_tools(
        chat_setup,
        [
            [_tool_call_chunk("clear_notes")],
            [_chunk("Sure.")],
        ],
    )

    assert chunks[0] == "Sure."
    assert chunks[-1].startswith("\n\n") and len(chunks) == 2
    assert events[-1].completed.full_text.endswith(chunks[-1])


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
    from backend.service.gemini import runner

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

    assert [kind for kind, *_ in actual] == ["tool_result", "chunk", "chunk"]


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


def test_servicer_needs_an_async_client_when_given_a_gemini_client():
    with pytest.raises(ValueError, match="async Gemini client"):
        ChatServicer(gemini_client=_GeminiClient([]))
    ChatServicer()  # auth and database RPCs need no Gemini client
