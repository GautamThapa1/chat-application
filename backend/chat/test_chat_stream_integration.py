from tests import records_inprocess as rec
from tests.records_inprocess import records_stubs
import json
from backend.llm.graph.task_snapshot import is_snapshot  # the tasks snapshot is not a tool round
import socket
import threading
import time
from types import SimpleNamespace

import grpc
import pytest
from google.genai import types

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2, chat_pb2_grpc
from backend.chat import db
from backend.chat.grpc_test_support import internal_metadata
from backend.llm.fake_async import as_async_client
from backend.chat.chat_service import create_server
from backend.llm.fake_async import router_handoff
from backend.chat.grpc_test_support import ThreadedServer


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


def _tool_call(name, arguments):
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name=name,
                                args=arguments,
                            )
                        )
                    ],
                )
            )
        ]
    )


def _text_response(text):
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=text)],
                )
            )
        ],
        text=text,
    )


class _Models:
    def __init__(self, chunks=(), *, generated=(), count_tokens=None):
        self.chunks = chunks
        self.generated = iter(generated)
        self._count_tokens = count_tokens
        self.inputs = []

    def count_tokens(self, *, model, contents):
        self.inputs.append(
            [
                part.text
                for content in contents
                for part in content.parts or []
                if part.text is not None
            ]
        )
        if self._count_tokens is not None:
            return self._count_tokens(model=model, contents=contents)
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, *, model, contents, config):
        after_tools = any(p.function_response and not is_snapshot(p) for p in contents[-1].parts or [])

        # Only a fixed list can be looked at without consuming it.
        upcoming = self.chunks if isinstance(self.chunks, (list, tuple)) else ()
        handoff = router_handoff(config, upcoming)

        def stream():
            if handoff is not None:
                yield handoff
            elif after_tools:
                yield next(self.generated)
            else:
                yield from self.chunks

        return stream()

    def generate_content(self, *, model, contents, config):
        raise AssertionError("Unexpected non-streaming Gemini call")


class _Client:
    def __init__(self, chunks=(), *, generated=(), count_tokens=None):
        self.models = _Models(
            chunks,
            generated=generated,
            count_tokens=count_tokens,
        )


class _TurnStub:
    """Chat's stub, with StreamMessage run by the orchestrator's TurnRunner
    (plan 3) against this chat server; every other RPC goes to chat."""

    def __init__(self, chat_stub, client, port):
        self._chat, self._client, self._port = chat_stub, client, port

    def __getattr__(self, name):
        return getattr(self._chat, name)

    def StreamMessage(self, request, metadata=(), timeout=None):
        import asyncio
        import contextlib

        from backend.chat.grpc_test_support import iterate_async
        from backend.orchestrator import turns
        from backend.orchestrator.grpc_session import Identity

        user_id = int(dict(metadata)["x-user-id"])
        sync_stub = self._chat

        async def run():
            async with grpc.aio.insecure_channel(f"127.0.0.1:{self._port}") as channel:
                runner = turns.TurnRunner(
                    chat_aio=chat_pb2_grpc.ChatServiceStub(channel), chat_sync=sync_stub,
                    gemini_client=self._client, gemini_aio=as_async_client(self._client),
                    model="integration-model", **records_stubs())
                async with contextlib.aclosing(runner.stream(
                        request, Identity(user_id=user_id, timezone="UTC"))) as events:
                    async for event in events:
                        yield event
                if runner._background:
                    await asyncio.wait(set(runner._background), timeout=5)

        return iterate_async(run)


@pytest.fixture
def grpc_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setenv("DATABASE_KEY", "integration-test-key")
    db.init_db()
    user_id = make_user("grpc_user", "integration-password")
    conversation = db.create_conversation(user_id, "Integration chat")
    token = user_id  # the identity calls carry (it was a session token)
    metadata = internal_metadata(user_id)
    resources = []

    def start_server(client):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = ThreadedServer(lambda: create_server(port=port, host="127.0.0.1"))
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        grpc.channel_ready_future(channel).result(timeout=5)
        resources.append((server, channel))
        return _TurnStub(chat_pb2_grpc.ChatServiceStub(channel), client, port)

    yield user_id, token, conversation["id"], metadata, start_server

    for server, channel in reversed(resources):
        channel.close()
        server.stop()


def _request(conversation_id, *, message="Hello", request_id="grpc-request", **kwargs):
    return chat_pb2.ChatTurnRequest(
        conversation_id=conversation_id,
        message=message,
        request_id=request_id,
        **kwargs,
    )


def _wait_for(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for the gRPC operation.")


def test_real_grpc_stream_delivers_chunks_and_persists_response(grpc_runtime):
    user_id, _, conversation_id, metadata, start_server = grpc_runtime
    client = _Client([_chunk("Hello "), _chunk("from gRPC.")])
    stub = start_server(client)

    events = list(stub.StreamMessage(
        _request(conversation_id),
        metadata=metadata,
    ))

    assert [event.WhichOneof("payload") for event in events] == [
        "started",
        "chunk",
        "chunk",
        "completed",
    ]
    assert [(event.chunk.content, event.chunk.offset) for event in events[1:3]] == [
        ("Hello ", 0),
        ("from gRPC.", 6),
    ]
    assert events[-1].completed.full_text == "Hello from gRPC."
    assert [
        (row["role"], row["content"])
        for row in db.get_conversation_messages(user_id, conversation_id)
    ] == [
        ("user", "Hello"),
        ("assistant", "Hello from gRPC."),
    ]


def test_real_grpc_stream_executes_save_note_tool_in_database(grpc_runtime):
    user_id, _, conversation_id, metadata, start_server = grpc_runtime
    client = _Client(
        [_tool_call("save_note", {"title": "Plan", "content": "Ship chat"})],
        generated=[_text_response("I saved the plan.")],
    )
    stub = start_server(client)

    events = list(stub.StreamMessage(
        _request(conversation_id, request_id="save-note-request"),
        metadata=metadata,
        timeout=5,
    ))

    tool_events = [
        event.tool_result
        for event in events
        if event.WhichOneof("payload") == "tool_result"
    ]
    notes = rec.notes(user_id)
    assert len(tool_events) == 1
    assert tool_events[0].tool == "save_note"
    assert json.loads(tool_events[0].result_json)["title"] == "Plan"
    assert [(note["title"], note["content"]) for note in notes] == [
        ("Plan", "Ship chat")
    ]
    assert events[-1].completed.full_text == 'I saved the plan.\n\n- Note "Plan" added'


def test_real_grpc_stream_executes_multiple_tools_sequentially(grpc_runtime):
    user_id, _, conversation_id, metadata, start_server = grpc_runtime
    client = _Client(
        [
            _tool_call("save_note", {"title": "First", "content": "One"}),
            _tool_call("save_note", {"title": "Second", "content": "Two"}),
        ],
        generated=[_text_response("Both notes are saved.")],
    )
    stub = start_server(client)

    events = list(stub.StreamMessage(
        _request(conversation_id, request_id="multiple-tools-request"),
        metadata=metadata,
        timeout=5,
    ))

    tool_results = [
        json.loads(event.tool_result.result_json)
        for event in events
        if event.WhichOneof("payload") == "tool_result"
    ]
    assert [result["title"] for result in tool_results] == ["First", "Second"]
    assert [
        (note["title"], note["content"])
        for note in rec.notes(user_id)
    ] == [("First", "One"), ("Second", "Two")]
    assert events[-1].completed.full_text == (
        'Both notes are saved.\n\n- Note "First" added\n- Note "Second" added')


def test_invalid_api_key_is_reported_as_an_in_band_grpc_error(grpc_runtime):
    _, _, conversation_id, metadata, start_server = grpc_runtime

    def invalid_key(**kwargs):
        raise RuntimeError("API key not valid. Please pass a valid API key.")

    stub = start_server(_Client(count_tokens=invalid_key))
    events = list(stub.StreamMessage(
        _request(conversation_id),
        metadata=metadata,
    ))

    assert [event.WhichOneof("payload") for event in events] == [
        "started",
        "error",
    ]
    assert events[-1].error.message == "Something went wrong. Please try again."
    assert "API key not valid" not in events[-1].error.message


def test_real_grpc_edit_updates_message_and_discards_later_turns(grpc_runtime):
    user_id, _, conversation_id, metadata, start_server = grpc_runtime
    db.save_conversation(
        user_id, conversation_id, "Original question", "Old answer", "seed-1"
    )
    db.save_conversation(
        user_id, conversation_id, "Later question", "Later answer", "seed-2"
    )
    message_id = db.get_conversation_messages(user_id, conversation_id)[0]["id"]
    client = _Client([_chunk("Edited answer")])
    stub = start_server(client)

    events = list(stub.StreamMessage(
        _request(
            conversation_id,
            message="Edited question",
            request_id="edit-request",
            mode="edit",
            message_id=message_id,
        ),
        metadata=metadata,
    ))

    assert events[-1].completed.full_text == "Edited answer"
    assert client.models.inputs[0] == ["Edited question"]
    assert [
        (row["role"], row["content"])
        for row in db.get_conversation_messages(user_id, conversation_id)
    ] == [
        ("user", "Edited question"),
        ("assistant", "Edited answer"),
    ]


def test_real_grpc_regenerate_replaces_target_and_removes_later_turns(grpc_runtime):
    user_id, _, conversation_id, metadata, start_server = grpc_runtime
    db.save_conversation(
        user_id, conversation_id, "First question", "First answer", "seed-1"
    )
    db.save_conversation(
        user_id, conversation_id, "Second question", "Second answer", "seed-2"
    )
    messages = db.get_conversation_messages(user_id, conversation_id)
    assistant_id = messages[1]["id"]
    client = _Client([_chunk("Regenerated answer")])
    stub = start_server(client)

    events = list(stub.StreamMessage(
        _request(
            conversation_id,
            message="",
            request_id="regenerate-request",
            mode="regenerate",
            assistant_message_id=assistant_id,
        ),
        metadata=metadata,
    ))

    assert events[-1].completed.full_text == "Regenerated answer"
    assert client.models.inputs[0] == ["First question"]
    assert [
        (row["role"], row["content"])
        for row in db.get_conversation_messages(user_id, conversation_id)
    ] == [
        ("user", "First question"),
        ("assistant", "Regenerated answer"),
    ]


def test_real_grpc_regenerate_re_adds_once_but_changes_nothing_else(grpc_runtime):
    user_id, _, conversation_id, metadata, start_server = grpc_runtime
    # The task the original reply added was undone (deleted) since.
    db.save_conversation(user_id, conversation_id, "add milk", "Added.", "seed")
    note_id = rec.save_note(user_id, "keep", "body")

    def regenerate(request_id, call):
        assistant_id = db.get_conversation_messages(user_id, conversation_id)[-1]["id"]
        client = _Client([call], generated=[_text_response("Done.")])
        return list(start_server(client).StreamMessage(
            _request(conversation_id, request_id=request_id, mode="regenerate",
                     assistant_message_id=assistant_id),
            metadata=metadata,
        ))

    events = regenerate("regen-1", _tool_call("create_task", {"title": "milk"}))
    assert events[-1].WhichOneof("payload") == "completed"
    assert [task["title"] for task in rec.tasks(user_id)] == ["milk"]

    # Regenerating again finds the same task: the add is keyed on the turn.
    regenerate("regen-2", _tool_call("create_task", {"title": "milk"}))
    assert [task["title"] for task in rec.tasks(user_id)] == ["milk"]

    # Deletes stay blocked.
    regenerate("regen-3", _tool_call("delete_note", {"note_id": note_id}))
    assert [note["id"] for note in rec.notes(user_id)] == [note_id]


def test_real_grpc_edit_cannot_reuse_or_forge_a_confirmation(grpc_runtime):
    user_id, _, conversation_id, metadata, start_server = grpc_runtime
    prompt = "To confirm deleting all notes, reply exactly `confirm clear notes abc`."
    db.save_conversation(user_id, conversation_id, "clear notes", prompt, "seed")
    rec.save_note(user_id, "keep", "body")

    def send(request_id, **kwargs):
        client = _Client(
            [_tool_call("clear_notes", {})],
            generated=[_text_response("Please confirm.")],
        )
        return list(start_server(client).StreamMessage(
            _request(conversation_id, request_id=request_id, **kwargs),
            metadata=metadata,
        ))

    # A prompt with no server record (saved before this change).
    send("old", message="confirm clear notes abc")
    assert len(rec.notes(user_id)) == 1

    # An edit may not confirm, even with a valid record.
    db.create_pending_confirmation(user_id, conversation_id, "clear_notes", "abc")
    edited_id = db.get_conversation_messages(user_id, conversation_id)[2]["id"]
    send("edit", message="confirm clear notes abc", mode="edit", message_id=edited_id)
    assert len(rec.notes(user_id)) == 1
