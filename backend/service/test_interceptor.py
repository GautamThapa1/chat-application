"""The service must reject unauthenticated calls and know who is calling."""

import asyncio
import socket
import time

import grpc
import pytest
import pytest_asyncio

from backend.embeddings import note_content_hash
from backend.orchestrator.grpc_session import SessionStub
import backend.service.db as db
from backend.generated import chat_pb2, chat_pb2_grpc
from backend.service import auth_interceptor, chat_service
from backend.service.auth_interceptor import (
    SESSION_METADATA_KEY,
    AuthInterceptor,
    current_user_id,
)
from shared_common.common.log import get_trace_id, trace_context


@pytest.fixture
def service_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    db.init_db()


@pytest_asyncio.fixture
async def aio_stub(service_db):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    server = chat_service.create_server(port=port, host="127.0.0.1")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    try:
        yield chat_pb2_grpc.ChatServiceStub(channel)
    finally:
        await channel.close()
        await server.stop(grace=None)


def _token():
    user_id = db.register_user("alice", "correct-horse")
    return db.create_session(user_id)


def _note_request():
    return chat_pb2.SaveNoteRequest(title="t", content="c")


@pytest.mark.asyncio
async def test_protected_call_without_token_is_rejected(aio_stub):
    with pytest.raises(grpc.RpcError) as err:
        (await aio_stub.SaveNote(_note_request()))
    assert err.value.code() == grpc.StatusCode.UNAUTHENTICATED


@pytest.mark.asyncio
async def test_protected_call_with_garbage_token_is_rejected(aio_stub):
    with pytest.raises(grpc.RpcError) as err:
        (await aio_stub.SaveNote(
            _note_request(), metadata=((SESSION_METADATA_KEY, "garbage"),)
        ))
    assert err.value.code() == grpc.StatusCode.UNAUTHENTICATED


@pytest.mark.asyncio
async def test_protected_call_with_valid_token_succeeds(aio_stub):
    response = (await aio_stub.SaveNote(
        _note_request(), metadata=((SESSION_METADATA_KEY, _token()),)
    ))
    assert response.note.id > 0


@pytest.mark.asyncio
async def test_conversations_notes_and_tasks_are_isolated(aio_stub):
    (await aio_stub.Register(
        chat_pb2.RegisterRequest(username="alice", password="correct-horse")
    ))
    (await aio_stub.Register(
        chat_pb2.RegisterRequest(username="bob", password="another-horse")
    ))
    token_a = (await aio_stub.Login(
        chat_pb2.LoginRequest(username="alice", password="correct-horse")
    )).session_token
    token_b = (await aio_stub.Login(
        chat_pb2.LoginRequest(username="bob", password="another-horse")
    )).session_token
    metadata_a = ((SESSION_METADATA_KEY, token_a),)
    metadata_b = ((SESSION_METADATA_KEY, token_b),)

    conversation_a1 = (await aio_stub.CreateConversation(
        chat_pb2.CreateConversationRequest(title="Alice one"),
        metadata=metadata_a,
    )).conversation
    conversation_a2 = (await aio_stub.CreateConversation(
        chat_pb2.CreateConversationRequest(title="Alice two"),
        metadata=metadata_a,
    )).conversation
    (await aio_stub.SaveConversation(
        chat_pb2.SaveConversationRequest(
            user_content="A's first question",
            assistant_content="A's first answer",
            conversation_id=conversation_a1.conversation_id,
        ),
        metadata=metadata_a,
    ))
    (await aio_stub.SaveConversation(
        chat_pb2.SaveConversationRequest(
            user_content="A's second question",
            assistant_content="A's second answer",
            conversation_id=conversation_a2.conversation_id,
        ),
        metadata=metadata_a,
    ))
    note = (await aio_stub.SaveNote(
        chat_pb2.SaveNoteRequest(title="Alice private", content="secret"),
        metadata=metadata_a,
    ))
    task = (await aio_stub.CreateTask(
        chat_pb2.CreateTaskRequest(title="Alice task"),
        metadata=metadata_a,
    ))
    (await aio_stub.Logout(chat_pb2.LogoutRequest(session_token=token_a)))

    assert not (await aio_stub.ListConversations(
        chat_pb2.ListConversationsRequest(), metadata=metadata_b
    )).conversations
    with pytest.raises(grpc.RpcError) as get_error:
        (await aio_stub.GetConversation(
            chat_pb2.GetConversationRequest(
                conversation_id=conversation_a1.conversation_id
            ),
            metadata=metadata_b,
        ))
    assert get_error.value.code() == grpc.StatusCode.NOT_FOUND
    with pytest.raises(grpc.RpcError) as delete_error:
        (await aio_stub.DeleteConversation(
            chat_pb2.DeleteConversationRequest(
                conversation_id=conversation_a1.conversation_id
            ),
            metadata=metadata_b,
        ))
    assert delete_error.value.code() == grpc.StatusCode.NOT_FOUND
    with pytest.raises(grpc.RpcError) as save_error:
        (await aio_stub.SaveConversation(
            chat_pb2.SaveConversationRequest(
                user_content="intrusion",
                assistant_content="intrusion",
                conversation_id=conversation_a1.conversation_id,
            ),
            metadata=metadata_b,
        ))
    assert save_error.value.code() == grpc.StatusCode.NOT_FOUND

    conversation_b = (await aio_stub.CreateConversation(
        chat_pb2.CreateConversationRequest(title="Bob's chat"),
        metadata=metadata_b,
    )).conversation
    (await aio_stub.SaveConversation(
        chat_pb2.SaveConversationRequest(
            user_content="B's question",
            assistant_content="B's answer",
            conversation_id=conversation_b.conversation_id,
        ),
        metadata=metadata_b,
    ))
    assert not (await aio_stub.SearchNotes(
        chat_pb2.SearchNotesRequest(keyword="secret"), metadata=metadata_b
    )).notes
    assert (await aio_stub.ClearNotes(
        chat_pb2.ClearNotesRequest(), metadata=metadata_b
    )).deleted_count == 0
    assert not (await aio_stub.ListTasks(
        chat_pb2.ListTasksRequest(), metadata=metadata_b
    )).tasks
    assert not (await aio_stub.CompleteTask(
        chat_pb2.CompleteTaskRequest(task_id=task.task.id),
        metadata=metadata_b,
    )).success
    assert not (await aio_stub.DeleteTask(
        chat_pb2.DeleteTaskRequest(task_id=task.task.id),
        metadata=metadata_b,
    )).success
    assert not (await aio_stub.ReopenTask(
        chat_pb2.ReopenTaskRequest(task_id=task.task.id),
        metadata=metadata_b,
    )).success
    with pytest.raises(grpc.aio.AioRpcError) as bob_edit:
        await aio_stub.UpdateTask(
            chat_pb2.UpdateTaskRequest(task_id=task.task.id, title="Bob's", keep_deadline=True),
            metadata=metadata_b,
        )
    assert bob_edit.value.code() == grpc.StatusCode.NOT_FOUND
    assert (await aio_stub.ClearTasks(
        chat_pb2.ClearTasksRequest(), metadata=metadata_b
    )).deleted_count == 0

    token_a = (await aio_stub.Login(
        chat_pb2.LoginRequest(username="alice", password="correct-horse")
    )).session_token
    metadata_a = ((SESSION_METADATA_KEY, token_a),)
    alice_history = (await aio_stub.GetConversation(
        chat_pb2.GetConversationRequest(
            conversation_id=conversation_a1.conversation_id
        ),
        metadata=metadata_a,
    ))
    assert [message.content for message in alice_history.messages] == [
        "A's first question",
        "A's first answer",
    ]
    assert [item.title for item in (await aio_stub.ListConversations(
        chat_pb2.ListConversationsRequest(), metadata=metadata_a
    )).conversations] == ["Alice two", "Alice one"]
    assert (await aio_stub.SearchNotes(
        chat_pb2.SearchNotesRequest(keyword="secret"), metadata=metadata_a
    )).notes[0].id == note.note.id
    assert (await aio_stub.ClearNotes(
        chat_pb2.ClearNotesRequest(), metadata=metadata_a
    )).deleted_count == 1
    assert not (await aio_stub.SearchNotes(
        chat_pb2.SearchNotesRequest(keyword="secret"), metadata=metadata_a
    )).notes
    assert (await aio_stub.ListTasks(
        chat_pb2.ListTasksRequest(), metadata=metadata_a
    )).tasks[0].id == task.task.id
    # Alice can rename her task without touching its deadline.
    renamed = (await aio_stub.UpdateTask(
        chat_pb2.UpdateTaskRequest(task_id=task.task.id, title="Renamed", keep_deadline=True),
        metadata=metadata_a,
    )).task
    assert (renamed.title, renamed.due_at_utc) == ("Renamed", task.task.due_at_utc)
    with pytest.raises(grpc.aio.AioRpcError) as blank:
        await aio_stub.UpdateTask(
            chat_pb2.UpdateTaskRequest(task_id=task.task.id, title="  ", keep_deadline=True),
            metadata=metadata_a,
        )
    assert blank.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    # Alice can tick her task off and undo it.
    assert (await aio_stub.CompleteTask(
        chat_pb2.CompleteTaskRequest(task_id=task.task.id), metadata=metadata_a
    )).success
    assert (await aio_stub.ReopenTask(
        chat_pb2.ReopenTaskRequest(task_id=task.task.id, idempotency_key="undo-1"),
        metadata=metadata_a,
    )).success
    assert not (await aio_stub.ListTasks(
        chat_pb2.ListTasksRequest(), metadata=metadata_a
    )).tasks[0].completed
    # Bob's attempts above did not touch Alice's task; she can delete it herself.
    assert (await aio_stub.DeleteTask(
        chat_pb2.DeleteTaskRequest(task_id=task.task.id), metadata=metadata_a
    )).success
    assert not (await aio_stub.ListTasks(
        chat_pb2.ListTasksRequest(), metadata=metadata_a
    )).tasks


@pytest.mark.asyncio
async def test_note_embedding_rpcs_enforce_owner_and_support_semantic_search(aio_stub):
    (await aio_stub.Register(
        chat_pb2.RegisterRequest(username="alice", password="correct-horse")
    ))
    (await aio_stub.Register(
        chat_pb2.RegisterRequest(username="bob", password="another-horse")
    ))
    token_a = (await aio_stub.Login(
        chat_pb2.LoginRequest(username="alice", password="correct-horse")
    )).session_token
    token_b = (await aio_stub.Login(
        chat_pb2.LoginRequest(username="bob", password="another-horse")
    )).session_token
    metadata_a = ((SESSION_METADATA_KEY, token_a),)
    metadata_b = ((SESSION_METADATA_KEY, token_b),)
    note = (await aio_stub.SaveNote(
        chat_pb2.SaveNoteRequest(title="Garden", content="Grow tomatoes"),
        metadata=metadata_a,
    )).note

    with pytest.raises(grpc.RpcError) as update_error:
        (await aio_stub.UpdateNote(
            chat_pb2.UpdateNoteRequest(
                note_id=note.id,
                title="Stolen",
                content="Private",
            ),
            metadata=metadata_b,
        ))
    assert update_error.value.code() == grpc.StatusCode.NOT_FOUND

    request = chat_pb2.UpsertNoteEmbeddingRequest(
        note_id=note.id,
        embedding=[1.0, 0.0],
        embedding_model="test-model",
        content_hash=note_content_hash("Garden", "Grow tomatoes"),
    )
    assert not (await aio_stub.UpsertNoteEmbedding(request, metadata=metadata_b)).indexed
    assert not (await aio_stub.SearchNotesHybrid(
        chat_pb2.SearchNotesHybridRequest(
            embedding=[1.0, 0.0],
            embedding_model="test-model",
        ),
        metadata=metadata_b,
    )).notes
    assert (await aio_stub.UpsertNoteEmbedding(request, metadata=metadata_a)).indexed
    assert (await aio_stub.SearchNotesHybrid(
        chat_pb2.SearchNotesHybridRequest(
            embedding=[1.0, 0.0],
            embedding_model="test-model",
        ),
        metadata=metadata_a,
    )).notes[0].id == note.id

    assert not (await aio_stub.DeleteNote(
        chat_pb2.DeleteNoteRequest(note_id=note.id),
        metadata=metadata_b,
    )).success
    assert (await aio_stub.SearchNotes(chat_pb2.SearchNotesRequest(), metadata=metadata_a)).notes
    assert (await aio_stub.DeleteNote(
        chat_pb2.DeleteNoteRequest(note_id=note.id),
        metadata=metadata_a,
    )).success
    assert not (await aio_stub.SearchNotesHybrid(
        chat_pb2.SearchNotesHybridRequest(
            embedding=[1.0, 0.0],
            embedding_model="test-model",
        ),
        metadata=metadata_a,
    )).notes


@pytest.mark.asyncio
async def test_memory_rpcs_are_separate_owner_scoped_and_editable(aio_stub):
    (await aio_stub.Register(
        chat_pb2.RegisterRequest(username="alice", password="correct-horse")
    ))
    (await aio_stub.Register(
        chat_pb2.RegisterRequest(username="bob", password="another-horse")
    ))
    token_a = (await aio_stub.Login(
        chat_pb2.LoginRequest(username="alice", password="correct-horse")
    )).session_token
    token_b = (await aio_stub.Login(
        chat_pb2.LoginRequest(username="bob", password="another-horse")
    )).session_token
    metadata_a = ((SESSION_METADATA_KEY, token_a),)
    metadata_b = ((SESSION_METADATA_KEY, token_b),)
    memory = (await aio_stub.SaveMemory(
        chat_pb2.SaveMemoryRequest(
            title="Answer style",
            content="Prefers concise answers",
        ),
        metadata=metadata_a,
    )).memory
    note = (await aio_stub.SaveNote(
        chat_pb2.SaveNoteRequest(
            title="Answer style",
            content="Meeting notes about concise writing",
        ),
        metadata=metadata_a,
    )).note

    assert (await aio_stub.ListMemories(
        chat_pb2.ListMemoriesRequest(), metadata=metadata_a
    )).memories[0].id == memory.id
    assert (await aio_stub.SearchMemories(
        chat_pb2.SearchMemoriesRequest(keyword="concise"),
        metadata=metadata_a,
    )).memories[0].id == memory.id
    assert (await aio_stub.SearchNotes(
        chat_pb2.SearchNotesRequest(keyword="concise"),
        metadata=metadata_a,
    )).notes[0].id == note.id
    assert not (await aio_stub.SearchMemories(
        chat_pb2.SearchMemoriesRequest(keyword="meeting"),
        metadata=metadata_a,
    )).memories

    embedding = [1.0, 0.0]
    request = chat_pb2.UpsertMemoryEmbeddingRequest(
        memory_id=memory.id,
        embedding=embedding,
        embedding_model="test-model",
        content_hash=note_content_hash("Answer style", "Prefers concise answers"),
    )
    assert not (await aio_stub.UpsertMemoryEmbedding(
        request, metadata=metadata_b
    )).indexed
    assert (await aio_stub.UpsertMemoryEmbedding(request, metadata=metadata_a)).indexed
    assert (await aio_stub.SearchMemoriesHybrid(
        chat_pb2.SearchMemoriesHybridRequest(
            embedding=embedding,
            embedding_model="test-model",
        ),
        metadata=metadata_a,
    )).memories[0].id == memory.id

    with pytest.raises(grpc.RpcError) as update_error:
        (await aio_stub.UpdateMemory(
            chat_pb2.UpdateMemoryRequest(
                memory_id=memory.id,
                title="Stolen",
                content="Private",
            ),
            metadata=metadata_b,
        ))
    assert update_error.value.code() == grpc.StatusCode.NOT_FOUND
    updated = (await aio_stub.UpdateMemory(
        chat_pb2.UpdateMemoryRequest(
            memory_id=memory.id,
            title="Answer style",
            content="Now prefers detailed answers",
        ),
        metadata=metadata_a,
    )).memory
    assert updated.content == "Now prefers detailed answers"
    assert (await aio_stub.UpsertMemoryEmbedding(
        chat_pb2.UpsertMemoryEmbeddingRequest(
            memory_id=memory.id,
            embedding=embedding,
            embedding_model="test-model",
            content_hash=note_content_hash(
                "Answer style", "Now prefers detailed answers"
            ),
        ),
        metadata=metadata_a,
    )).indexed
    assert not (await aio_stub.DeleteMemory(
        chat_pb2.DeleteMemoryRequest(memory_id=memory.id),
        metadata=metadata_b,
    )).success
    assert (await aio_stub.DeleteMemory(
        chat_pb2.DeleteMemoryRequest(memory_id=memory.id),
        metadata=metadata_a,
    )).success
    assert not (await aio_stub.SearchMemories(
        chat_pb2.SearchMemoriesRequest(keyword="concise"),
        metadata=metadata_a,
    )).memories


@pytest.mark.asyncio
async def test_conversation_endpoints_require_a_valid_session(aio_stub):
    with pytest.raises(grpc.RpcError) as missing:
        (await aio_stub.ListConversations(chat_pb2.ListConversationsRequest()))
    assert missing.value.code() == grpc.StatusCode.UNAUTHENTICATED

    with pytest.raises(grpc.RpcError) as clear_notes:
        (await aio_stub.ClearNotes(chat_pb2.ClearNotesRequest()))
    assert clear_notes.value.code() == grpc.StatusCode.UNAUTHENTICATED

    with pytest.raises(grpc.RpcError) as clear_tasks:
        (await aio_stub.ClearTasks(chat_pb2.ClearTasksRequest()))
    assert clear_tasks.value.code() == grpc.StatusCode.UNAUTHENTICATED

    with pytest.raises(grpc.RpcError) as delete_task:
        (await aio_stub.DeleteTask(chat_pb2.DeleteTaskRequest(task_id=1)))
    assert delete_task.value.code() == grpc.StatusCode.UNAUTHENTICATED

    with pytest.raises(grpc.RpcError) as delete_note:
        (await aio_stub.DeleteNote(chat_pb2.DeleteNoteRequest(note_id=1)))
    assert delete_note.value.code() == grpc.StatusCode.UNAUTHENTICATED

    with pytest.raises(grpc.RpcError) as list_memories:
        (await aio_stub.ListMemories(chat_pb2.ListMemoriesRequest()))
    assert list_memories.value.code() == grpc.StatusCode.UNAUTHENTICATED

    with pytest.raises(grpc.RpcError) as invalid:
        (await aio_stub.GetConversation(
            chat_pb2.GetConversationRequest(conversation_id=1),
            metadata=((SESSION_METADATA_KEY, "invalid"),),
        ))
    assert invalid.value.code() == grpc.StatusCode.UNAUTHENTICATED


@pytest.mark.asyncio
async def test_public_methods_work_without_a_token(aio_stub):
    registered = (await aio_stub.Register(
        chat_pb2.RegisterRequest(username="bob", password="correct-horse")
    ))
    login = (await aio_stub.Login(
        chat_pb2.LoginRequest(username="bob", password="correct-horse")
    ))
    assert registered.user_id == login.user_id
    assert login.session_token


class _Aborted(Exception):
    pass


class _FakeContext:
    def __init__(self, token, trace_id=None):
        self._metadata = ((SESSION_METADATA_KEY, token),)
        if trace_id is not None:
            self._metadata += (("x-trace-id", trace_id),)

    def invocation_metadata(self):
        return self._metadata

    async def abort(self, code, details):
        raise _Aborted(f"aborted: {code}")


def _details(method):
    return type("D", (), {"method": f"/chat.ChatService/{method}"})()


async def _continuation_for(handler):
    async def continuation(_details):
        return handler

    return continuation


@pytest.mark.asyncio
async def test_handler_can_see_authenticated_user_id(service_db):
    user_id = db.register_user("alice", "correct-horse")
    token = db.create_session(user_id)

    seen = []

    async def inner(request, context):
        seen.append(current_user_id())
        return "ok"

    handler = await AuthInterceptor().intercept_service(
        await _continuation_for(grpc.unary_unary_rpc_method_handler(inner)),
        _details("SaveNote"),
    )

    assert await handler.unary_unary(object(), _FakeContext(token)) == "ok"
    assert seen == [user_id]
    with pytest.raises(RuntimeError):
        current_user_id()


@pytest.mark.asyncio
async def test_unary_stream_handler_keeps_authenticated_user_for_generator_lifetime(
    service_db,
):
    user_id = db.register_user("alice", "correct-horse")
    token = db.create_session(user_id)

    seen = []

    async def inner(request, context):
        seen.append((current_user_id(), get_trace_id()))
        yield "first"
        seen.append((current_user_id(), get_trace_id()))
        yield "second"

    handler = await AuthInterceptor().intercept_service(
        await _continuation_for(grpc.unary_stream_rpc_method_handler(inner)),
        _details("StreamMessage"),
    )

    stream = handler.unary_stream(object(), _FakeContext(token, "trace-stream"))
    assert [item async for item in stream] == ["first", "second"]
    assert seen == [(user_id, "trace-stream"), (user_id, "trace-stream")]
    with pytest.raises(RuntimeError):
        current_user_id()
    assert get_trace_id() == "-"


@pytest.mark.asyncio
async def test_bad_session_aborts_a_direct_handler_call(service_db):
    async def inner(request, context):
        raise AssertionError("must not run")

    handler = await AuthInterceptor().intercept_service(
        await _continuation_for(grpc.unary_unary_rpc_method_handler(inner)),
        _details("SaveNote"),
    )
    with pytest.raises(_Aborted, match="UNAUTHENTICATED"):
        await handler.unary_unary(object(), _FakeContext("garbage"))


@pytest.mark.asyncio
async def test_slow_db_call_does_not_block_other_rpcs(aio_stub, monkeypatch):
    real_list = db.list_conversations

    def slow_list(*args, **kwargs):
        time.sleep(1.0)
        return real_list(*args, **kwargs)

    monkeypatch.setattr(db, "list_conversations", slow_list)
    metadata = ((SESSION_METADATA_KEY, _token()),)
    slow = asyncio.ensure_future(aio_stub.ListConversations(
        chat_pb2.ListConversationsRequest(), metadata=metadata
    ))
    await asyncio.sleep(0.1)  # the slow RPC is now sleeping in its thread

    started = time.monotonic()
    await aio_stub.ValidateSession(
        chat_pb2.ValidateSessionRequest(session_token="none")
    )
    elapsed = time.monotonic() - started

    await slow
    assert elapsed < 0.3


@pytest.mark.asyncio
async def test_current_user_visible_inside_thread_work(aio_stub, monkeypatch):
    seen = []

    def recording_get_tasks(user_id):
        seen.append((user_id, current_user_id()))
        return []

    monkeypatch.setattr(db, "get_tasks", recording_get_tasks)
    login = await aio_stub.Register(
        chat_pb2.RegisterRequest(username="carol", password="correct-horse")
    )
    token = (await aio_stub.Login(
        chat_pb2.LoginRequest(username="carol", password="correct-horse")
    )).session_token

    await aio_stub.ListTasks(
        chat_pb2.ListTasksRequest(), metadata=((SESSION_METADATA_KEY, token),)
    )

    assert seen == [(login.user_id, login.user_id)]


@pytest.mark.asyncio
async def test_client_and_bidi_streaming_rpcs_are_refused():
    async def collect(request_iterator, context):
        return chat_pb2.LogoutResponse()

    async def echo(request_iterator, context):
        async for request in request_iterator:
            yield request

    server = grpc.aio.server(interceptors=[AuthInterceptor()])
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
        "chat.ChatService",
        {
            "Upload": grpc.stream_unary_rpc_method_handler(
                collect,
                request_deserializer=chat_pb2.LogoutRequest.FromString,
                response_serializer=chat_pb2.LogoutResponse.SerializeToString,
            ),
            "Chat": grpc.stream_stream_rpc_method_handler(
                echo,
                request_deserializer=chat_pb2.LogoutRequest.FromString,
                response_serializer=chat_pb2.LogoutRequest.SerializeToString,
            ),
        },
    ),))
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    try:
        upload = channel.stream_unary(
            "/chat.ChatService/Upload",
            request_serializer=chat_pb2.LogoutRequest.SerializeToString,
            response_deserializer=chat_pb2.LogoutResponse.FromString,
        )
        with pytest.raises(grpc.RpcError) as refused:
            await upload(iter([chat_pb2.LogoutRequest()]))
        assert refused.value.code() == grpc.StatusCode.UNIMPLEMENTED

        chat = channel.stream_stream(
            "/chat.ChatService/Chat",
            request_serializer=chat_pb2.LogoutRequest.SerializeToString,
            response_deserializer=chat_pb2.LogoutRequest.FromString,
        )
        with pytest.raises(grpc.RpcError) as refused_bidi:
            async for _ in chat(iter([chat_pb2.LogoutRequest()])):
                pass
        assert refused_bidi.value.code() == grpc.StatusCode.UNIMPLEMENTED
    finally:
        await channel.close()
        await server.stop(grace=None)


def test_trace_context_resets_after_exit():
    assert get_trace_id() == "-"
    with trace_context("trace-test"):
        assert get_trace_id() == "trace-test"
    assert get_trace_id() == "-"


@pytest.mark.asyncio
async def test_trace_id_crosses_grpc_stream_and_resets(monkeypatch):
    observed = []
    monkeypatch.setattr(db, "get_session_user", lambda token: 1)

    class TraceServicer(chat_pb2_grpc.ChatServiceServicer):
        async def StreamMessage(self, request, context):
            observed.append(get_trace_id())
            yield chat_pb2.ChatEvent(started=chat_pb2.Started())
            observed.append(get_trace_id())

    server = grpc.aio.server(interceptors=[AuthInterceptor()])
    chat_pb2_grpc.add_ChatServiceServicer_to_server(TraceServicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    stub = SessionStub(chat_pb2_grpc.ChatServiceStub(channel), "session")
    try:
        with trace_context("trace-roundtrip"):
            [event async for event in stub.StreamMessage(chat_pb2.ChatTurnRequest())]
        [event async for event in stub.StreamMessage(chat_pb2.ChatTurnRequest())]
    finally:
        await channel.close()
        await server.stop(grace=None)

    assert observed == [
        "trace-roundtrip",
        "trace-roundtrip",
        "-",
        "-",
    ]


def test_unknown_methods_are_protected_by_default():
    assert "/chat.ChatService/SaveNote" not in auth_interceptor.PUBLIC_METHODS
    assert "/chat.ChatService/SearchNotesHybrid" not in auth_interceptor.PUBLIC_METHODS
    assert "/chat.ChatService/SearchConversations" not in auth_interceptor.PUBLIC_METHODS
    assert "/chat.ChatService/ListTasks" not in auth_interceptor.PUBLIC_METHODS


@pytest.mark.asyncio
@pytest.mark.parametrize("valid", [True, False])
async def test_validate_session_uses_one_database_lookup(aio_stub, monkeypatch, valid):
    user_id = db.register_user("lookup_user", "correct-horse")
    token = db.create_session(user_id) if valid else "not-a-session"
    opened = []
    real_get_connection = db.get_connection

    def counting_get_connection():
        opened.append(True)
        return real_get_connection()

    monkeypatch.setattr(db, "get_connection", counting_get_connection)
    response = await aio_stub.ValidateSession(
        chat_pb2.ValidateSessionRequest(session_token=token)
    )

    assert len(opened) == 1
    assert (response.valid, response.user_id, response.username) == (
        (True, user_id, "lookup_user") if valid else (False, 0, "")
    )


@pytest.mark.asyncio
async def test_claim_stop_needs_a_session_and_claims(aio_stub):
    user_id = db.register_user("claimer", "correct-horse")
    cid = db.create_conversation(user_id, "Claim")["id"]
    request = chat_pb2.ClaimStopRequest(conversation_id=cid, request_id="r1")
    with pytest.raises(grpc.RpcError) as missing:
        await aio_stub.ClaimStop(request)
    assert missing.value.code() == grpc.StatusCode.UNAUTHENTICATED
    metadata = ((SESSION_METADATA_KEY, db.create_session(user_id)),)
    assert (await aio_stub.ClaimStop(request, metadata=metadata)).outcome == "claimed"
    assert "/chat.ChatService/ClaimStop" not in auth_interceptor.PUBLIC_METHODS


# ---------- Unexpected handler failures are logged with their method and trace ----------

@pytest.mark.asyncio
async def test_a_crashing_handler_is_logged_with_its_method_and_trace(service_db, caplog):
    import logging
    user_id = db.register_user("alice", "correct-horse")
    token = db.create_session(user_id)

    async def inner(request, context):
        raise RuntimeError("database is locked")

    handler = await AuthInterceptor().intercept_service(
        await _continuation_for(grpc.unary_unary_rpc_method_handler(inner)), _details("SaveNote"))
    from shared_common.common.log import _Context
    caplog.handler.addFilter(_Context())  # the app's handler adds the trace id the same way
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError):
        await handler.unary_unary(object(), _FakeContext(token, trace_id="abc123"))

    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert record.getMessage() == "RPC SaveNote failed"
    assert record.exc_info and record.request_id == "abc123"


@pytest.mark.asyncio
async def test_a_deliberate_abort_is_not_logged_as_a_failure(service_db, caplog):
    import logging
    user_id = db.register_user("alice", "correct-horse")
    token = db.create_session(user_id)

    async def inner(request, context):
        raise grpc.aio.AbortError("not found")

    handler = await AuthInterceptor().intercept_service(
        await _continuation_for(grpc.unary_unary_rpc_method_handler(inner)), _details("SaveNote"))
    with caplog.at_level(logging.ERROR), pytest.raises(grpc.aio.AbortError):
        await handler.unary_unary(object(), _FakeContext(token))
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.asyncio
async def test_public_methods_get_a_trace_and_failure_logging_too(service_db, caplog):
    import logging
    seen = []

    async def inner(request, context):
        seen.append(get_trace_id())
        raise RuntimeError("boom")

    handler = await AuthInterceptor().intercept_service(
        await _continuation_for(grpc.unary_unary_rpc_method_handler(inner)), _details("Login"))
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError):
        await handler.unary_unary(object(), _FakeContext("", trace_id="t-login"))
    assert seen == ["t-login"]
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR] == ["RPC Login failed"]
