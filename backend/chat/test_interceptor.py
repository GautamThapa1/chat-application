"""Chat rejects calls without the orchestrator's identity and knows who is calling.

Callers prove they are the orchestrator with the internal token and name the user
(x-user-id); chat never sees a session token. Sign-in itself is the auth
service's (backend/auth).
"""

import asyncio
import socket
import time

import grpc
import pytest
import pytest_asyncio

from backend.chat.grpc_test_support import make_user
from backend.llm.embeddings import note_content_hash
import backend.chat.db as db
from backend.generated import chat_pb2, chat_pb2_grpc
from backend.chat import chat_service
from backend.chat.grpc_test_support import internal_metadata
from backend.internal_auth import InternalInterceptor, current_user_id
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
    """A user the orchestrator would name: chat's local row for alice."""
    return make_user("alice", "correct-horse")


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
            _note_request(), metadata=internal_metadata("garbage")
        ))
    assert err.value.code() == grpc.StatusCode.UNAUTHENTICATED


@pytest.mark.asyncio
async def test_protected_call_with_valid_token_succeeds(aio_stub):
    response = (await aio_stub.SaveNote(
        _note_request(), metadata=internal_metadata(_token())
    ))
    assert response.note.id > 0


@pytest.mark.asyncio
async def test_conversations_notes_and_tasks_are_isolated(aio_stub):
    user_alice = make_user("alice")
    user_bob = make_user("bob")
    token_a = user_alice
    token_b = user_bob
    metadata_a = internal_metadata(token_a)
    metadata_b = internal_metadata(token_b)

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

    token_a = user_alice
    metadata_a = internal_metadata(token_a)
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
    user_alice = make_user("alice")
    user_bob = make_user("bob")
    token_a = user_alice
    token_b = user_bob
    metadata_a = internal_metadata(token_a)
    metadata_b = internal_metadata(token_b)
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
    user_alice = make_user("alice")
    user_bob = make_user("bob")
    token_a = user_alice
    token_b = user_bob
    metadata_a = internal_metadata(token_a)
    metadata_b = internal_metadata(token_b)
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
            metadata=internal_metadata("invalid"),
        ))
    assert invalid.value.code() == grpc.StatusCode.UNAUTHENTICATED


class _Aborted(Exception):
    pass


class _FakeContext:
    def __init__(self, token, trace_id=None):
        self._metadata = internal_metadata(token)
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
    user_id = make_user("alice", "correct-horse")
    token = user_id

    seen = []

    async def inner(request, context):
        seen.append(current_user_id())
        return "ok"

    handler = await InternalInterceptor().intercept_service(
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
    user_id = make_user("alice", "correct-horse")
    token = user_id

    seen = []

    async def inner(request, context):
        seen.append((current_user_id(), get_trace_id()))
        yield "first"
        seen.append((current_user_id(), get_trace_id()))
        yield "second"

    handler = await InternalInterceptor().intercept_service(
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

    handler = await InternalInterceptor().intercept_service(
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
    metadata = internal_metadata(_token())
    slow = asyncio.ensure_future(aio_stub.ListConversations(
        chat_pb2.ListConversationsRequest(), metadata=metadata
    ))
    await asyncio.sleep(0.1)  # the slow RPC is now sleeping in its thread

    started = time.monotonic()
    await aio_stub.ListTasks(  # another call, from another user, meanwhile
        chat_pb2.ListTasksRequest(), metadata=internal_metadata(make_user("bob"))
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
    carol = make_user("carol")

    await aio_stub.ListTasks(
        chat_pb2.ListTasksRequest(), metadata=internal_metadata(carol)
    )

    assert seen == [(carol, carol)]


@pytest.mark.asyncio
async def test_client_and_bidi_streaming_rpcs_are_refused():
    async def collect(request_iterator, context):
        return chat_pb2.ListTasksResponse()

    async def echo(request_iterator, context):
        async for request in request_iterator:
            yield request

    server = grpc.aio.server(interceptors=[InternalInterceptor()])
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
        "chat.ChatService",
        {
            "Upload": grpc.stream_unary_rpc_method_handler(
                collect,
                request_deserializer=chat_pb2.ListTasksRequest.FromString,
                response_serializer=chat_pb2.ListTasksResponse.SerializeToString,
            ),
            "Chat": grpc.stream_stream_rpc_method_handler(
                echo,
                request_deserializer=chat_pb2.ListTasksRequest.FromString,
                response_serializer=chat_pb2.ListTasksRequest.SerializeToString,
            ),
        },
    ),))
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    try:
        upload = channel.stream_unary(
            "/chat.ChatService/Upload",
            request_serializer=chat_pb2.ListTasksRequest.SerializeToString,
            response_deserializer=chat_pb2.ListTasksResponse.FromString,
        )
        with pytest.raises(grpc.RpcError) as refused:
            await upload(iter([chat_pb2.ListTasksRequest()]))
        assert refused.value.code() == grpc.StatusCode.UNIMPLEMENTED

        chat = channel.stream_stream(
            "/chat.ChatService/Chat",
            request_serializer=chat_pb2.ListTasksRequest.SerializeToString,
            response_deserializer=chat_pb2.ListTasksRequest.FromString,
        )
        with pytest.raises(grpc.RpcError) as refused_bidi:
            async for _ in chat(iter([chat_pb2.ListTasksRequest()])):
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

    class TraceServicer(chat_pb2_grpc.ChatServiceServicer):
        async def StreamMessage(self, request, context):
            observed.append(get_trace_id())
            yield chat_pb2.ChatEvent(started=chat_pb2.Started())
            observed.append(get_trace_id())

    server = grpc.aio.server(interceptors=[InternalInterceptor()])
    chat_pb2_grpc.add_ChatServiceServicer_to_server(TraceServicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    stub = chat_pb2_grpc.ChatServiceStub(channel)
    try:
        with trace_context("trace-roundtrip"):
            [event async for event in stub.StreamMessage(
                chat_pb2.ChatTurnRequest(),
                metadata=internal_metadata(1) + (("x-trace-id", "trace-roundtrip"),))]
        [event async for event in stub.StreamMessage(
            chat_pb2.ChatTurnRequest(), metadata=internal_metadata(1))]
    finally:
        await channel.close()
        await server.stop(grace=None)

    assert observed == [
        "trace-roundtrip",
        "trace-roundtrip",
        "-",
        "-",
    ]


@pytest.mark.asyncio
async def test_chat_has_no_public_method(aio_stub):
    # Sign-in moved to the auth service: every chat RPC needs the internal identity.
    for call in (
        lambda: aio_stub.SaveNote(chat_pb2.SaveNoteRequest(title="t", content="c")),
        lambda: aio_stub.SearchConversations(chat_pb2.SearchConversationsRequest(keyword="abcd")),
        lambda: aio_stub.ListTasks(chat_pb2.ListTasksRequest()),
    ):
        with pytest.raises(grpc.RpcError) as refused:
            await call()
        assert refused.value.code() == grpc.StatusCode.UNAUTHENTICATED


@pytest.mark.asyncio
async def test_claim_stop_needs_a_session_and_claims(aio_stub):
    user_id = make_user("claimer", "correct-horse")
    cid = db.create_conversation(user_id, "Claim")["id"]
    request = chat_pb2.ClaimStopRequest(conversation_id=cid, request_id="r1")
    with pytest.raises(grpc.RpcError) as missing:
        await aio_stub.ClaimStop(request)
    assert missing.value.code() == grpc.StatusCode.UNAUTHENTICATED
    metadata = internal_metadata(user_id)
    assert (await aio_stub.ClaimStop(request, metadata=metadata)).outcome == "claimed"


# ---------- Unexpected handler failures are logged with their method and trace ----------

@pytest.mark.asyncio
async def test_a_crashing_handler_is_logged_with_its_method_and_trace(service_db, caplog):
    import logging
    user_id = make_user("alice", "correct-horse")
    token = user_id

    async def inner(request, context):
        raise RuntimeError("database is locked")

    handler = await InternalInterceptor().intercept_service(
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
    user_id = make_user("alice", "correct-horse")
    token = user_id

    async def inner(request, context):
        raise grpc.aio.AbortError("not found")

    handler = await InternalInterceptor().intercept_service(
        await _continuation_for(grpc.unary_unary_rpc_method_handler(inner)), _details("SaveNote"))
    with caplog.at_level(logging.ERROR), pytest.raises(grpc.aio.AbortError):
        await handler.unary_unary(object(), _FakeContext(token))
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
