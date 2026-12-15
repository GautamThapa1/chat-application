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
    return chat_pb2.CreateConversationRequest(title="t")


@pytest.mark.asyncio
async def test_protected_call_without_token_is_rejected(aio_stub):
    with pytest.raises(grpc.RpcError) as err:
        (await aio_stub.CreateConversation(_note_request()))
    assert err.value.code() == grpc.StatusCode.UNAUTHENTICATED


@pytest.mark.asyncio
async def test_protected_call_with_garbage_token_is_rejected(aio_stub):
    with pytest.raises(grpc.RpcError) as err:
        (await aio_stub.CreateConversation(
            _note_request(), metadata=internal_metadata("garbage")
        ))
    assert err.value.code() == grpc.StatusCode.UNAUTHENTICATED


@pytest.mark.asyncio
async def test_protected_call_with_valid_token_succeeds(aio_stub):
    response = (await aio_stub.CreateConversation(
        _note_request(), metadata=internal_metadata(_token())
    ))
    assert response.conversation.conversation_id > 0


@pytest.mark.asyncio
async def test_conversations_are_isolated(aio_stub):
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


@pytest.mark.asyncio
async def test_conversation_endpoints_require_a_valid_session(aio_stub):
    with pytest.raises(grpc.RpcError) as missing:
        (await aio_stub.ListConversations(chat_pb2.ListConversationsRequest()))
    assert missing.value.code() == grpc.StatusCode.UNAUTHENTICATED

    with pytest.raises(grpc.RpcError) as delete:
        (await aio_stub.DeleteConversation(chat_pb2.DeleteConversationRequest(conversation_id=1)))
    assert delete.value.code() == grpc.StatusCode.UNAUTHENTICATED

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
    await aio_stub.CreateConversation(  # another call, from another user, meanwhile
        chat_pb2.CreateConversationRequest(title="t"), metadata=internal_metadata(make_user("bob"))
    )
    elapsed = time.monotonic() - started

    await slow
    assert elapsed < 0.3


@pytest.mark.asyncio
async def test_current_user_visible_inside_thread_work(aio_stub, monkeypatch):
    seen = []

    real = db.list_conversations

    def recording_list(user_id, *args, **kwargs):
        seen.append((user_id, current_user_id()))
        return real(user_id, *args, **kwargs)

    monkeypatch.setattr(db, "list_conversations", recording_list)
    carol = make_user("carol")

    await aio_stub.ListConversations(
        chat_pb2.ListConversationsRequest(), metadata=internal_metadata(carol)
    )

    assert seen == [(carol, carol)]


@pytest.mark.asyncio
async def test_client_and_bidi_streaming_rpcs_are_refused():
    async def collect(request_iterator, context):
        return chat_pb2.ListConversationsResponse()

    async def echo(request_iterator, context):
        async for request in request_iterator:
            yield request

    server = grpc.aio.server(interceptors=[InternalInterceptor()])
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
        "chat.ChatService",
        {
            "Upload": grpc.stream_unary_rpc_method_handler(
                collect,
                request_deserializer=chat_pb2.ListConversationsRequest.FromString,
                response_serializer=chat_pb2.ListConversationsResponse.SerializeToString,
            ),
            "Chat": grpc.stream_stream_rpc_method_handler(
                echo,
                request_deserializer=chat_pb2.ListConversationsRequest.FromString,
                response_serializer=chat_pb2.ListConversationsRequest.SerializeToString,
            ),
        },
    ),))
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    try:
        upload = channel.stream_unary(
            "/chat.ChatService/Upload",
            request_serializer=chat_pb2.ListConversationsRequest.SerializeToString,
            response_deserializer=chat_pb2.ListConversationsResponse.FromString,
        )
        with pytest.raises(grpc.RpcError) as refused:
            await upload(iter([chat_pb2.ListConversationsRequest()]))
        assert refused.value.code() == grpc.StatusCode.UNIMPLEMENTED

        chat = channel.stream_stream(
            "/chat.ChatService/Chat",
            request_serializer=chat_pb2.ListConversationsRequest.SerializeToString,
            response_deserializer=chat_pb2.ListConversationsRequest.FromString,
        )
        with pytest.raises(grpc.RpcError) as refused_bidi:
            async for _ in chat(iter([chat_pb2.ListConversationsRequest()])):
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
async def test_trace_id_crosses_grpc_and_resets(monkeypatch):
    observed = []

    class TraceServicer(chat_pb2_grpc.ChatServiceServicer):
        async def ClaimStop(self, request, context):
            observed.append(get_trace_id())
            return chat_pb2.ClaimStopResponse(outcome="claimed")

    server = grpc.aio.server(interceptors=[InternalInterceptor()])
    chat_pb2_grpc.add_ChatServiceServicer_to_server(TraceServicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    stub = chat_pb2_grpc.ChatServiceStub(channel)
    try:
        with trace_context("trace-roundtrip"):
            await stub.ClaimStop(
                chat_pb2.ClaimStopRequest(),
                metadata=internal_metadata(1) + (("x-trace-id", "trace-roundtrip"),))
        await stub.ClaimStop(chat_pb2.ClaimStopRequest(), metadata=internal_metadata(1))
    finally:
        await channel.close()
        await server.stop(grace=None)

    assert observed == ["trace-roundtrip", "-"]


@pytest.mark.asyncio
async def test_chat_has_no_public_method(aio_stub):
    # Sign-in moved to the auth service: every chat RPC needs the internal identity.
    for call in (
        lambda: aio_stub.CreateConversation(chat_pb2.CreateConversationRequest(title="t")),
        lambda: aio_stub.SearchConversations(chat_pb2.SearchConversationsRequest(keyword="abcd")),
        lambda: aio_stub.ListConversations(chat_pb2.ListConversationsRequest()),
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
