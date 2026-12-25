"""A service tells how long its steps took, when asked (x-steps: 1). Real servers."""

import asyncio
import json
import socket
from types import SimpleNamespace

import grpc
import pytest

from backend import internal_auth
from backend.chat.grpc_test_support import internal_metadata
from shared_common.common import spans
from tests.test_internal_auth import TOKEN, _code, _serve

ASK = ((internal_auth.STEPS_KEY, "1"),)
WHO = (("x-internal-token", TOKEN), ("x-user-id", "7"))


async def steps_of(call) -> list[str]:
    """The names of the steps a finished call came back with."""
    text = dict(await call.trailing_metadata() or ()).get(internal_auth.STEPS_KEY)
    return [row[0] for row in json.loads(text)] if text else []


def serve(create, scenario):
    async def wrapped():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = create(port)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                await scenario(channel)
        finally:
            await server.stop(None)

    asyncio.run(wrapped())


def with_test_server(scenario):
    async def wrapped():
        server, channel = await _serve([], [])
        try:
            await scenario(channel)
        finally:
            await channel.close()
            await server.stop(None)

    asyncio.run(wrapped())


def test_steps_come_back_when_asked():
    async def scenario(channel):
        for method, metadata in (("Who", WHO), ("Public", ()), ("TokenOnly", WHO[:1])):
            call = channel.unary_unary(f"/test.Svc/{method}")(b"", metadata=(*metadata, *ASK))
            await call
            assert await steps_of(call) == [method]
    with_test_server(scenario)


def test_nothing_is_measured_unless_asked(monkeypatch):
    def fail(*args):
        raise AssertionError("recorded")

    monkeypatch.setattr(spans, "recording", fail)

    async def scenario(channel):
        call = channel.unary_unary("/test.Svc/Who")(b"", metadata=WHO)
        assert await call == b"ok"
        assert await steps_of(call) == []
    with_test_server(scenario)


def test_a_call_without_the_token_gets_no_steps():
    async def scenario(channel):
        call = channel.unary_unary("/test.Svc/Who")(b"", metadata=ASK)
        assert await _code(call) == grpc.StatusCode.UNAUTHENTICATED
        assert await steps_of(call) == []
    with_test_server(scenario)


def test_an_answer_does_not_fail_with_its_steps(monkeypatch, caplog):
    def fail(recording):
        raise RuntimeError("private words")

    monkeypatch.setattr(spans, "encode", fail)

    async def scenario(channel):
        call = channel.unary_unary("/test.Svc/Who")(b"", metadata=(*WHO, *ASK))
        assert await call == b"ok"
        assert await steps_of(call) == []
    with_test_server(scenario)
    assert "RuntimeError" in caplog.text and "private words" not in caplog.text


def test_a_document_search_names_its_steps_and_not_the_question(tmp_path, monkeypatch):
    from backend.generated import rag_pb2, rag_pb2_grpc
    from backend.llm.embeddings import embed_text
    from backend.rag import documents, files, index, server, store

    monkeypatch.setenv("DATABASE_KEY", "steps-test-key")
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "rag.db"))
    monkeypatch.setattr(files, "DB_PATH", str(tmp_path / "files.db"))
    store.init_db()
    files.init_db()
    documents.add(1, "lease.txt", b"The notice period is two months.")
    [job] = documents.next_to_embed("m", 1, "2026-01-01", 1)
    documents.save_vector(job["id"], 1, [1.0] * 768, "m", "2026-01-01")
    documents.mark_indexed([job["id"]])
    gemini = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **_: SimpleNamespace(
        embeddings=[SimpleNamespace(values=[1.0] * 768)])))

    async def scenario(channel):
        call = rag_pb2_grpc.RagServiceStub(channel).SearchDocuments(
            rag_pb2.SearchDocumentsRequest(query="notice zebra-umbrella"),
            metadata=(*internal_metadata(1), *ASK))
        assert len((await call).passages) == 1
        names = await steps_of(call)
        assert names[0] == "SearchDocuments"
        assert {"load_passages", "embed", "vector_search", "keyword_search"} <= set(names)
        assert "zebra" not in str(await call.trailing_metadata())

    serve(lambda port: server.create_server(
        port=port, index=index.StoredIndex("m"),
        embed_query=lambda text: embed_text(gemini, text, task_type="RETRIEVAL_QUERY", model="m")),
        scenario)


def test_a_bad_request_is_refused_as_before(tmp_path, monkeypatch):
    from backend.generated import rag_pb2, rag_pb2_grpc
    from backend.rag import files, server, store

    monkeypatch.setenv("DATABASE_KEY", "steps-test-key")
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "rag.db"))
    monkeypatch.setattr(files, "DB_PATH", str(tmp_path / "files.db"))
    store.init_db()

    async def scenario(channel):
        call = rag_pb2_grpc.RagServiceStub(channel).SearchDocuments(
            rag_pb2.SearchDocumentsRequest(query=" "), metadata=(*internal_metadata(1), *ASK))
        with pytest.raises(grpc.aio.AioRpcError) as refused:
            await call
        assert refused.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert refused.value.details() == "Ask a question of up to 2,000 characters."

    serve(lambda port: server.create_server(port=port), scenario)


def test_a_search_of_notes_names_its_steps(tmp_path, monkeypatch):
    from backend.generated import records_pb2, records_pb2_grpc
    from backend.records import server, store

    monkeypatch.setenv("DATABASE_KEY", "steps-test-key")
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "records.db"))
    store.init_db()

    async def scenario(channel):
        call = records_pb2_grpc.RecordsServiceStub(channel).SearchItems(
            records_pb2.SearchItemsRequest(kind="note", keyword="boiler",
                                           query_vector=[1.0, 0.0], model="m"),
            metadata=(*internal_metadata(1), *ASK))
        await call
        assert {"SearchItems", "open_db", "compare_vectors", "rank_keywords"} \
            <= set(await steps_of(call))

    serve(lambda port: server.create_server(port=port, host="127.0.0.1"), scenario)


def test_loading_and_saving_a_turn_name_their_steps(tmp_path, monkeypatch):
    from backend.chat import chat_service, db
    from backend.chat.grpc_test_support import make_user
    from backend.generated import chat_pb2, chat_pb2_grpc

    monkeypatch.setenv("DATABASE_KEY", "steps-test-key")
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    db.init_db()
    user = make_user("steps_user", "x")
    chat = db.create_conversation(user, "Chat")["id"]

    async def scenario(channel):
        stub = chat_pb2_grpc.ChatServiceStub(channel)
        call = stub.GetTurnContext(chat_pb2.ChatTurnRequest(
            conversation_id=chat, message="Hello", request_id="r1"),
            metadata=(*internal_metadata(user), *ASK))
        await call
        assert {"prepare_turn", "begin_turn"} <= set(await steps_of(call))
        call = stub.SaveTurn(chat_pb2.SaveTurnRequest(
            conversation_id=chat, message="Hello", reply="Hi", request_id="r1", mode="message"),
            metadata=(*internal_metadata(user), *ASK))
        assert (await call).outcome == "saved"
        assert "save_turn" in await steps_of(call)

    serve(lambda port: chat_service.create_server(port=port, host="127.0.0.1"), scenario)


def test_the_session_check_names_its_steps(tmp_path, monkeypatch):
    from backend.auth import server, store
    from backend.generated import auth_pb2, auth_pb2_grpc

    monkeypatch.setenv("DATABASE_KEY", "steps-test-key")
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "auth.db"))
    store.init_db()

    async def scenario(channel):
        stub = auth_pb2_grpc.AuthServiceStub(channel)
        session = (await stub.Register(auth_pb2.RegisterRequest(
            username="steps_user", password="long-enough-1")))
        login = await stub.Login(auth_pb2.LoginRequest(
            username="steps_user", password="long-enough-1"))
        assert session.user_id == login.user_id
        call = stub.AuthenticateSession(auth_pb2.AuthenticateSessionRequest(
            session_token=login.session_token), metadata=(*internal_metadata(1)[:1], *ASK))
        await call
        assert (await steps_of(call))[:2] == ["AuthenticateSession", "open_db"]

    serve(lambda port: server.create_server(port=port, host="127.0.0.1"), scenario)
