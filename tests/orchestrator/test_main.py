
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI

from backend.orchestrator import main


@pytest.mark.asyncio
async def test_lifespan_initializes_and_cleans_up(monkeypatch):
    monkeypatch.setenv("GRPC_TARGET", "service:50051")

    fake_channel = SimpleNamespace(close=AsyncMock())
    fake_stub = object()

    fake_channel_factory = Mock(return_value=fake_channel)
    fake_stub_factory = Mock(return_value=fake_stub)

    monkeypatch.setattr(
        main.grpc.aio,
        "insecure_channel",
        fake_channel_factory,
    )
    monkeypatch.setattr(
        main.chat_pb2_grpc,
        "ChatServiceStub",
        fake_stub_factory,
    )
    fake_auth_stub = object()
    monkeypatch.setattr(main.auth_pb2_grpc, "AuthServiceStub", Mock(return_value=fake_auth_stub))
    monkeypatch.setenv("AUTH_TARGET", "auth:50053")
    fake_records_stub = object()
    monkeypatch.setattr(main.records_pb2_grpc, "RecordsServiceStub",
                        Mock(return_value=fake_records_stub))
    monkeypatch.setenv("RECORDS_TARGET", "records:50052")
    fake_rag_stub = object()
    monkeypatch.setattr(main.rag_pb2_grpc, "RagServiceStub", Mock(return_value=fake_rag_stub))
    monkeypatch.setenv("RAG_TARGET", "rag:50054")
    setup_logging = Mock()
    monkeypatch.setattr(main, "setup_logging", setup_logging)
    # Turns run in the web app (plan 3): a Gemini client and a sync chat channel.
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_gemini = SimpleNamespace(aio=object(), close=Mock())
    monkeypatch.setattr(main.gemini_keys, "client", Mock(return_value=fake_gemini))
    fake_sync_channel = SimpleNamespace(close=Mock())
    monkeypatch.setattr(main.grpc, "insecure_channel", Mock(return_value=fake_sync_channel))
    monkeypatch.setattr(main.ports, "set_default_records", Mock())
    worker = Mock()
    monkeypatch.setattr(main.EmbeddingWorker, "from_gemini", Mock(return_value=worker))
    reminders = Mock()
    monkeypatch.setattr(main.ReminderWorker, "from_env", Mock(return_value=reminders))
    news = Mock()
    monkeypatch.setattr(main.NewsWorker, "from_env", Mock(return_value=news))

    app = FastAPI()

    async with main.lifespan(app):
        setup_logging.assert_called_once_with("orchestrator")
        assert app.state.grpc_stub is fake_stub

        assert app.state.auth_stub is fake_auth_stub
        assert app.state.records_stub is fake_records_stub
        assert app.state.rag_stub is fake_rag_stub
        assert [c.args for c in fake_channel_factory.call_args_list] == [
            ("service:50051",), ("auth:50053",), ("records:50052",), ("rag:50054",)]
        assert fake_channel_factory.call_args_list[0].kwargs == {
            "options": main.GRPC_MESSAGE_OPTIONS}
        assert [c.args for c in fake_stub_factory.call_args_list] == [
            (fake_channel,), (fake_sync_channel,)]
        assert app.state.turn_runner.gemini_client is fake_gemini
        worker.start.assert_called_once()
        reminders.start.assert_called_once()
        news.start.assert_called_once()

        assert fake_channel.close.await_count == 0

    assert fake_channel.close.await_count == 4  # the chat, auth, records and RAG channels
    assert fake_sync_channel.close.call_count == 3  # chat's, records' and RAG's sync channels
    worker.stop.assert_called_once()
    reminders.stop.assert_called_once()
    news.stop.assert_called_once()
    fake_gemini.close.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_requires_gemini_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    monkeypatch.setattr(
        main.grpc.aio,
        "insecure_channel",
        Mock(return_value=SimpleNamespace(close=AsyncMock())),
    )
    monkeypatch.setattr(
        main.chat_pb2_grpc,
        "ChatServiceStub",
        Mock(return_value=object()),
    )
    monkeypatch.setattr(main.auth_pb2_grpc, "AuthServiceStub", Mock(return_value=object()))
    monkeypatch.setattr(main.records_pb2_grpc, "RecordsServiceStub", Mock(return_value=object()))
    monkeypatch.setattr(main.rag_pb2_grpc, "RagServiceStub", Mock(return_value=object()))

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        async with main.lifespan(FastAPI()):
            pass


@pytest.mark.asyncio
async def test_lifespan_refuses_to_start_without_the_internal_token(monkeypatch):
    monkeypatch.delenv("INTERNAL_SERVICE_TOKEN", raising=False)
    monkeypatch.setattr(main, "setup_logging", Mock())

    with pytest.raises(RuntimeError, match="INTERNAL_SERVICE_TOKEN"):
        async with main.lifespan(FastAPI()):
            pass


@pytest.mark.asyncio
async def test_websocket_route_passes_dependencies(monkeypatch):
    fake_stub = object()

    fake_websocket = SimpleNamespace(
        cookies={"session": "tok-123"},
        app=SimpleNamespace(
            state=SimpleNamespace(
                grpc_stub=fake_stub,
                auth_stub=object(),
            )
        )
    )

    endpoint = AsyncMock()

    monkeypatch.setattr(
        main,
        "websocket_endpoint",
        endpoint,
    )

    monkeypatch.setattr(
        main.auth,
        "authenticate_websocket",
        AsyncMock(return_value=1),  # pretend the handshake is authenticated
    )

    await main.ws_chat(fake_websocket)
    assert endpoint.await_args.kwargs["user_id"] == 1

    endpoint.assert_awaited_once()
    ws_arg, stub_arg = endpoint.await_args.args
    assert ws_arg is fake_websocket
    assert isinstance(stub_arg, main.SessionStub)
    assert stub_arg.stub is fake_stub

@pytest.mark.asyncio
async def test_websocket_route_rejects_unauthenticated(monkeypatch):
    fake_websocket = SimpleNamespace(close=AsyncMock())
    endpoint = AsyncMock()

    monkeypatch.setattr(main, "websocket_endpoint", endpoint)
    monkeypatch.setattr(
        main.auth, "authenticate_websocket", AsyncMock(return_value=None)
    )

    await main.ws_chat(fake_websocket)

    fake_websocket.close.assert_awaited_once_with(code=1008)
    endpoint.assert_not_awaited()


def test_websocket_route_is_registered():
    assert any(
        route.path == "/ws"
        for route in main.app.routes
    )


# ---- tracing -----------------------------------------------------------------
@pytest.fixture
def wiring(monkeypatch):
    """The lifespan with every channel, client and worker replaced; `.aio` and
    `.sync` hold the channels' calls, `.wrapped` the intercepted sync channels."""
    found = SimpleNamespace(aio=Mock(return_value=SimpleNamespace(close=AsyncMock())),
                            sync=Mock(return_value=SimpleNamespace(close=Mock())), wrapped=[])
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(main.grpc.aio, "insecure_channel", found.aio)
    monkeypatch.setattr(main.grpc, "insecure_channel", found.sync)
    monkeypatch.setattr(main.grpc, "intercept_channel", lambda channel, *interceptors: (
        found.wrapped.append(interceptors), channel)[1])
    for module, stub in ((main.chat_pb2_grpc, "ChatServiceStub"),
                         (main.auth_pb2_grpc, "AuthServiceStub"),
                         (main.records_pb2_grpc, "RecordsServiceStub"),
                         (main.rag_pb2_grpc, "RagServiceStub")):
        monkeypatch.setattr(module, stub, Mock(return_value=object()))
    monkeypatch.setattr(main, "setup_logging", Mock())
    monkeypatch.setattr(main.gemini_keys, "client",
                        Mock(return_value=SimpleNamespace(aio=object(), close=Mock())))
    monkeypatch.setattr(main.ports, "set_default_records", Mock())
    monkeypatch.setattr(main.EmbeddingWorker, "from_gemini", Mock(return_value=Mock()))
    monkeypatch.setattr(main.ReminderWorker, "from_env", Mock(return_value=None))
    monkeypatch.setattr(main.NewsWorker, "from_env", Mock(return_value=None))
    return found


@pytest.mark.asyncio
async def test_with_tracing_off_the_channels_are_as_before(monkeypatch, wiring):
    monkeypatch.setenv("TRACING_ENABLED", "0")
    async with main.lifespan(app := FastAPI()):
        assert app.state.turn_runner.tracer is None
        assert not any("interceptors" in c.kwargs for c in wiring.aio.call_args_list)
        assert wiring.wrapped == []


@pytest.mark.asyncio
async def test_with_tracing_on_every_channel_is_timed(monkeypatch, wiring):
    from backend.orchestrator.rpc_spans import AsyncSpans, SyncSpans

    tracer = Mock()
    monkeypatch.setattr(main.tracing, "from_env", Mock(return_value=tracer))
    async with main.lifespan(app := FastAPI()):
        assert app.state.turn_runner.tracer is tracer
        tracer.start.assert_called_once_with()
        tracer.stop.assert_not_called()
        assert len(wiring.aio.call_args_list) == 4
        assert all([type(i) for i in c.kwargs["interceptors"]] == [AsyncSpans]
                   for c in wiring.aio.call_args_list)
        assert [[type(i) for i in each] for each in wiring.wrapped] == [[SyncSpans]] * 3
    tracer.stop.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds, runs", [("0", 0), ("60", 1)])
async def test_the_health_line_runs_only_when_asked_and_ends(monkeypatch, wiring, seconds, runs):
    import asyncio

    monkeypatch.setenv("TRACING_ENABLED", "0")
    monkeypatch.setenv("HEALTH_LOG_SECONDS", seconds)
    started, ended = [], []

    async def run(state, every):
        started.append(every)
        try:
            await asyncio.Event().wait()
        finally:
            ended.append(every)

    monkeypatch.setattr(main.health_line, "run", run)
    async with main.lifespan(FastAPI()):
        await asyncio.sleep(0)
        assert started == [60] * runs and ended == []
    assert ended == [60] * runs
