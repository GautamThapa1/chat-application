import pytest

from backend.orchestrator.rate_limit import reset_limits
from backend.orchestrator.websocket import hub


@pytest.fixture(autouse=True)
def clean_rate_limits():
    """Every test starts with empty rate limit counters."""
    reset_limits()


@pytest.fixture(autouse=True)
def clean_generation_hub():
    """Generations are process-wide, so every test starts with an empty hub."""
    hub.reset()
    yield
    hub.reset()


@pytest.fixture
def records_runtime(tmp_path, monkeypatch):
    """A live records server with its own temporary database; yields a sync stub."""
    import socket

    import grpc

    from backend.chat.grpc_test_support import ThreadedServer
    from backend.generated import records_pb2_grpc
    from backend.records import server as records_server
    from backend.records import store

    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "records.db"))
    store.init_db()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = ThreadedServer(lambda: records_server.create_server(port=port, host="127.0.0.1"))
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    grpc.channel_ready_future(channel).result(timeout=5)
    stub = records_pb2_grpc.RecordsServiceStub(channel)
    stub.port = port
    yield stub
    channel.close()
    server.stop()
