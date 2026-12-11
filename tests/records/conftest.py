"""A records server on a random port, with its own temporary database."""

import asyncio
import socket

import grpc
import pytest

from backend.chat.grpc_test_support import internal_metadata
from backend.records import server as records_server
from backend.records import store


@pytest.fixture
def records_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "records-test-key")
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "records.db"))
    store.init_db()
    return tmp_path / "records.db"


@pytest.fixture
def run_records(records_db):
    """run_records(async fn(stub, meta)) with a live server; meta(user) is the identity."""
    from backend.generated import records_pb2_grpc

    def run(scenario):
        async def wrapped():
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            server = records_server.create_server(port=port, host="127.0.0.1")
            await server.start()
            channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
            try:
                await scenario(records_pb2_grpc.RecordsServiceStub(channel), internal_metadata)
            finally:
                await channel.close()
                await server.stop(None)
        asyncio.run(wrapped())

    return run


async def code_of(call):
    try:
        await call
    except grpc.aio.AioRpcError as exc:
        return exc.code()
    return grpc.StatusCode.OK
