"""A RAG server on a random port, with its own temporary database."""

import asyncio
import socket

import grpc
import pytest

from backend.chat.grpc_test_support import internal_metadata
from backend.rag import server as rag_server
from backend.rag import files, store


@pytest.fixture
def rag_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "rag-test-key")
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "rag.db"))
    monkeypatch.setattr(files, "DB_PATH", str(tmp_path / "rag-files.db"))
    store.init_db()
    files.init_db()
    return tmp_path / "rag.db"


@pytest.fixture
def run_rag(rag_db):
    """run_rag(async fn(stub, meta)) with a live server; meta(user) is the identity."""
    from backend.generated import rag_pb2_grpc

    def run(scenario):
        async def wrapped():
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            server = rag_server.create_server(port=port, host="127.0.0.1")
            await server.start()
            channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
            try:
                await scenario(rag_pb2_grpc.RagServiceStub(channel), internal_metadata)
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
