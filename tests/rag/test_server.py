"""The RAG service: its own contract, its own database, default deny."""

import asyncio
import os
import signal
import socket

import grpc
import pytest

from backend import db_backup
from backend.generated import rag_pb2
from backend.rag import main as rag_main
from tests.rag.conftest import code_of


def test_call_without_internal_token_is_unauthenticated(run_rag):
    async def scenario(stub, meta):
        assert await code_of(stub.DocumentUsage(rag_pb2.DocumentUsageRequest())) \
            == grpc.StatusCode.UNAUTHENTICATED
    run_rag(scenario)


def test_usage_needs_only_the_token(run_rag):
    async def scenario(stub, meta):
        answer = await stub.DocumentUsage(rag_pb2.DocumentUsageRequest(), metadata=meta(1)[:1])
        assert list(answer.users) == []
    run_rag(scenario)


def test_refuses_to_start_without_the_token(rag_db, monkeypatch):
    monkeypatch.setattr(rag_main, "load_dotenv", lambda *args: None)
    monkeypatch.setenv("RAG_DB_PATH", str(rag_db))
    monkeypatch.delenv("INTERNAL_SERVICE_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="INTERNAL_SERVICE_TOKEN"):
        asyncio.run(rag_main.main())


def test_sigterm_takes_a_final_backup_after_the_server_stopped(rag_db, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("RAG_DB_PATH", str(rag_db))
    monkeypatch.setenv("RAG_BIND", f"127.0.0.1:{port}")
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-token")
    monkeypatch.setattr(rag_main, "load_dotenv", lambda *args: None)
    events = []

    def port_is_closed() -> bool:
        with socket.socket() as probe:
            return probe.connect_ex(("127.0.0.1", port)) != 0

    class FakeBackup:
        def restore_and_claim(self):
            events.append("restore")

        def start(self):
            events.append("start")

        def stop(self):
            events.append(("stop", port_is_closed()))

    monkeypatch.setattr(db_backup, "from_env", lambda make: FakeBackup())

    async def scenario():
        running = asyncio.create_task(rag_main.main())
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            await asyncio.wait_for(channel.channel_ready(), 10)
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.wait_for(running, 15)

    try:
        asyncio.run(scenario())
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    assert events == ["restore", "start", ("stop", True)]
