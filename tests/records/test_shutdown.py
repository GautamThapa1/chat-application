"""Stopping records takes a final backup: Render wipes the disk on a restart."""

import asyncio
import os
import signal
import socket

import grpc

from backend import db_backup
from backend.records import main as records_main


def test_sigterm_takes_a_final_backup_after_the_server_stopped(records_db, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("RECORDS_DB_PATH", str(records_db))
    monkeypatch.setenv("RECORDS_BIND", f"127.0.0.1:{port}")
    monkeypatch.setenv("RECORDS_IMPORT_FROM", "")
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-token")
    monkeypatch.setattr(records_main, "load_dotenv", lambda *args: None)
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
        running = asyncio.create_task(records_main.main())
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            await asyncio.wait_for(channel.channel_ready(), 10)
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.wait_for(running, 15)

    try:
        asyncio.run(scenario())
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    assert events == ["restore", "start", ("stop", True)]
