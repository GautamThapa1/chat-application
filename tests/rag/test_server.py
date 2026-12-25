"""The RAG service: its own contract, its own database, default deny."""

import asyncio
import os
import signal
import socket
import time
from datetime import date, timedelta

import grpc
import pytest

from backend import db_backup
from backend.generated import rag_pb2
from backend.rag import documents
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


def test_usage_counts_per_user_without_titles(run_rag):
    async def scenario(stub, meta):
        for user_id, name in ((1, "a.txt"), (1, "b.txt"), (2, "secret-title.txt")):
            await stub.AddDocument(rag_pb2.AddDocumentRequest(
                filename=name, data=f"Text of {name}.".encode()), metadata=meta(user_id))
        answer = await stub.DocumentUsage(rag_pb2.DocumentUsageRequest(), metadata=meta(1)[:1])
        assert [(u.user_id, u.documents, u.chunks) for u in answer.users] == [(1, 2, 2), (2, 1, 1)]
        assert answer.users[0].bytes == 2 * len("Text of a.txt.")
        assert (answer.embeds_today, answer.embeds_limit, answer.last_success) == (0, 700, 0)
        assert "secret-title" not in str(answer)
    run_rag(scenario)


def test_usage_and_documents_carry_the_embedding_counts(run_rag):
    async def scenario(stub, meta):
        added = await stub.AddDocument(rag_pb2.AddDocumentRequest(
            filename="a.txt", data=b"Some text."), metadata=meta(1))
        assert added.embed_calls == 0
        today = documents.quota_day(time.time())
        earlier = (date.fromisoformat(today) - timedelta(days=3)).isoformat()
        for day in (today, earlier):
            documents.count_question(1, day)
        [job] = documents.next_to_embed("m", 1, today, int(time.time()) + 1)
        documents.save_vector(job["id"], 1, [1.0] * 768, "m", today)
        listed = await stub.ListDocuments(rag_pb2.ListDocumentsRequest(), metadata=meta(1))
        assert listed.documents[0].embed_calls == 1
        for days, questions in ((0, 1), (1, 1), (7, 2)):
            answer = await stub.DocumentUsage(rag_pb2.DocumentUsageRequest(days=days),
                                              metadata=meta(1)[:1])
            assert (answer.users[0].index_embeds, answer.users[0].question_embeds) == (1, questions)
            assert (answer.embeds_today, answer.questions_today) == (1, 1)
    run_rag(scenario)


def test_refuses_to_start_without_the_token(rag_db, monkeypatch):
    monkeypatch.setattr(rag_main, "load_dotenv", lambda *args: None)
    monkeypatch.setenv("RAG_DB_PATH", str(rag_db))
    monkeypatch.setenv("RAG_FILES_DB_PATH", str(rag_db.parent / "rag-files.db"))
    monkeypatch.delenv("INTERNAL_SERVICE_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="INTERNAL_SERVICE_TOKEN"):
        asyncio.run(rag_main.main())


def test_sigterm_takes_a_final_backup_after_the_server_stopped(rag_db, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("RAG_DB_PATH", str(rag_db))
    monkeypatch.setenv("RAG_FILES_DB_PATH", str(rag_db.parent / "rag-files.db"))
    monkeypatch.setenv("RAG_BIND", f"127.0.0.1:{port}")
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-token")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")  # nothing there: it must still start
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
    # rag.db and rag-files.db each have one
    assert events == ["restore"] * 2 + ["start"] * 2 + [("stop", True)] * 2


def test_the_two_databases_are_backed_up_under_their_own_names(rag_db):
    made = [make(None, "p/", 60) for make in (rag_main.rag_backup, rag_main.files_backup)]
    assert [(b._db_key, b._owner_key) for b in made] == [
        ("p/rag.db.enc", "p/rag-owner.json"), ("p/rag-files.db.enc", "p/rag-files-owner.json")]


def test_deleting_a_document_removes_its_points(rag_db):
    from backend.generated import rag_pb2
    from backend.rag import documents
    from backend.rag.server import RagServicer

    class Index:
        deleted, down = [], False

        def delete_document(self, key):
            if self.down:
                raise ConnectionError("no Qdrant")
            self.deleted.append(key)

    class Worker:
        asked = 0

        def request_reconcile(self):
            self.asked += 1

    async def scenario():
        from unittest.mock import patch

        index, worker = Index(), Worker()
        servicer = RagServicer(index=index, worker=worker)
        with patch("backend.rag.server.current_user_id", lambda: 1):
            for down in (False, True):
                doc = documents.add(1, "a.txt", b"some words")
                index.down = down
                await servicer.DeleteDocument(rag_pb2.DocumentRef(document_id=doc["id"]), None)
                assert documents.list_documents(1)[1] == 0
        assert (len(index.deleted), worker.asked) == (1, 1)

    import asyncio
    asyncio.run(scenario())


def test_the_service_names_a_missing_setting(monkeypatch):
    import asyncio

    import pytest

    from backend.rag import main

    monkeypatch.setattr(main, "load_dotenv", lambda *_: None)
    monkeypatch.setattr("shared_common.common.log.setup_logging", lambda *_: None)
    monkeypatch.setattr(main.store, "DB_PATH", "unused.db")
    settings = ("INTERNAL_SERVICE_TOKEN", "GEMINI_API_KEY", "QDRANT_URL")
    for name in settings:
        for other in settings:
            monkeypatch.setenv(other, "x")
        monkeypatch.delenv(name)
        with pytest.raises(RuntimeError, match=name):
            asyncio.run(main.main())


def test_usage_says_how_many_passages_wait_for_a_vector(run_rag):
    async def scenario(stub, meta):
        for name in ("a.txt", "b.txt", "c.txt"):
            await stub.AddDocument(rag_pb2.AddDocumentRequest(
                filename=name, data=f"Text of {name}.".encode()), metadata=meta(1))
        today = documents.quota_day(time.time())
        first, second, _ = documents.next_to_embed("m", 3, today, int(time.time()) + 1)
        documents.save_vector(first["id"], 1, [1.0] * 768, "m", today)
        documents.store.write(lambda conn: conn.execute(
            "UPDATE documents SET status = 'failed' WHERE id = ?", (second["document_id"],)))
        answer = await stub.DocumentUsage(rag_pb2.DocumentUsageRequest(), metadata=meta(1)[:1])
        assert answer.waiting_chunks == 1  # not the failed one's: nobody will embed it
    run_rag(scenario)
