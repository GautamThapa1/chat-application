"""The Documents screen's routes, against a live RAG service."""

import logging
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from backend.chat.grpc_test_support import ThreadedServer
from backend.generated import rag_pb2_grpc
from backend.orchestrator import documents, notes
from backend.orchestrator.rate_limit import limiter
from backend.rag import server as rag_server
from backend.rag import files, store
from tests.orchestrator.fake_auth import FakeAuth


class LiveStub:
    """The async calls the routes make, each on a channel of its own loop."""

    def __init__(self, port: int):
        self._port = port

    def __getattr__(self, method):
        async def call(message, metadata=None, timeout=None):
            async with grpc.aio.insecure_channel(f"127.0.0.1:{self._port}") as channel:
                return await getattr(rag_pb2_grpc.RagServiceStub(channel), method)(
                    message, metadata=metadata, timeout=timeout)
        return call


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def rag_port(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "rag.db"))
    monkeypatch.setattr(files, "DB_PATH", str(tmp_path / "rag-files.db"))
    store.init_db()
    files.init_db()
    port = _free_port()
    server = ThreadedServer(lambda: rag_server.create_server(port=port, host="127.0.0.1"))
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    grpc.channel_ready_future(channel).result(timeout=5)
    yield port
    channel.close()
    server.stop()


def client(port: int, user_id: int = 7) -> tuple[TestClient, SimpleNamespace]:
    app = FastAPI()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    chat = SimpleNamespace(ForgetUnparked=AsyncMock())
    app.state.grpc_stub, app.state.rag_stub = chat, LiveStub(port)
    app.state.auth_stub = FakeAuth(user_id=user_id)
    app.include_router(documents.router)
    api = TestClient(app)
    api.cookies.set("session", "token")
    return api, chat


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("DOCUMENTS_ENABLED", "1")
    monkeypatch.delenv("QDRANT_URL", raising=False)


def upload(api, data=b"hello words", name="a.txt"):
    return api.post("/api/documents", files={"file": (name, data, "text/plain")})


def test_switched_off_says_so_and_the_rest_is_missing(monkeypatch):
    monkeypatch.setenv("DOCUMENTS_ENABLED", "0")
    api, _ = client(1)  # nothing listens there: the service is not called
    assert api.get("/api/documents").json() == {"enabled": False, "documents": [], "total": 0}
    answers = [upload(api), api.patch("/api/documents/1", json={"title": "x"}),
               api.delete("/api/documents/1"), api.post("/api/documents/1/retry"),
               api.get("/api/documents/1/passages/0")]
    assert [a.status_code for a in answers] == [404] * 5


def test_everything_needs_a_session(on):
    api, _ = client(1)
    api.cookies.clear()
    answers = [api.get("/api/documents"), upload(api),
               api.patch("/api/documents/1", json={"title": "x"}), api.delete("/api/documents/1"),
               api.post("/api/documents/1/retry"), api.get("/api/documents/1/passages/0")]
    assert [a.status_code for a in answers] == [401] * 6


def test_upload_list_rename_read_and_delete(on, rag_port):
    api, chat = client(rag_port)
    added = upload(api)
    assert added.status_code == 201
    doc = added.json()
    assert doc["embed_calls"] == 0
    assert (doc["title"], doc["status"], doc["chunks"], doc["chunks_done"]) \
        == ("a.txt", "uploaded", 1, 0)
    assert api.get("/api/documents").json() == {"enabled": True, "documents": [doc], "total": 1}
    assert api.get("/api/documents?query=zzz").json()["total"] == 0
    assert api.patch(f"/api/documents/{doc['id']}", json={"title": "Lease"}).json()["title"] \
        == "Lease"
    assert api.get(f"/api/documents/{doc['id']}/passages/0").json() \
        == {"title": "Lease", "page": 0, "text": "hello words", "has_file": False}
    assert api.post(f"/api/documents/{doc['id']}/retry").status_code == 200
    chat.ForgetUnparked.assert_not_awaited()
    assert api.delete(f"/api/documents/{doc['id']}").json() == {"deleted": doc["id"]}
    chat.ForgetUnparked.assert_awaited_once()  # graph states may quote it
    assert api.get("/api/documents").json()["total"] == 0


def test_another_users_document_is_missing(on, rag_port):
    mine, _ = client(rag_port)
    theirs, chat = client(rag_port, user_id=8)
    doc = upload(mine).json()["id"]
    answers = [theirs.patch(f"/api/documents/{doc}", json={"title": "x"}),
               theirs.delete(f"/api/documents/{doc}"), theirs.post(f"/api/documents/{doc}/retry"),
               theirs.get(f"/api/documents/{doc}/passages/0")]
    assert [a.status_code for a in answers] == [404] * 4
    chat.ForgetUnparked.assert_not_awaited()
    assert mine.get("/api/documents").json()["total"] == 1


def test_bad_uploads(on, rag_port, monkeypatch):
    api, _ = client(rag_port)
    assert upload(api, b"").status_code == 400
    assert api.post("/api/documents", data={"other": "x"}).status_code == 400
    refused = upload(api, b"\x89PNG", "a.png")
    assert (refused.status_code, refused.json()["detail"]) \
        == (400, "Only PDF, text and Markdown files are allowed.")
    monkeypatch.setenv("DOCUMENT_MAX_BYTES", "100")
    assert upload(api, b"y" * 200).status_code == 413
    assert upload(api, b"y" * 200_000).status_code == 413


def test_a_strange_file_name_is_safe(on, rag_port):
    api, _ = client(rag_port)
    assert upload(api, b"words", "../../" + "n" * 900 + ".txt").json()["title"] == "n" * 120


def test_uploads_are_rate_limited(on, rag_port):
    api, _ = client(rag_port)
    codes = [upload(api).status_code for _ in range(21)]
    assert codes == [201] * 20 + [429]


def test_a_stopped_rag_service_breaks_only_documents(on, monkeypatch):
    api, _ = client(_free_port())
    api.app.state.records_stub = SimpleNamespace(
        ListItems=AsyncMock(return_value=SimpleNamespace(items_json="[]", total_count=0)))
    api.app.include_router(notes.router)
    answer = api.get("/api/documents")
    assert (answer.status_code, answer.json()["detail"]) \
        == (503, "Service temporarily unavailable.")
    assert upload(api).status_code == 503
    assert api.get("/api/notes").status_code == 200


def test_titles_and_text_are_never_logged(on, rag_port, caplog):
    caplog.set_level(logging.DEBUG, logger="backend")
    api, _ = client(rag_port)
    doc = upload(api, b"MARKERTEXT", "MARKERNAME.txt").json()["id"]
    api.patch(f"/api/documents/{doc}", json={"title": "MARKERTITLE"})
    upload(api, b"\x89PNG", "MARKERBAD.png")
    api.get(f"/api/documents/{doc}/passages/9")
    assert "MARKER" not in caplog.text


def test_the_app_serves_the_routes():
    from backend.orchestrator import main

    assert "/api/documents" in main.app.openapi()["paths"]


def test_a_pdf_is_only_ever_downloaded_never_shown_inline(on, rag_port):
    from tests.rag.pdfs import make_pdf

    api, _ = client(rag_port)
    data = make_pdf("Rent is due.")
    doc = upload(api, data, 'evil".pdf').json()
    assert doc["has_file"] is True
    assert api.get(f"/api/documents/{doc['id']}/passages/0").json()["has_file"] is True
    answer = api.get(f"/api/documents/{doc['id']}/file")
    assert (answer.status_code, answer.content) == (200, data)
    assert {name: answer.headers[name] for name in (
        "content-type", "content-disposition", "content-security-policy",
        "x-content-type-options", "cache-control")} == {
        "content-type": "application/pdf",
        "content-disposition": f'attachment; filename="document-{doc["id"]}.pdf"',
        "content-security-policy": "sandbox", "x-content-type-options": "nosniff",
        "cache-control": "private, no-store"}
    text = upload(api).json()
    missing = api.get(f"/api/documents/{text['id']}/file")
    assert (missing.status_code, missing.json()["detail"]) \
        == (404, "This document's file was not kept.")
    other, _ = client(rag_port, user_id=8)
    assert other.get(f"/api/documents/{doc['id']}/file").status_code == 404
    api.cookies.clear()
    assert api.get(f"/api/documents/{doc['id']}/file").status_code == 401


def test_replace_answers_the_document_with_its_new_version(on, rag_port):
    api, chat = client(rag_port)
    doc = upload(api).json()
    assert doc["replacement"] is None
    put = lambda data, i=doc["id"]: api.put(  # noqa: E731
        f"/api/documents/{i}/file", files={"file": ("b.txt", data, "text/plain")})
    # Not indexed yet, so it answers nothing: replaced at once.
    new = put(b"newer words").json()
    assert (new["title"], new["replacement"], new["id"] != doc["id"]) == ("b.txt", None, True)
    chat.ForgetUnparked.assert_awaited_once()
    store.write(lambda conn: conn.execute("UPDATE documents SET status = 'ready'"))
    waiting = put(b"newest words", new["id"]).json()
    assert waiting["id"] == new["id"]
    assert {k: v for k, v in waiting["replacement"].items() if k != "id"} \
        == {"status": "uploaded", "chunks": 1, "chunks_done": 0}
    same = put(b"newer words", new["id"])
    assert (same.status_code, same.json()["detail"]) == (400, "This is the same file.")
    gone = api.get(f"/api/documents/{doc['id']}/passages/0")
    assert (gone.status_code, gone.json()["detail"]) \
        == (404, "This document was replaced by a newer version.")
    assert put(b"", new["id"]).status_code == 400
    assert put(b"x" * 4_200_000, new["id"]).status_code == 413
    other, _ = client(rag_port, user_id=8)
    assert other.put(f"/api/documents/{new['id']}/file",
                     files={"file": ("b.txt", b"z", "text/plain")}).status_code == 404
