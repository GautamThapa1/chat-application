"""Uploads on a small host: three 4 MB files at once ran the app out of memory,
because each was held several times over, all at the same time."""

import asyncio
import tracemalloc
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from backend.orchestrator import attachments, documents
from backend.orchestrator.rate_limit import limiter, reset_limits
from starlette.requests import Request
from tests.orchestrator.fake_auth import FakeAuth

pytestmark = pytest.mark.asyncio

PDF = b"%PDF-1.4\n" + b"x" * 3_900_000


class Slow:
    """The services: how many files each moment, and in all."""

    def __init__(self, fail_first=False):
        self.now = self.most = self.calls = 0
        self.fail_first = fail_first

    async def _take(self):
        self.now += 1
        self.calls += 1
        self.most = max(self.most, self.now)
        await asyncio.sleep(0.05)
        self.now -= 1
        if self.fail_first and self.calls == 1:
            raise RuntimeError("the service failed")

    async def AddDocument(self, request, **_):
        await self._take()
        return documents.rag_pb2.Document(id=1, title="a", status="uploaded")

    ReplaceDocument = AddDocument

    async def SaveAttachment(self, request, **_):
        await self._take()
        return SimpleNamespace(id=7, mime="application/pdf", filename="a", size_bytes=9, pages=1)


@pytest.fixture
def app(monkeypatch):
    reset_limits()
    monkeypatch.setenv("DOCUMENTS_ENABLED", "1")
    found = FastAPI()
    found.state.limiter = limiter
    found.state.auth_stub = FakeAuth()
    found.state.grpc_stub = found.state.rag_stub = Slow()
    found.include_router(documents.router)
    found.include_router(attachments.router)
    return found


def client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test", cookies={"session": "user-session"})


def document(http):
    return http.post("/api/documents", files={"file": ("a.pdf", PDF)})


def attachment(http):
    return http.post("/api/conversations/3/attachments", data={"upload_id": "u"},
                     files={"file": ("a.pdf", PDF)})


async def test_files_are_handled_one_at_a_time(app):
    async with client(app) as http:
        done = await asyncio.gather(document(http), attachment(http), document(http))
    assert [r.status_code for r in done] == [201, 201, 201]
    assert (app.state.rag_stub.calls, app.state.rag_stub.most) == (3, 1)


async def test_a_failed_upload_gives_up_its_turn(app):
    app.state.grpc_stub = app.state.rag_stub = Slow(fail_first=True)
    async with client(app) as http:
        done = await asyncio.gather(*(document(http) for _ in range(3)))
    assert sorted(r.status_code for r in done) == [201, 201, 500]


async def test_an_upload_that_waits_too_long_is_told_to_try_again(app, monkeypatch):
    monkeypatch.setattr(attachments, "TURN_WAIT_SECONDS", 0.01)
    async with client(app) as http:
        done = await asyncio.gather(document(http), document(http))
    assert sorted(r.status_code for r in done) == [201, 503]
    [busy] = [r for r in done if r.status_code == 503]
    assert busy.json()["detail"] == "Other files are being uploaded. Try again in a moment."


async def test_a_slow_sender_does_not_hold_the_turn(app):
    arrived = asyncio.Event()

    async def slowly():
        yield (b'--B\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n\r\n'
               b"%PDF-")
        await arrived.wait()
        yield b"\r\n--B--\r\n"

    async with client(app) as http:
        slow = asyncio.create_task(http.post(
            "/api/documents", content=slowly(),
            headers={"Content-Type": "multipart/form-data; boundary=B"}))
        await asyncio.sleep(0.05)
        assert (await asyncio.wait_for(document(http), 5)).status_code == 201
        arrived.set()
        assert (await slow).status_code == 201


async def test_a_body_is_received_to_disk_not_memory():
    head = b'--B\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n\r\n'
    left = [head, *[b"x" * 65_536] * 60, b"\r\n--B--\r\n"]

    async def receive():
        body = left.pop(0)
        return {"type": "http.request", "body": body, "more_body": bool(left)}

    scope = {"type": "http", "method": "POST", "query_string": b"",
             "headers": [(b"content-type", b"multipart/form-data; boundary=B")]}
    tracemalloc.start()
    try:
        form = await attachments._bounded_form(Request(scope, receive), 5_000_000)
        assert tracemalloc.get_traced_memory()[1] < 2_000_000
        assert form["file"].size == 60 * 65_536
    finally:
        tracemalloc.stop()
    await form.close()
