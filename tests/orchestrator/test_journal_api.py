from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.generated import chat_pb2
from backend.orchestrator.journal import router

DRAFT = chat_pb2.JournalDraft(
    draft_id=7, action="edit", entry_id=3,
    fields=chat_pb2.JournalFields(
        title="T", content="C", event_date="2026-12-04", category="work", tags=["a"]),
    before=chat_pb2.JournalFields(title="Old"))


class Failure(grpc.aio.AioRpcError):
    def __init__(self, code, details):
        self._c, self._d = code, details

    def code(self):
        return self._c

    def details(self):
        return self._d


def client(**overrides):
    stub = SimpleNamespace(
        ListJournalDrafts=AsyncMock(
            return_value=chat_pb2.ListJournalDraftsResponse(drafts=[DRAFT])),
        ConfirmJournalDraft=AsyncMock(
            return_value=chat_pb2.ConfirmJournalDraftResponse(
                action="create", entry_id=3, title="T", event_date="2026-12-04")),
        DismissJournalDraft=AsyncMock(
            return_value=chat_pb2.DismissJournalDraftResponse(success=True)),
    )
    for name, value in overrides.items():
        setattr(stub, name, value)
    app = FastAPI()
    app.state.grpc_stub = stub
    app.include_router(router)
    return TestClient(app), stub


def test_requires_a_session():
    api, stub = client()
    assert api.post("/api/journal-drafts/7/confirm", json={}).status_code == 401
    stub.ConfirmJournalDraft.assert_not_awaited()


def test_list_confirm_and_dismiss():
    api, stub = client()
    api.cookies.set("session", "s")
    listed = api.get("/api/conversations/2/journal-drafts").json()["drafts"][0]
    assert listed["draft_id"] == 7 and listed["tags"] == ["a"]
    assert listed["before"]["title"] == "Old"
    assert api.post("/api/journal-drafts/7/confirm", json={}).json()["entry_id"] == 3
    assert not stub.ConfirmJournalDraft.await_args.args[0].HasField("edits")
    edits = {"title": "N", "content": "C", "event_date": "2026-12-01",
             "category": "work", "tags": []}
    api.post("/api/journal-drafts/7/confirm", json={"edits": edits})
    assert stub.ConfirmJournalDraft.await_args.args[0].edits.title == "N"
    assert api.delete("/api/journal-drafts/7").status_code == 200


def test_errors_are_mapped():
    for code, status in ((grpc.StatusCode.INVALID_ARGUMENT, 400),
                         (grpc.StatusCode.NOT_FOUND, 404)):
        api, _ = client(ConfirmJournalDraft=AsyncMock(side_effect=Failure(code, "why")))
        api.cookies.set("session", "s")
        response = api.post("/api/journal-drafts/7/confirm", json={})
        assert (response.status_code, response.json()["detail"]) == (status, "why")
