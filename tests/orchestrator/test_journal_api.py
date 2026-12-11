from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.orchestrator.fake_auth import FakeAuth
from backend.generated import chat_pb2
from backend.orchestrator.journal import router



class Failure(grpc.aio.AioRpcError):
    def __init__(self, code, details):
        self._c, self._d = code, details

    def code(self):
        return self._c

    def details(self):
        return self._d


def client(**overrides):
    stub = SimpleNamespace()
    for name, value in overrides.items():
        setattr(stub, name, value)
    app = FastAPI()
    app.state.grpc_stub = stub
    app.state.auth_stub = FakeAuth()
    app.include_router(router)
    return TestClient(app), stub


# --------------------------------------------------------------------------- #
# The sidebar library: list, edit and delete entries
# --------------------------------------------------------------------------- #
ENTRY = chat_pb2.JournalEntry(
    id=3, version="v1", created_at="2026-12-04 10:00:00",
    fields=chat_pb2.JournalFields(
        title="Walk", content="By the river.", event_date="2026-12-04",
        category="personal", tags=["calm"]))
ENTRY_FIELDS = {"title": "Walk", "content": "Long.", "event_date": "2026-12-04",
                "category": "personal", "tags": ["calm"]}


def library_client(**overrides):
    return client(**{**dict(
        ListJournalEntries=AsyncMock(return_value=chat_pb2.ListJournalEntriesResponse(
            entries=[ENTRY], total_count=21)),
        UpdateJournalEntry=AsyncMock(return_value=ENTRY),
        DeleteJournalEntry=AsyncMock(
            return_value=chat_pb2.DeleteJournalEntryResponse(success=True))),
        **overrides})


def test_entry_routes_require_a_session():
    api, stub = library_client()
    assert api.get("/api/journal").status_code == 401
    assert api.put("/api/journal/3", json={"fields": ENTRY_FIELDS, "version": "v1"}
                   ).status_code == 401
    assert api.delete("/api/journal/3?version=v1").status_code == 401
    stub.ListJournalEntries.assert_not_awaited()
    stub.UpdateJournalEntry.assert_not_awaited()
    stub.DeleteJournalEntry.assert_not_awaited()


def test_list_entries_shape_and_paging():
    api, stub = library_client()
    api.cookies.set("session", "s")

    body = api.get("/api/journal?limit=10&offset=20").json()

    assert body["entries"] == [{
        "entry_id": 3, "title": "Walk", "content": "By the river.",
        "event_date": "2026-12-04", "category": "personal", "tags": ["calm"],
        "created_at": "2026-12-04 10:00:00", "version": "v1",
    }]
    assert body["pagination"] == {"limit": 10, "offset": 20, "total_count": 21}
    sent = stub.ListJournalEntries.await_args.args[0]
    assert (sent.limit, sent.offset) == (10, 20)
    assert api.get("/api/journal?limit=0").status_code == 422


def test_update_and_delete_entry_forward_the_version():
    api, stub = library_client()
    api.cookies.set("session", "s")

    updated = api.put("/api/journal/3", json={"fields": ENTRY_FIELDS, "version": "v1"})
    deleted = api.delete("/api/journal/3?version=v1")

    assert updated.json()["entry_id"] == 3 and updated.json()["version"] == "v1"
    sent = stub.UpdateJournalEntry.await_args.args[0]
    assert (sent.entry_id, sent.version, sent.fields.content) == (3, "v1", "Long.")
    assert list(sent.fields.tags) == ["calm"]
    assert deleted.json() == {"ok": True}
    sent = stub.DeleteJournalEntry.await_args.args[0]
    assert (sent.entry_id, sent.version) == (3, "v1")


def test_entry_errors_reach_the_browser():
    api, _ = library_client(UpdateJournalEntry=AsyncMock(side_effect=Failure(
        grpc.StatusCode.INVALID_ARGUMENT, "This entry changed since you opened it.")))
    api.cookies.set("session", "s")
    response = api.put("/api/journal/3", json={"fields": ENTRY_FIELDS, "version": "old"})
    assert response.status_code == 400
    assert response.json()["detail"] == "This entry changed since you opened it."

    api, _ = library_client(DeleteJournalEntry=AsyncMock(side_effect=Failure(
        grpc.StatusCode.NOT_FOUND, "Journal entry not found.")))
    api.cookies.set("session", "s")
    assert api.delete("/api/journal/3?version=v1").status_code == 404


def test_stale_journal_edit_is_409():
    api, _ = library_client(UpdateJournalEntry=AsyncMock(side_effect=Failure(
        grpc.StatusCode.FAILED_PRECONDITION, "This changed since you opened it.")))
    api.cookies.set("session", "s")
    response = api.put("/api/journal/3", json={"fields": ENTRY_FIELDS, "version": "old"})
    assert response.status_code == 409
    assert response.json()["detail"] == "This changed since you opened it."
