"""The sidebar's journal and tracker routes call records as the signed-in user."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.generated import records_pb2
from backend.orchestrator import journal, trackers
from tests.orchestrator.fake_auth import FakeAuth, rpc_error

JOURNAL = records_pb2.JournalFields(title="T", content="C", event_date="2026-12-04",
                                    category="work", tags=["a"])
ENTRY = records_pb2.JournalEntry(id=3, version="v1", created_at=1764842400, fields=JOURNAL)
RECORD = records_pb2.TrackerRecord(
    record_id=3, version="v1", fields=records_pb2.TrackerFields(
        category="workout", event_date="2026-12-04", note="run",
        amounts=[records_pb2.TrackerAmount(unit="km", amount_x100=500),
                 records_pb2.TrackerAmount(unit="min", amount_x100=2800)]))
JOURNAL_EDIT = {"title": "N", "content": "C", "event_date": "2026-12-01",
                "category": "work", "tags": []}
TRACKER_EDIT = {"category": "food", "event_date": "2026-12-01", "note": "",
                "amounts": [{"unit": "money", "amount": 350.25}]}


def client(timezone="Asia/Kathmandu", **overrides):
    stub = SimpleNamespace(
        ListJournalEntries=AsyncMock(return_value=records_pb2.JournalEntries(
            entries=[ENTRY], total=41)),
        UpdateJournalEntry=AsyncMock(return_value=ENTRY),
        DeleteJournalEntry=AsyncMock(return_value=records_pb2.Deleted(count=1)),
        ListTrackerRecords=AsyncMock(return_value=records_pb2.TrackerRecords(
            records=[RECORD], total=51)),
        TrackerTotals=AsyncMock(return_value=records_pb2.TrackerTotalsResponse(
            by_unit=[records_pb2.TrackerAmount(unit="km", amount_x100=800)])),
        UpdateTrackerRecord=AsyncMock(return_value=RECORD),
        DeleteTrackerRecord=AsyncMock(return_value=records_pb2.Deleted(count=1)),
    )
    for name, value in overrides.items():
        setattr(stub, name, value)
    app = FastAPI()
    app.state.records_stub = stub
    app.state.auth_stub = FakeAuth(user_id=7, timezone=timezone)
    app.include_router(journal.router)
    app.include_router(trackers.router)
    return TestClient(app), stub


def identity(mock):
    return dict(mock.await_args.kwargs["metadata"])


def test_routes_require_a_session():
    api, stub = client()
    assert api.get("/api/journal").status_code == 401
    assert api.get("/api/trackers").status_code == 401
    assert api.delete("/api/trackers/3?version=v1").status_code == 401
    stub.ListJournalEntries.assert_not_awaited()
    stub.ListTrackerRecords.assert_not_awaited()


def test_sidebar_routes_call_records_with_the_identity():
    api, stub = client()
    api.cookies.set("session", "s")
    body = api.get("/api/journal?limit=5&offset=10").json()
    assert body["entries"] == [{"entry_id": 3, **JOURNAL_EDIT, "title": "T",
                                "event_date": "2026-12-04", "tags": ["a"],
                                "created_at": "2025-12-04 10:00:00", "version": "v1"}]
    assert body["pagination"] == {"limit": 5, "offset": 10, "total_count": 41}
    sent = identity(stub.ListJournalEntries)
    assert (sent["x-user-id"], sent["x-user-tz"]) == ("7", "Asia/Kathmandu")
    assert sent["x-internal-token"] == "test-internal-token"


def test_journal_edits_and_deletes_forward_the_version_with_a_key():
    api, stub = client()
    api.cookies.set("session", "s")
    assert api.put("/api/journal/3", json={"fields": JOURNAL_EDIT, "version": "v1"}
                   ).status_code == 200
    sent = stub.UpdateJournalEntry.await_args.args[0]
    assert (sent.id, sent.version, sent.fields.title) == (3, "v1", "N") and sent.key
    assert api.delete("/api/journal/3?version=v1").json() == {"ok": True}
    sent = stub.DeleteJournalEntry.await_args.args[0]
    assert (sent.id, sent.version) == (3, "v1") and sent.key


def test_errors_reach_the_browser():
    for code, status in ((grpc.StatusCode.INVALID_ARGUMENT, 400),
                         (grpc.StatusCode.NOT_FOUND, 404),
                         (grpc.StatusCode.FAILED_PRECONDITION, 409)):
        api, _ = client(UpdateJournalEntry=AsyncMock(side_effect=rpc_error(code, "why")))
        api.cookies.set("session", "s")
        response = api.put("/api/journal/3", json={"fields": JOURNAL_EDIT, "version": "v1"})
        assert (response.status_code, response.json()["detail"]) == (status, "why")
    api, _ = client(ListJournalEntries=AsyncMock(
        side_effect=rpc_error(grpc.StatusCode.UNAVAILABLE, "secret detail")))
    api.cookies.set("session", "s")
    response = api.get("/api/journal")
    assert response.status_code == 503 and "secret" not in response.text


def test_tracker_list_has_this_months_totals_in_the_users_timezone():
    api, stub = client()
    api.cookies.set("session", "s")
    body = api.get("/api/trackers?limit=20&offset=0").json()
    assert body["records"][0]["amounts"] == [{"unit": "km", "amount": 5.0},
                                             {"unit": "min", "amount": 28.0}]
    assert body["month_totals"] == [{"unit": "km", "amount": 8.0}]
    assert body["pagination"]["total_count"] == 51
    asked = stub.TrackerTotals.await_args.args[0]
    assert asked.start.endswith("-01") and asked.start[:7] == body["month"]


def test_tracker_edits_send_exact_hundredths():
    api, stub = client()
    api.cookies.set("session", "s")
    api.put("/api/trackers/3", json={"fields": TRACKER_EDIT, "version": "v1"})
    sent = stub.UpdateTrackerRecord.await_args.args[0]
    assert sent.fields.amounts[0].amount_x100 == 35025 and sent.version == "v1" and sent.key
    bad = {**TRACKER_EDIT, "amounts": [{"unit": "money", "amount": 1.234}]}
    assert api.put("/api/trackers/3", json={"fields": bad, "version": "v1"}).status_code == 400
    for wrong in ({"amounts": []}, {"note": "x" * 201}):
        assert api.put("/api/trackers/3", json={"fields": {**TRACKER_EDIT, **wrong},
                                                "version": "v1"}).status_code == 422
