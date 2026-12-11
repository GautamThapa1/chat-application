from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.orchestrator.fake_auth import FakeAuth
from backend.generated import chat_pb2
from backend.orchestrator.trackers import router

FIELDS = chat_pb2.TrackerFields(
    category="workout", event_date="2026-12-04", note="run",
    amounts=[chat_pb2.TrackerAmount(unit="km", amount=5),
             chat_pb2.TrackerAmount(unit="min", amount=28)])
DRAFT = chat_pb2.TrackerDraft(
    draft_id=7, action="edit", record_id=3, fields=FIELDS,
    before=chat_pb2.TrackerFields(category="workout", event_date="2026-12-04",
                                  amounts=[chat_pb2.TrackerAmount(unit="km", amount=4)]))


class Failure(grpc.aio.AioRpcError):
    def __init__(self, code, details):
        self._c, self._d = code, details

    def code(self):
        return self._c

    def details(self):
        return self._d


def client(**overrides):
    stub = SimpleNamespace(
        ListTrackerDrafts=AsyncMock(
            return_value=chat_pb2.ListTrackerDraftsResponse(drafts=[DRAFT])),
        ConfirmTrackerDraft=AsyncMock(
            return_value=chat_pb2.ConfirmTrackerDraftResponse(action="create", record_id=3)),
        DismissTrackerDraft=AsyncMock(
            return_value=chat_pb2.DismissTrackerDraftResponse(success=True)),
    )
    for name, value in overrides.items():
        setattr(stub, name, value)
    app = FastAPI()
    app.state.grpc_stub = stub
    app.state.auth_stub = FakeAuth()
    app.include_router(router)
    return TestClient(app), stub


EDITS = {"category": "food", "event_date": "2026-12-01", "note": "",
         "amounts": [{"unit": "money", "amount": 350}]}


def test_requires_a_session():
    api, stub = client()
    assert api.post("/api/tracker-drafts/7/confirm", json={}).status_code == 401
    stub.ConfirmTrackerDraft.assert_not_awaited()


def test_list_confirm_and_dismiss():
    api, stub = client()
    api.cookies.set("session", "s")
    [listed] = api.get("/api/conversations/2/tracker-drafts").json()["drafts"]
    assert listed["draft_id"] == 7 and listed["record_id"] == 3
    assert listed["amounts"] == [{"unit": "km", "amount": 5}, {"unit": "min", "amount": 28}]
    assert listed["before"]["amounts"] == [{"unit": "km", "amount": 4}]
    assert api.post("/api/tracker-drafts/7/confirm", json={}).json()["record_id"] == 3
    assert not stub.ConfirmTrackerDraft.await_args.args[0].HasField("edits")
    api.post("/api/tracker-drafts/7/confirm", json={"edits": EDITS})
    sent = stub.ConfirmTrackerDraft.await_args.args[0].edits
    assert sent.category == "food" and sent.amounts[0].amount == 350
    assert api.delete("/api/tracker-drafts/7").status_code == 200


def test_edits_are_bounded():
    api, stub = client()
    api.cookies.set("session", "s")
    for bad in ({"amounts": []}, {"amounts": EDITS["amounts"] * 4}, {"note": "x" * 201}):
        response = api.post("/api/tracker-drafts/7/confirm", json={"edits": {**EDITS, **bad}})
        assert response.status_code == 422
    stub.ConfirmTrackerDraft.assert_not_awaited()


def test_errors_are_mapped():
    for code, status in ((grpc.StatusCode.INVALID_ARGUMENT, 400),
                         (grpc.StatusCode.NOT_FOUND, 404)):
        api, _ = client(ConfirmTrackerDraft=AsyncMock(side_effect=Failure(code, "why")))
        api.cookies.set("session", "s")
        response = api.post("/api/tracker-drafts/7/confirm", json={})
        assert (response.status_code, response.json()["detail"]) == (status, "why")


# --------------------------------------------------------------------------- #
# The sidebar library: list, edit and delete records
# --------------------------------------------------------------------------- #
RECORD = chat_pb2.TrackerRecord(id=3, version="v1", fields=FIELDS)


def library_client(**overrides):
    return client(**{**dict(
        ListTrackerRecords=AsyncMock(return_value=chat_pb2.ListTrackerRecordsResponse(
            records=[RECORD], month="2026-12", total_count=51,
            month_totals=[chat_pb2.TrackerAmount(unit="km", amount=8)])),
        UpdateTrackerRecord=AsyncMock(return_value=RECORD),
        DeleteTrackerRecord=AsyncMock(
            return_value=chat_pb2.DeleteTrackerRecordResponse(success=True))),
        **overrides})


def test_record_routes_require_a_session():
    api, stub = library_client()
    assert api.get("/api/trackers").status_code == 401
    assert api.put("/api/trackers/3", json={"fields": EDITS, "version": "v1"}).status_code == 401
    assert api.delete("/api/trackers/3?version=v1").status_code == 401
    stub.ListTrackerRecords.assert_not_awaited()


def test_list_records_shape():
    api, _ = library_client()
    api.cookies.set("session", "s")

    body = api.get("/api/trackers").json()

    assert body == {
        "records": [{
            "record_id": 3, "version": "v1", "category": "workout",
            "event_date": "2026-12-04", "note": "run",
            "amounts": [{"unit": "km", "amount": 5.0}, {"unit": "min", "amount": 28.0}],
        }],
        "month": "2026-12",
        "month_totals": [{"unit": "km", "amount": 8.0}],
        "pagination": {"limit": 20, "offset": 0, "total_count": 51},
    }


def test_update_and_delete_record_forward_the_version():
    api, stub = library_client()
    api.cookies.set("session", "s")

    updated = api.put("/api/trackers/3", json={"fields": EDITS, "version": "v1"})
    deleted = api.delete("/api/trackers/3?version=v1")

    assert updated.json()["record_id"] == 3
    sent = stub.UpdateTrackerRecord.await_args.args[0]
    assert (sent.record_id, sent.version, sent.fields.category) == (3, "v1", "food")
    assert [(a.unit, a.amount) for a in sent.fields.amounts] == [("money", 350)]
    assert deleted.json() == {"ok": True}
    assert stub.DeleteTrackerRecord.await_args.args[0].version == "v1"


def test_record_not_found_is_404():
    api, _ = library_client(DeleteTrackerRecord=AsyncMock(side_effect=Failure(
        grpc.StatusCode.NOT_FOUND, "Record not found.")))
    api.cookies.set("session", "s")
    assert api.delete("/api/trackers/3?version=v1").status_code == 404


def test_stale_trackers_edit_is_409():
    api, _ = library_client(UpdateTrackerRecord=AsyncMock(side_effect=Failure(
        grpc.StatusCode.FAILED_PRECONDITION, "This changed since you opened it.")))
    api.cookies.set("session", "s")
    response = api.put("/api/trackers/3", json={"fields": EDITS, "version": "old"})
    assert response.status_code == 409
    assert response.json()["detail"] == "This changed since you opened it."


def test_list_records_pass_paging():
    api, stub = library_client()
    api.cookies.set("session", "s")
    api.get("/api/trackers?limit=10&offset=20")
    sent = stub.ListTrackerRecords.await_args.args[0]
    assert (sent.limit, sent.offset) == (10, 20)
    assert api.get("/api/trackers?limit=0").status_code == 422
