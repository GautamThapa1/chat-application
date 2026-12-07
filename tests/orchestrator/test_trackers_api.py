from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
from fastapi import FastAPI
from fastapi.testclient import TestClient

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
