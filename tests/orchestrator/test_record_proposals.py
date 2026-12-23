"""The journal and tracker cards' routes: list, Save and Dismiss, answered in
the web app (plan 2b) over records and chat's graph state, both in process."""

import grpc
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.chat import db
from backend.chat.grpc_test_support import make_user
from backend.orchestrator import proposals
from backend.orchestrator.record_proposals import router
from tests.orchestrator.fake_auth import FakeAuth
from tests.proposal_testing import (
    journal_entry, pending, tracker, tracker_records, tracker_totals,
)

LUNCH = {"category": "food", "event_date": "2026-12-01", "note": "lunch",
         "amounts": [{"unit": "npr", "amount_x100": 45050}]}
TRACKER_EDITS = {"category": "food", "event_date": "2026-12-01", "note": "dinner",
                 "amounts": [{"unit": "npr", "amount": 500.25}]}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "cards.db"))
    monkeypatch.setenv("DATABASE_KEY", "cards-key")
    db.init_db()
    user_id = make_user("card_user")
    chat = db.create_conversation(user_id, "Chat")["id"]
    app = FastAPI()
    app.state.auth_stub = FakeAuth(user_id=user_id)
    app.include_router(router)
    api = TestClient(app)
    api.cookies.set("session", "s")
    return api, user_id, chat


def _post(api, chat, proposal_id, body):
    return api.post(f"/api/conversations/{chat}/record-proposals/{proposal_id}", json=body)


def test_requires_a_session(setup):
    api, user_id, chat = setup
    proposal = tracker(user_id, chat, "create", LUNCH)
    api.cookies.clear()
    assert _post(api, chat, proposal["proposal_id"], {"decision": "save"}).status_code == 401
    assert len(pending(user_id, chat)) == 1


def test_list_save_with_edits_and_dismiss(setup):
    api, user_id, chat = setup
    first = tracker(user_id, chat, "create", LUNCH)
    second = tracker(user_id, chat, "create", {**LUNCH, "category": "transport"})
    journal_entry(user_id, chat, "create", {"title": "T", "content": "C",
                                            "event_date": "2026-12-04", "category": "work",
                                            "tags": ["a"]})
    listed = api.get(f"/api/conversations/{chat}/record-proposals").json()
    assert [c["category"] for c in listed["trackers"]] == ["food", "transport"]
    assert listed["trackers"][0]["amounts"] == [{"unit": "npr", "amount": 450.5}]
    [card] = listed["journal"]
    assert card["tags"] == ["a"] and card["before"] is None and card["unchanged"] is False

    done = _post(api, chat, first["proposal_id"],
                 {"decision": "save", "tracker_edits": TRACKER_EDITS}).json()
    assert done["status"] == "saved" and done["action"] == "create" and done["record_id"] > 0
    assert tracker_totals(user_id)["by_unit"] == {"npr": 50025}
    assert _post(api, chat, second["proposal_id"],
                 {"decision": "dismiss"}).json()["status"] == "dismissed"
    for proposal in (first, second):  # saved once, dismissed: both gone
        again = _post(api, chat, proposal["proposal_id"], {"decision": "save"})
        assert again.status_code == 409
        assert again.json()["detail"] == "This draft is no longer pending."


def test_another_users_proposal_is_not_pending(setup):
    api, _, _ = setup
    other = make_user("someone_else")
    other_chat = db.create_conversation(other, "B")["id"]
    proposal = tracker(other, other_chat, "create", LUNCH)
    for decision in ("save", "dismiss"):
        assert _post(api, other_chat, proposal["proposal_id"],
                     {"decision": decision}).status_code == 409
    assert api.get(f"/api/conversations/{other_chat}/record-proposals").json()["trackers"] == []
    assert len(pending(other, other_chat)) == 1


@pytest.mark.parametrize("edit", [
    {"event_date": "2999-01-01"},
    {"amounts": [{"unit": "npr", "amount": 1.234}]},
    {"amounts": [{"unit": "parsec", "amount": 1}]},
])
def test_bad_card_edits_are_refused_and_keep_the_proposal(setup, edit):
    api, user_id, chat = setup
    proposal = tracker(user_id, chat, "create", LUNCH)
    response = _post(api, chat, proposal["proposal_id"],
                     {"decision": "save", "tracker_edits": {**TRACKER_EDITS, **edit}})
    assert response.status_code in (400, 409, 422)
    assert len(pending(user_id, chat)) == 1 and tracker_records(user_id) == []


def test_bad_answers_are_rejected(setup):
    api, user_id, chat = setup
    proposal = tracker(user_id, chat, "create", LUNCH)
    for path, body in ((proposal["proposal_id"], {"decision": "maybe"}),
                       (proposal["proposal_id"],
                        {"decision": "save", "tracker_edits": {**TRACKER_EDITS, "amounts": []}}),
                       ("bad id!", {"decision": "save"})):
        assert _post(api, chat, path, body).status_code in (404, 422)
    assert len(pending(user_id, chat)) == 1


def test_book_card_save_sends_the_edits(setup, monkeypatch):
    from backend.llm import proposals
    from backend.orchestrator.records_client import client
    from tests.proposal_testing import park
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "1")
    api, user_id, chat = setup
    card = park(user_id, chat, proposals.new("book", "create", {
        "title": "Dune", "author": "", "finished_on": "2026-12-10", "rating": 0}, summary="Dune"))
    edits = {"title": "Dune Messiah", "author": "Frank Herbert", "finished_on": "2026-12-10",
             "rating": 4}
    done = _post(api, chat, card["proposal_id"], {"decision": "save", "book_edits": edits})
    assert done.json()["status"] == "saved"
    [book] = client().book_list(user_id)[0]
    assert (book["title"], book["author"], book["rating"]) == ("Dune Messiah", "Frank Herbert", 4)


class _Refused(grpc.RpcError):
    def __init__(self, status):
        self._status = status

    def code(self):
        return self._status


@pytest.mark.parametrize("status, http, detail", [
    (grpc.StatusCode.NOT_FOUND, 404, "Conversation not found."),
    (grpc.StatusCode.UNAVAILABLE, 503, "Service temporarily unavailable."),
])
def test_a_chat_the_service_refuses_is_not_a_server_error(setup, monkeypatch, status, http, detail):
    # Seen live: a missing chat's cards answered 500.
    api, _, _ = setup

    def refuse(self, who, conversation_id):
        raise _Refused(status)

    monkeypatch.setattr(type(proposals._get()), "marker", refuse)
    for response in (api.get("/api/conversations/999/record-proposals"),
                     _post(api, 999, "p1", {"decision": "save"})):
        assert (response.status_code, response.json()["detail"]) == (http, detail)
