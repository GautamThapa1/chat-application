"""Card answers in the web app (plan 2b): two answers to one card apply it once."""

import asyncio

import pytest

from backend.chat import db
from backend.chat.grpc_test_support import make_user
from backend.orchestrator import proposals
from backend.orchestrator.grpc_session import Identity
from tests.proposal_testing import pending, tracker, tracker_records

LUNCH = {"category": "food", "event_date": "2026-12-01", "note": "lunch",
         "amounts": [{"unit": "money", "amount_x100": 45050}]}


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "answers.db"))
    monkeypatch.setenv("DATABASE_KEY", "answers-key")
    db.init_db()
    user_id = make_user("answers_user")
    return user_id, db.create_conversation(user_id, "Chat")["id"]


def test_two_answers_to_one_card_apply_it_once(chat):
    """A double click or two tabs: the thread lock lets one Save apply the card;
    the other is told it is no longer pending, and records holds one record."""
    user_id, conversation = chat
    card = tracker(user_id, conversation, "create", LUNCH)
    who = Identity(user_id, "UTC")

    async def both():
        return await asyncio.gather(*(
            proposals.resolve(who, conversation, card["proposal_id"], decision, None)
            for decision in ("save", "save")))

    outcomes = asyncio.run(both())
    assert sorted(o["status"] for o in outcomes) == ["refused", "saved"]
    assert [o["message"] for o in outcomes if o["status"] == "refused"] == [
        "This draft is no longer pending."]
    assert len(tracker_records(user_id)) == 1 and pending(user_id, conversation) == []


def test_a_running_turn_hides_cards_from_another_asker(chat):
    user_id, conversation = chat
    tracker(user_id, conversation, "create", LUNCH)
    db.set_turn_marker(user_id, conversation, "running")
    who = Identity(user_id, "UTC")
    assert asyncio.run(proposals.list_pending(who, conversation)) == []
    # The running turn itself may answer (a typed yes inside its own turn).
    assert asyncio.run(proposals._settled(who, conversation, "running"))
