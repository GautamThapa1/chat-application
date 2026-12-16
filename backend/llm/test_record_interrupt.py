"""Journal and tracker saves wait at an interrupt for the user's answer.

A turn that proposes a record parks its graph at ``confirm_records`` and
writes nothing; the card's Save or Dismiss resumes it (record_proposals).
"""

import asyncio
import json

import pytest

from tests.proposal_testing import add_journal_entry, journal_entries, tracker_records, tracker_totals

from backend.chat import db
from tests import user_proposals as record_proposals
from backend.chat.checkpoint_store import agent_saver, thread_id_for
from backend.chat.grpc_test_support import make_user
from backend.llm import ports
from tests.chat import test_supervisor as sup

ENTRY = {"title": "Proposal done", "content": "Felt good.", "category": "work",
         "tags": ["client"], "date": "2026-01-01"}
MARKER = "conversation-marker-7f3a"


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "ri.db"))
    monkeypatch.setenv("DATABASE_KEY", "record-interrupt-key")
    db.init_db()
    return make_user("ri_user", "correct-horse")


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "A")["id"]


def propose(user_id, conversation_id, *calls, message=f"log it {MARKER}"):
    """One turn whose journal or trackers agent makes `calls`."""
    agent = "trackers" if calls[0].function_call.name.endswith("tracker_record") else "journal"
    models = sup.Models(
        streams=[[sup.response(sup.call(f"transfer_to_{agent}", instruction="Do it."))],
                 [sup.response(*calls)]],
        replies=[sup.response(sup.text("Here is the card."))],
    )
    return sup.turn(user_id, models, message, conversation_id=conversation_id,
                    can_confirm=True)


def journal_call(**changes):
    return sup.call("propose_journal_entry", **{**ENTRY, **changes})


def pending(user_id, conversation_id):
    return asyncio.run(record_proposals.list_pending(user_id, conversation_id))


def resolve(user_id, conversation_id, proposal_id, decision="save", edits=None):
    return asyncio.run(record_proposals.resolve(
        user_id, conversation_id, proposal_id, decision, edits))


def entries(user_id):
    return journal_entries(user_id)


def test_a_proposal_parks_the_turn_and_writes_nothing(user, chat):
    reply, _ = propose(user, chat, journal_call())
    assert "Here is the card." in reply
    [card] = pending(user, chat)
    assert card["type"] == "journal" and card["action"] == "create"
    assert card["fields"]["title"] == "Proposal done"
    assert entries(user) == []


def test_save_creates_once_with_the_proposal_key(user, chat):
    propose(user, chat, journal_call())
    [card] = pending(user, chat)
    outcome = resolve(user, chat, card["proposal_id"])
    assert outcome["status"] == "saved"
    assert [e["title"] for e in entries(user)] == ["Proposal done"]
    assert pending(user, chat) == []
    # The same key applied again (a crash after the write) returns the first answer.
    again = ports.records().apply_record_proposal(user, chat, card, None)
    assert again == outcome["record"] and len(entries(user)) == 1


def test_two_resumes_of_one_proposal_save_once(user, chat):
    propose(user, chat, journal_call())
    [card] = pending(user, chat)

    async def both():
        return await asyncio.gather(
            record_proposals.resolve(user, chat, card["proposal_id"], "save", None),
            record_proposals.resolve(user, chat, card["proposal_id"], "save", None))

    first, second = asyncio.run(both())
    assert sorted(o["status"] for o in (first, second)) == ["refused", "saved"]
    refused = first if first["status"] == "refused" else second
    assert refused["message"] == "This draft is no longer pending."
    assert len(entries(user)) == 1


def test_resolving_after_a_new_run_is_refused(user, chat):
    propose(user, chat, journal_call())
    [card] = pending(user, chat)
    models = sup.Models(streams=[[sup.response(sup.text("Hi"))]])
    sup.turn(user, models, "hello", conversation_id=chat, can_confirm=False)
    outcome = resolve(user, chat, card["proposal_id"])
    assert outcome == {"proposal_id": card["proposal_id"], "status": "refused",
                       "message": "This draft is no longer pending.", "record": None}
    assert entries(user) == []


def test_a_new_message_can_correct_a_pending_proposal(user, chat):
    propose(user, chat, journal_call())
    [first] = pending(user, chat)
    propose(user, chat, journal_call(content="Felt great."))
    [card] = pending(user, chat)
    assert card["proposal_id"] == first["proposal_id"]
    assert card["fields"]["content"] == "Felt great."


def test_expired_proposal_is_refused(user, chat, monkeypatch):
    propose(user, chat, journal_call())
    [card] = pending(user, chat)
    monkeypatch.setattr(record_proposals.time, "time",
                        lambda: card["created_at"] + 24 * 3600 + 1)
    assert resolve(user, chat, card["proposal_id"])["message"] == "This draft expired."
    assert pending(user, chat) == [] and entries(user) == []


def test_save_while_records_is_down_keeps_the_proposal(user, chat, monkeypatch):
    propose(user, chat, journal_call())
    [card] = pending(user, chat)

    adapter = type(ports.records())
    real, is_down = adapter.apply_record_proposal, [True]

    def maybe_down(self, *args):
        if is_down[0]:
            raise ports.RecordsUnavailable
        return real(self, *args)

    monkeypatch.setattr(adapter, "apply_record_proposal", maybe_down)
    outcome = resolve(user, chat, card["proposal_id"])
    assert outcome["status"] == "refused"
    assert outcome["message"] == "Could not save right now. Try again."
    assert [c["proposal_id"] for c in pending(user, chat)] == [card["proposal_id"]]
    is_down[0] = False
    assert resolve(user, chat, card["proposal_id"])["status"] == "saved"


def test_invalid_card_edit_keeps_the_proposal(user, chat):
    propose(user, chat, journal_call())
    [card] = pending(user, chat)
    outcome = resolve(user, chat, card["proposal_id"], edits={
        **card["fields"], "title": " "})
    assert outcome["status"] == "refused" and "title" in outcome["message"]
    assert len(pending(user, chat)) == 1 and entries(user) == []


def test_dismiss_drops_the_card_and_is_not_offered_again(user, chat):
    propose(user, chat, journal_call())
    [card] = pending(user, chat)
    assert resolve(user, chat, card["proposal_id"], "dismiss")["status"] == "dismissed"
    assert pending(user, chat) == []
    _, events = propose(user, chat, journal_call())
    [result] = [e[2] for e in events if e[0] == "tool_result"]
    assert "dismissed" in result["error"] and pending(user, chat) == []


def test_typed_yes_resumes_the_single_pending_proposal(user, chat):
    reply, _ = propose(user, chat, journal_call())
    history = [{"role": "user", "content": "log it"}, {"role": "assistant", "content": reply}]
    answer = asyncio.run(record_proposals.typed_answer(user, chat, "yes", history))
    assert answer.startswith("📔 Saved to your journal: Proposal done")
    assert [e["title"] for e in entries(user)] == ["Proposal done"]
    assert pending(user, chat) == []


def test_typed_yes_without_the_offer_line_is_left_to_the_model(user, chat):
    propose(user, chat, journal_call())
    history = [{"role": "assistant", "content": "Something else."}]
    assert asyncio.run(record_proposals.typed_answer(user, chat, "yes", history)) is None
    assert entries(user) == []


def test_parked_checkpoint_holds_no_conversation_text(user, chat):
    propose(user, chat, journal_call())
    conn = db.get_connection()
    try:
        rows = conn.execute(
            "SELECT checkpoint FROM agent_checkpoints WHERE thread_id = ?",
            (thread_id_for(user, chat),)).fetchall()
    finally:
        conn.close()
    assert rows and not any(MARKER.encode() in bytes(row["checkpoint"]) for row in rows)


def test_forgetting_stored_text_keeps_a_parked_thread(user, chat):
    propose(user, chat, journal_call())
    conn = db.get_connection()
    try:
        with conn:
            from backend.chat import checkpoint_store

            checkpoint_store.forget_unparked(conn, user)  # what a delete asks of chat
    finally:
        conn.close()
    assert len(pending(user, chat)) == 1


def test_tracker_proposal_saves_a_record(user, chat):
    propose(user, chat, sup.call(
        "propose_tracker_record", category="food", date="2026-01-01",
        amounts=[{"amount": 300, "unit": "money"}]),
        message="spent 300 on lunch")
    [card] = pending(user, chat)
    assert card["type"] == "tracker" and card["fields"]["amounts"] == [
        {"unit": "money", "amount_x100": 30000}]
    assert tracker_records(user) == []
    assert resolve(user, chat, card["proposal_id"])["status"] == "saved"
    assert [r["category"] for r in tracker_records(user)] == ["food"]


def test_a_failed_turn_leaves_no_pending_card(user, chat):
    propose(user, chat, journal_call())
    asyncio.run(record_proposals.forget_thread(user, chat))
    assert pending(user, chat) == []


def test_resolve_result_is_json_ready(user, chat):
    propose(user, chat, journal_call())
    [card] = pending(user, chat)
    json.dumps(card)
    json.dumps(resolve(user, chat, card["proposal_id"]))
