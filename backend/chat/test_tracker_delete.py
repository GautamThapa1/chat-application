"""Deleting tracker records: one by a card the user confirms, all by a typed phrase."""

import json

import pytest

from backend.chat.proposal_testing import add_journal_entry, journal_entries, tracker_records, tracker_totals

from backend.chat.grpc_test_support import make_user
from backend.chat import db, trackers
from backend.chat.proposal_testing import pending, save, saved_record, tracker
from backend.llm import gemini_chat
from backend.llm.turn_control import TurnControl

WALK = {"category": "workout", "event_date": "2026-12-07", "note": "walking",
        "amounts": [{"unit": "min", "amount_x100": 2000}]}
LUNCH = {"category": "food", "event_date": "2026-12-06", "note": "lunch",
         "amounts": [{"unit": "money", "amount_x100": 45000}]}


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "delete.db"))
    monkeypatch.setenv("DATABASE_KEY", "tracker-delete-key")
    db.init_db()
    return make_user("delete_user", "correct-horse")


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "records")["id"]


def saved(user, chat, fields):
    return saved_record(user, chat, fields)


def call(user, name, args, control):
    return gemini_chat.dispatch_tool_call(
        name, args, user, user_message="delete my walk", history=[],
        confirmation_token="t", control=control).response


def record_ids(user):
    return [r["record_id"] for r in tracker_totals(user, None, None)["records"]]


# --- storage ---------------------------------------------------------------------

def test_a_delete_card_deletes_the_record_only_when_confirmed(user, chat):
    walk, lunch = saved(user, chat, WALK), saved(user, chat, LUNCH)
    draft = tracker(user, chat, "delete", record_id=walk)
    assert draft["action"] == "delete" and draft["fields"]["note"] == "walking"  # shows what goes
    assert sorted(record_ids(user)) == [walk, lunch]  # nothing deleted yet

    done = save(user, chat, draft)
    assert done["action"] == "delete" and done["record_id"] == walk
    assert record_ids(user) == [lunch]
    assert pending(user, chat) == []


def test_a_record_changed_after_its_delete_card_is_not_deleted(user, chat):
    walk = saved(user, chat, WALK)
    card = tracker(user, chat, "delete", record_id=walk)
    edit = tracker(user, chat, "edit", {**WALK, "note": "brisk walk"}, record_id=walk)
    save(user, chat, edit)
    with pytest.raises(db.InvalidInput, match="changed"):
        save(user, chat, card)
    assert record_ids(user) == [walk]


def test_another_users_record_cannot_get_a_delete_card(user, chat):
    other = make_user("delete_other", "correct-horse")
    theirs = saved(other, db.create_conversation(other, "x")["id"], WALK)
    with pytest.raises(db.InvalidInput, match="not found"):
        tracker(user, chat, "delete", record_id=theirs)


def test_the_old_drafts_table_is_dropped(user, chat):
    conn = db.get_connection()
    with conn:
        conn.execute("CREATE TABLE tracker_drafts (draft_id INTEGER PRIMARY KEY)")
    conn.close()
    db.init_db()
    conn = db.get_connection()
    try:
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    finally:
        conn.close()
    assert not {"tracker_drafts", "journal_drafts"} & names


# --- the tools ---------------------------------------------------------------------

def test_listing_records_gives_their_ids_newest_first(user, chat):
    lunch, walk = saved(user, chat, LUNCH), saved(user, chat, WALK)
    listed = call(user, "list_tracker_records", {}, TurnControl(conversation_id=chat))
    assert [r["record_id"] for r in listed["records"]] == [walk, lunch]
    only_food = call(user, "list_tracker_records", {"category": "food"},
                     TurnControl(conversation_id=chat))
    assert [r["record_id"] for r in only_food["records"]] == [lunch]


def test_delete_tool_makes_a_card_for_a_listed_record(user, chat):
    walk = saved(user, chat, WALK)
    control = TurnControl(conversation_id=chat)
    call(user, "list_tracker_records", {}, control)
    result = call(user, "delete_tracker_record", {"record_id": walk}, control)
    assert result["action"] == "delete" and "card" in result["status"].lower()
    assert result["proposal_id"] in control.touched  # stays pending after the reply
    assert record_ids(user) == [walk]  # the card deletes it, not the tool


def test_a_guessed_record_id_is_refused(user, chat):
    walk = saved(user, chat, WALK)
    control = TurnControl(conversation_id=chat)
    result = call(user, "delete_tracker_record", {"record_id": walk}, control)
    assert "list_tracker_records" in result["error"]
    assert control.proposals == []


def test_a_regenerated_reply_cannot_offer_a_delete(user, chat):
    walk = saved(user, chat, WALK)
    control = TurnControl(conversation_id=chat, allow_writes=False)
    call(user, "list_tracker_records", {}, control)
    result = call(user, "delete_tracker_record", {"record_id": walk}, control)
    assert result["error"].startswith("Changes are blocked")


def test_the_delete_tools_belong_to_the_trackers_specialist():
    from backend.llm.graph.supervisor import AGENTS
    assert {"list_tracker_records", "delete_tracker_record"} <= set(AGENTS["trackers"][1])
    assert "delete_tracker_record" in gemini_chat.WRITE_TOOLS
    assert "list_tracker_records" not in gemini_chat.WRITE_TOOLS


def test_a_record_list_result_names_no_raw_hashes(user, chat):
    saved(user, chat, WALK)
    listed = call(user, "list_tracker_records", {}, TurnControl(conversation_id=chat))
    assert "source_hash" not in json.dumps(listed)


# --- delete all: a card the user confirms (see test_clear_cards.py) -------------------

def ask_clear(user, chat, args):
    control = TurnControl(conversation_id=chat, can_confirm=True)
    return gemini_chat.dispatch_tool_call(
        "clear_tracker_records", args, user, user_message="delete all my records",
        history=[], confirmation_token="unused", control=control).response


def test_an_unknown_category_is_refused(user, chat):
    assert "category" in ask_clear(user, chat, {"category": "snacks"})["error"]


def test_an_older_confirmations_table_is_rebuilt_for_trackers(user, chat):
    conn = db.get_connection()
    with conn:
        # The table as it was before tracker cards: no clear_trackers, no scope.
        old = """CREATE TABLE pending_confirmations (
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            conversation_id INTEGER NOT NULL,
            action TEXT NOT NULL CHECK (action IN ('clear_notes', 'clear_tasks')),
            token_hash TEXT NOT NULL, expires_at INTEGER NOT NULL,
            PRIMARY KEY (user_id, conversation_id, action),
            FOREIGN KEY (conversation_id, user_id)
                REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE)"""
        conn.execute("DROP TABLE pending_confirmations")
        conn.execute(old)
    conn.close()
    db.init_db()
    assert ask_clear(user, chat, {"category": "food"})["status"] == "🗑️ Delete-all card ready"


def test_clearing_belongs_to_the_trackers_specialist():
    from backend.llm.graph.supervisor import AGENTS
    assert "clear_tracker_records" in AGENTS["trackers"][1]
    assert "clear_tracker_records" in gemini_chat.WRITE_TOOLS
