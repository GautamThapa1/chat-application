"""The trackers specialist drafts records from what the user said; nothing is saved
without the card, nothing is guessed, and repeats make nothing new."""

import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import db, trackers
from backend.llm.graph.supervisor import AGENTS, agent_prompt
from backend.llm.gemini_chat import dispatch_tool_call
from backend.chat.test_chat_stream import chat_setup  # noqa: F401 - fixture
from backend.llm.turn_control import TurnControl

COFFEE = {"category": "food", "amounts": [{"amount": 300, "unit": "rs"}], "note": "coffee"}


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "tt.db"))
    monkeypatch.setenv("DATABASE_KEY", "tracker-tools-key")
    db.init_db()
    return make_user("tt_user", "correct-horse")


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "A")["id"]


def call(user_id, name, args, control, user_message):
    return dispatch_tool_call(
        name, args, user_id, user_message=user_message, history=[],
        confirmation_token="t", control=control).response


def control_for(chat, **extra):
    return TurnControl(conversation_id=chat, **extra)


def amounts(draft):
    return [(a["unit"], a["amount_x100"]) for a in draft["amounts"]]


def test_one_activity_with_two_numbers_is_one_record(user, chat):
    result = call(user, "propose_tracker_record",
                  {"category": "workout", "note": "run",
                   "amounts": [{"amount": 5, "unit": "km"}, {"amount": 28, "unit": "minutes"}]},
                  control_for(chat), "Ran 5 km in 28 min")
    assert result["status"] == "🔢 Record draft ready"
    [draft] = trackers.list_drafts(user, chat)
    assert amounts(draft) == [("km", 500), ("min", 2800)]
    assert trackers.totals(user, None, None)["count"] == 0  # nothing saved yet


def test_two_records_in_one_message_make_two_drafts(user, chat):
    control = control_for(chat)
    message = "Ran 5 km and spent 300 on coffee"
    call(user, "propose_tracker_record",
         {"category": "workout", "amounts": [{"amount": 5, "unit": "km"}]}, control, message)
    call(user, "propose_tracker_record", COFFEE, control, message)
    assert [d["category"] for d in trackers.list_drafts(user, chat)] == ["workout", "food"]


def test_hours_are_stored_as_minutes(user, chat):
    call(user, "propose_tracker_record",
         {"category": "reading", "amounts": [{"amount": 1.5, "unit": "hours"}]},
         control_for(chat), "read for 1.5 hours")
    assert amounts(trackers.list_drafts(user, chat)[0]) == [("min", 9000)]


def test_an_amount_not_in_the_message_is_refused(user, chat):
    result = call(user, "propose_tracker_record", COFFEE, control_for(chat),
                  "spent some on coffee")
    assert "not in the user's message" in result["error"]
    assert trackers.list_drafts(user, chat) == []


@pytest.mark.parametrize("change", [
    {"category": "snacks"}, {"amounts": [{"amount": 300, "unit": "parsecs"}]},
    {"amounts": []}, {"date": "2999-01-01"},
])
def test_bad_proposals_go_back_to_the_model(user, chat, change):
    result = call(user, "propose_tracker_record", {**COFFEE, **change}, control_for(chat),
                  "spent 300 on coffee")
    assert "error" in result
    assert trackers.list_drafts(user, chat) == []


def test_a_correction_updates_the_pending_draft(user, chat):
    call(user, "propose_tracker_record", COFFEE, control_for(chat), "spent 300 on coffee")
    result = call(user, "correct_tracker_record",
                  {"amounts": [{"amount": 350, "unit": "rs"}]},
                  control_for(chat), "sorry, it was 350")
    assert "error" not in result
    [draft] = trackers.list_drafts(user, chat)
    assert amounts(draft) == [("money", 35000)] and draft["note"] == "coffee"


def test_a_correction_after_saving_makes_an_edit_draft(user, chat):
    call(user, "propose_tracker_record", COFFEE, control_for(chat), "spent 300 on coffee")
    trackers.confirm_draft(user, trackers.list_drafts(user, chat)[0]["draft_id"])
    call(user, "correct_tracker_record", {"amounts": [{"amount": 350, "unit": "rs"}]},
         control_for(chat), "sorry, it was 350")
    [draft] = trackers.list_drafts(user, chat)
    assert draft["action"] == "edit"
    assert amounts(draft) == [("money", 35000)]
    assert trackers.totals(user, None, None)["by_unit"] == {"money": 30000}  # until saved


def test_an_ambiguous_correction_changes_nothing(user, chat):
    control = control_for(chat)
    message = "spent 300 on coffee and 450 on lunch"
    call(user, "propose_tracker_record", COFFEE, control, message)
    call(user, "propose_tracker_record",
         {"category": "food", "note": "lunch", "amounts": [{"amount": 450, "unit": "rs"}]},
         control, message)
    result = call(user, "correct_tracker_record", {"amounts": [{"amount": 350, "unit": "rs"}]},
                  control_for(chat), "sorry, it was 350")
    assert "Several records match" in result["error"]
    assert sorted(amounts(d)[0][1] for d in trackers.list_drafts(user, chat)) == [30000, 45000]


def test_a_correction_with_nothing_to_correct_says_so(user, chat):
    result = call(user, "correct_tracker_record", {"amounts": [{"amount": 350, "unit": "rs"}]},
                  control_for(chat), "sorry, it was 350")
    assert "No record" in result["error"]


def test_a_repeated_message_makes_no_second_draft(user, chat):
    first = call(user, "propose_tracker_record", COFFEE, control_for(chat), "spent 300 on coffee")
    again = call(user, "propose_tracker_record", COFFEE, control_for(chat), "Spent 300 on  coffee")
    assert again["status"] == "Already drafted" and again["draft_id"] == first["draft_id"]
    assert len(trackers.list_drafts(user, chat)) == 1


def test_a_repeated_message_after_saving_makes_no_draft(user, chat):
    first = call(user, "propose_tracker_record", COFFEE, control_for(chat), "spent 300 on coffee")
    trackers.confirm_draft(user, first["draft_id"])
    again = call(user, "propose_tracker_record", COFFEE, control_for(chat), "spent 300 on coffee")
    assert again["status"] == "Already saved"
    assert trackers.list_drafts(user, chat) == []


@pytest.mark.parametrize("message", ["Spent 450", "spent 450 rs", "I paid 450 today"])
def test_a_message_that_does_not_say_what_for_is_refused(user, chat, message):
    result = call(user, "propose_tracker_record",
                  {"category": "other", "amounts": [{"amount": 450, "unit": "rs"}]},
                  control_for(chat), message)
    assert "what it was for" in result["error"]
    assert trackers.list_drafts(user, chat) == []


def test_a_repeat_after_a_correction_makes_nothing_new(user, chat):
    message = "Ran 5 km and spent 300 on coffee"
    run = {"category": "workout", "amounts": [{"amount": 5, "unit": "km"}], "note": "run"}
    first = control_for(chat)
    call(user, "propose_tracker_record", run, first, message)
    call(user, "propose_tracker_record", COFFEE, first, message)
    call(user, "correct_tracker_record", {"category": "food", "amounts": [{"amount": 350, "unit": "rs"}]},
         control_for(chat), "sorry, the coffee was 350")
    again = control_for(chat)
    results = [call(user, "propose_tracker_record", args, again, message) for args in (run, COFFEE)]
    assert [r["status"] for r in results] == ["Already drafted", "Already drafted"]
    assert sorted(amounts(d)[0] for d in trackers.list_drafts(user, chat)) == [
        ("km", 500), ("money", 35000)]


def test_two_like_records_repeated_match_two_items(user, chat):
    message = "spent 300 and 300 on coffee"
    first = control_for(chat)
    call(user, "propose_tracker_record", COFFEE, first, message)
    call(user, "propose_tracker_record", COFFEE, first, message)
    assert len(trackers.list_drafts(user, chat)) == 2  # two records in one message
    again = control_for(chat)
    ids = {call(user, "propose_tracker_record", COFFEE, again, message)["draft_id"] for _ in range(2)}
    assert len(ids) == 2 and len(trackers.list_drafts(user, chat)) == 2


def test_a_second_specialist_repeating_a_record_makes_no_duplicate(user, chat):
    # The router split "Ran 5 km and spent 300 on coffee" into two hand-offs and the
    # first specialist drafted both records; the second drafts the coffee again.
    control = control_for(chat)
    message = "Ran 5 km and spent 300 on coffee"
    call(user, "propose_tracker_record",
         {"category": "workout", "amounts": [{"amount": 5, "unit": "km"}]}, control, message)
    first = call(user, "propose_tracker_record", COFFEE, control, message)
    again = call(user, "propose_tracker_record", COFFEE, control, message)
    assert again["status"] == "Already drafted" and again["draft_id"] == first["draft_id"]
    assert len(trackers.list_drafts(user, chat)) == 2


def test_a_correction_fixes_what_was_logged_last_not_an_older_draft(user, chat, monkeypatch):
    clock = [1_000_000]
    monkeypatch.setattr(trackers.time, "time", lambda: clock[0])
    monkeypatch.setattr("backend.llm.tracker_tools.time.time", lambda: clock[0])
    call(user, "propose_tracker_record",
         {"category": "food", "note": "lunch", "amounts": [{"amount": 450, "unit": "rs"}]},
         control_for(chat), "spent 450 on lunch")  # left unsaved
    clock[0] += 60
    coffee = call(user, "propose_tracker_record", COFFEE, control_for(chat), "spent 300 on coffee")
    trackers.confirm_draft(user, coffee["draft_id"])
    clock[0] += 60
    call(user, "correct_tracker_record", {"amounts": [{"amount": 350, "unit": "rs"}]},
         control_for(chat), "sorry, it was 350")
    drafts = {d["note"]: d for d in trackers.list_drafts(user, chat)}
    assert amounts(drafts["lunch"]) == [("money", 45000)]  # untouched
    assert [d["action"] for d in drafts.values()].count("edit") == 1


def test_a_pending_draft_is_a_repeat_whatever_its_age(user, chat, monkeypatch):
    clock = [1_000_000]
    monkeypatch.setattr(trackers.time, "time", lambda: clock[0])
    monkeypatch.setattr("backend.llm.tracker_tools.time.time", lambda: clock[0])
    first = call(user, "propose_tracker_record", COFFEE, control_for(chat), "spent 300 on coffee")
    clock[0] += 3600
    again = call(user, "propose_tracker_record", COFFEE, control_for(chat), "spent 300 on coffee")
    assert again["status"] == "Already drafted" and again["draft_id"] == first["draft_id"]


def test_a_draft_needs_a_saved_chat(user):
    result = call(user, "propose_tracker_record", COFFEE, TurnControl(), "spent 300 on coffee")
    assert "saved chat" in result["error"]


def test_a_regenerated_reply_may_draft_again(user, chat):
    result = call(user, "propose_tracker_record", COFFEE, control_for(chat, allow_writes=False),
                  "spent 300 on coffee")
    assert "error" not in result


def test_the_trackers_agent_owns_the_tracker_tools():
    assert AGENTS["trackers"][1] == ("propose_tracker_record", "correct_tracker_record",
                                     "list_tracker_records", "delete_tracker_record",
                                     "clear_tracker_records")


def test_trackers_prompt_asks_instead_of_guessing():
    prompt = " ".join(agent_prompt("trackers").split())
    assert "ask one short question" in prompt and "never guess" in prompt
    assert "Already drafted" in prompt and "already logged" in prompt


def test_router_sends_logs_to_trackers_not_the_journal():
    prompt = " ".join(agent_prompt("router").split())
    assert "transfer_to_trackers" in prompt and "not to the journal" in prompt


def test_an_edited_message_drops_its_tracker_drafts(chat_setup):
    user_id, _, chat, _ = chat_setup
    db.save_conversation(user_id, chat, "one", "first", "s1")
    db.save_conversation(user_id, chat, "two", "second", "s2")
    m = [row["id"] for row in db.get_conversation_messages(user_id, chat)]
    fields = {"category": "food", "event_date": "2026-01-01", "note": "",
              "amounts": [{"unit": "money", "amount_x100": 100}]}
    first = trackers.create_draft(user_id, chat, "create", fields, anchor=0)["draft_id"]
    trackers.create_draft(user_id, chat, "create", fields, anchor=m[1])
    kept = trackers.create_draft(user_id, chat, "create", fields, anchor=m[1])["draft_id"]
    assert db.replace_edited_turn(user_id, chat, m[2], "new", "reply", "e1",
                                  keep_drafts=[], keep_tracker_drafts=[kept])
    assert [d["draft_id"] for d in trackers.list_drafts(user_id, chat)] == [first, kept]


def test_regenerating_drops_later_tracker_drafts(chat_setup):
    user_id, _, chat, _ = chat_setup
    db.save_conversation(user_id, chat, "one", "first", "s1")
    db.save_conversation(user_id, chat, "two", "second", "s2")
    m = [row["id"] for row in db.get_conversation_messages(user_id, chat)]
    fields = {"category": "food", "event_date": "2026-01-01", "note": "",
              "amounts": [{"unit": "money", "amount_x100": 100}]}
    first = trackers.create_draft(user_id, chat, "create", fields, anchor=0)["draft_id"]
    trackers.create_draft(user_id, chat, "create", fields, anchor=m[1])
    assert db.replace_assistant_response(user_id, chat, m[1], "again", "r1")
    assert [d["draft_id"] for d in trackers.list_drafts(user_id, chat)] == [first]
