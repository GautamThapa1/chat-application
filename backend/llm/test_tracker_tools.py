"""The trackers specialist drafts records from what the user said; nothing is saved
without the card, nothing is guessed, and repeats make nothing new."""

import pytest

from tests.proposal_testing import add_journal_entry, journal_entries, tracker_records, tracker_totals

from backend.chat.grpc_test_support import make_user
from backend.chat import db
from tests import user_proposals as record_proposals
from backend.llm.graph.supervisor import AGENTS, agent_prompt
from backend.llm.gemini_chat import dispatch_tool_call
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


class Turns:
    """Turns of one chat: each new turn carries the proposals the last one
    left pending (made or corrected), as the runner does."""

    def __init__(self, user_id, chat):
        self.user_id, self.chat, self.carried, self.last = user_id, chat, [], None

    def next(self, **extra):
        self.carried = self.pending()
        self.last = TurnControl(conversation_id=self.chat, proposals=list(self.carried),
                                **extra)
        return self.last

    def pending(self):
        return self.last.touched_proposals() if self.last else self.carried

    def drafts(self):
        return [{"proposal_id": p["proposal_id"], "action": p["action"], **p["fields"]}
                for p in self.pending()]

    def save(self, proposal_id):
        """The card's Save: apply the proposal; it is no longer pending."""
        self.carried = self.pending()
        [proposal] = [p for p in self.carried if p["proposal_id"] == proposal_id]
        record_proposals.apply(self.user_id, self.chat, proposal, None)
        self.carried = [p for p in self.carried if p is not proposal]
        self.last = None


@pytest.fixture
def turns(user, chat):
    return Turns(user, chat)


def amounts(draft):
    return [(a["unit"], a["amount_x100"]) for a in draft["amounts"]]


def test_one_activity_with_two_numbers_is_one_record(user, turns):
    result = call(user, "propose_tracker_record",
                  {"category": "workout", "note": "run",
                   "amounts": [{"amount": 5, "unit": "km"}, {"amount": 28, "unit": "minutes"}]},
                  turns.next(), "Ran 5 km in 28 min")
    assert result["status"] == "🔢 Record draft ready"
    [draft] = turns.drafts()
    assert amounts(draft) == [("km", 500), ("min", 2800)]
    assert tracker_totals(user, None, None)["count"] == 0  # nothing saved yet


def test_two_records_in_one_message_make_two_drafts(user, turns):
    control = turns.next()
    message = "Ran 5 km and spent 300 on coffee"
    call(user, "propose_tracker_record",
         {"category": "workout", "amounts": [{"amount": 5, "unit": "km"}]}, control, message)
    call(user, "propose_tracker_record", COFFEE, control, message)
    assert [d["category"] for d in turns.drafts()] == ["workout", "food"]


def test_hours_are_stored_as_minutes(user, turns):
    call(user, "propose_tracker_record",
         {"category": "reading", "amounts": [{"amount": 1.5, "unit": "hours"}]},
         turns.next(), "read for 1.5 hours")
    assert amounts(turns.drafts()[0]) == [("min", 9000)]


def test_an_amount_not_in_the_message_is_refused(user, turns):
    result = call(user, "propose_tracker_record", COFFEE, turns.next(),
                  "spent some on coffee")
    assert "not in the user's message" in result["error"]
    assert turns.drafts() == []


@pytest.mark.parametrize("change", [
    {"category": "snacks"}, {"amounts": [{"amount": 300, "unit": "parsecs"}]},
    {"amounts": []}, {"date": "2999-01-01"},
])
def test_bad_proposals_go_back_to_the_model(user, turns, change):
    result = call(user, "propose_tracker_record", {**COFFEE, **change}, turns.next(),
                  "spent 300 on coffee")
    assert "error" in result
    assert turns.drafts() == []


def test_a_correction_updates_the_pending_draft(user, turns):
    call(user, "propose_tracker_record", COFFEE, turns.next(), "spent 300 on coffee")
    result = call(user, "correct_tracker_record",
                  {"amounts": [{"amount": 350, "unit": "rs"}]},
                  turns.next(), "sorry, it was 350")
    assert "error" not in result
    [draft] = turns.drafts()
    assert amounts(draft) == [("npr", 35000)] and draft["note"] == "coffee"


def test_a_correction_after_saving_makes_an_edit_draft(user, turns):
    call(user, "propose_tracker_record", COFFEE, turns.next(), "spent 300 on coffee")
    turns.save(turns.drafts()[0]["proposal_id"])
    call(user, "correct_tracker_record", {"amounts": [{"amount": 350, "unit": "rs"}]},
         turns.next(), "sorry, it was 350")
    [draft] = turns.drafts()
    assert draft["action"] == "edit"
    assert amounts(draft) == [("npr", 35000)]
    assert tracker_totals(user, None, None)["by_unit"] == {"npr": 30000}  # until saved


def test_an_ambiguous_correction_changes_nothing(user, turns):
    control = turns.next()
    message = "spent 300 on coffee and 450 on lunch"
    call(user, "propose_tracker_record", COFFEE, control, message)
    call(user, "propose_tracker_record",
         {"category": "food", "note": "lunch", "amounts": [{"amount": 450, "unit": "rs"}]},
         control, message)
    correction = turns.next()
    result = call(user, "correct_tracker_record", {"amounts": [{"amount": 350, "unit": "rs"}]},
                  correction, "sorry, it was 350")
    assert "Several records match" in result["error"]
    assert sorted(amounts(d["fields"])[0][1] for d in correction.proposals) == [30000, 45000]


def test_a_correction_with_nothing_to_correct_says_so(user, turns):
    result = call(user, "correct_tracker_record", {"amounts": [{"amount": 350, "unit": "rs"}]},
                  turns.next(), "sorry, it was 350")
    assert "No record" in result["error"]


def test_a_repeated_message_makes_no_second_draft(user, turns):
    first = call(user, "propose_tracker_record", COFFEE, turns.next(), "spent 300 on coffee")
    again = call(user, "propose_tracker_record", COFFEE, turns.next(), "Spent 300 on  coffee")
    assert again["status"] == "Already drafted" and again["proposal_id"] == first["proposal_id"]
    assert len(turns.drafts()) == 1  # still pending: the repeat touched it


def test_a_repeated_message_after_saving_makes_no_draft(user, turns):
    first = call(user, "propose_tracker_record", COFFEE, turns.next(), "spent 300 on coffee")
    turns.save(first["proposal_id"])
    again = call(user, "propose_tracker_record", COFFEE, turns.next(), "spent 300 on coffee")
    assert again["status"] == "Already saved"
    assert turns.drafts() == []


@pytest.mark.parametrize("message", ["Spent 450", "spent 450 rs", "I paid 450 today"])
def test_a_message_that_does_not_say_what_for_is_refused(user, turns, message):
    result = call(user, "propose_tracker_record",
                  {"category": "other", "amounts": [{"amount": 450, "unit": "rs"}]},
                  turns.next(), message)
    assert "what it was for" in result["error"]
    assert turns.drafts() == []


def test_a_repeat_after_a_correction_makes_nothing_new(user, turns):
    message = "Ran 5 km and spent 300 on coffee"
    run = {"category": "workout", "amounts": [{"amount": 5, "unit": "km"}], "note": "run"}
    first = turns.next()
    call(user, "propose_tracker_record", run, first, message)
    call(user, "propose_tracker_record", COFFEE, first, message)
    correction = turns.next()
    call(user, "correct_tracker_record",
         {"category": "food", "amounts": [{"amount": 350, "unit": "rs"}]},
         correction, "sorry, the coffee was 350")
    # The correction's turn left only the coffee pending; the run's card ended.
    again = turns.next()
    results = [call(user, "propose_tracker_record", args, again, message) for args in (run, COFFEE)]
    assert [r["status"] for r in results] == ["🔢 Record draft ready", "Already drafted"]
    assert sorted(amounts(d)[0] for d in turns.drafts()) == [("km", 500), ("npr", 35000)]


def test_two_like_records_repeated_match_two_items(user, turns):
    message = "spent 300 and 300 on coffee"
    first = turns.next()
    call(user, "propose_tracker_record", COFFEE, first, message)
    call(user, "propose_tracker_record", COFFEE, first, message)
    assert len(turns.drafts()) == 2  # two records in one message
    again = turns.next()
    ids = {call(user, "propose_tracker_record", COFFEE, again, message)["proposal_id"]
           for _ in range(2)}
    assert len(ids) == 2 and len(turns.drafts()) == 2


def test_a_second_specialist_repeating_a_record_makes_no_duplicate(user, turns):
    # The router split "Ran 5 km and spent 300 on coffee" into two hand-offs and the
    # first specialist drafted both records; the second drafts the coffee again.
    control = turns.next()
    message = "Ran 5 km and spent 300 on coffee"
    call(user, "propose_tracker_record",
         {"category": "workout", "amounts": [{"amount": 5, "unit": "km"}]}, control, message)
    first = call(user, "propose_tracker_record", COFFEE, control, message)
    again = call(user, "propose_tracker_record", COFFEE, control, message)
    assert again["status"] == "Already drafted" and again["proposal_id"] == first["proposal_id"]
    assert len(turns.drafts()) == 2


def test_a_correction_fixes_what_was_logged_last_not_an_older_draft(user, turns, monkeypatch):
    clock = [1_000_000]
    monkeypatch.setattr("backend.records.trackers.time.time", lambda: clock[0])
    monkeypatch.setattr("backend.llm.tracker_tools.time.time", lambda: clock[0])
    monkeypatch.setattr("backend.llm.proposals.time.time", lambda: clock[0])
    message = "spent 450 on lunch and 300 on coffee"
    control = turns.next()
    lunch = call(user, "propose_tracker_record",
                 {"category": "food", "note": "lunch", "amounts": [{"amount": 450, "unit": "rs"}]},
                 control, message)  # left unsaved
    clock[0] += 60
    coffee = call(user, "propose_tracker_record", COFFEE, control, message)
    turns.save(coffee["proposal_id"])
    clock[0] += 60
    correction = turns.next()
    call(user, "correct_tracker_record", {"amounts": [{"amount": 350, "unit": "rs"}]},
         correction, "sorry, it was 350")
    [edit] = turns.drafts()
    assert edit["action"] == "edit" and edit["note"] == "coffee"
    [untouched] = [p for p in correction.proposals if p["proposal_id"] == lunch["proposal_id"]]
    assert amounts(untouched["fields"]) == [("npr", 45000)]


def test_a_pending_draft_is_a_repeat_whatever_its_age(user, turns, monkeypatch):
    clock = [1_000_000]
    monkeypatch.setattr("backend.records.trackers.time.time", lambda: clock[0])
    monkeypatch.setattr("backend.llm.tracker_tools.time.time", lambda: clock[0])
    first = call(user, "propose_tracker_record", COFFEE, turns.next(), "spent 300 on coffee")
    clock[0] += 3600
    again = call(user, "propose_tracker_record", COFFEE, turns.next(), "spent 300 on coffee")
    assert again["status"] == "Already drafted" and again["proposal_id"] == first["proposal_id"]


def test_a_draft_needs_a_saved_chat(user):
    result = call(user, "propose_tracker_record", COFFEE, TurnControl(), "spent 300 on coffee")
    assert "saved chat" in result["error"]


def test_a_regenerated_reply_may_draft_again(user, turns):
    result = call(user, "propose_tracker_record", COFFEE, turns.next(allow_writes=False),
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


def call_with_history(user_id, args, control, user_message, history):
    return dispatch_tool_call(
        "propose_tracker_record", args, user_id, user_message=user_message,
        history=history, confirmation_token="t", control=control).response


ASKED = [
    {"role": "user", "content": "spent 300 on coffee this week"},
    {"role": "assistant", "content": "Which day was it? For example today, yesterday, "
                                     "sunday, last sunday or 2026-12-14."},
]


def test_vague_period_is_sent_back_to_ask_which_day(user, chat):
    result = call(user, "propose_tracker_record", COFFEE, TurnControl(conversation_id=chat),
                  "spent 300 on coffee this week")
    assert "Which day was it" in result["error"]


def test_a_day_alone_answers_the_question_with_the_earlier_amounts(user, chat):
    control = TurnControl(conversation_id=chat)
    result = call_with_history(user, {**COFFEE, "date": "last sunday"}, control,
                               "last sunday", ASKED)
    assert "error" not in result
    assert len(control.touched_proposals("tracker")) == 1


def test_a_day_alone_is_not_an_answer_unless_the_day_was_asked(user, chat):
    history = [ASKED[0], {"role": "assistant", "content": "Noted."}]
    result = call_with_history(user, COFFEE, TurnControl(conversation_id=chat),
                               "sunday", history)
    assert "error" in result


def test_a_day_alone_with_no_earlier_message_makes_nothing(user, chat):
    result = call_with_history(user, COFFEE, TurnControl(conversation_id=chat), "sunday",
                               [ASKED[1]])
    assert "error" in result


MOMO = {"category": "food", "note": "momo", "amounts": [{"amount": 500, "unit": "rs"}]}
NETFLIX = {"category": "entertainment", "note": "netflix",
           "amounts": [{"amount": 3, "unit": "rs"}]}
TWO = "500 on momo and 3 on netflix"


def two_records(user, turns, save=True):
    control = turns.next()
    call(user, "propose_tracker_record", MOMO, control, TWO)
    call(user, "propose_tracker_record", NETFLIX, control, TWO)
    if save:
        for draft in turns.drafts():
            turns.save(draft["proposal_id"])


def days(turns):
    return {d["note"]: d["event_date"] for d in turns.drafts()}


def test_a_correction_can_name_the_record_by_a_word_of_its_note(user, turns):
    two_records(user, turns)
    result = call(user, "correct_tracker_record", {"match": "netflix", "date": "2026-12-01"},
                  turns.next(), "the netflix was on 2026-12-01")
    assert "error" not in result
    assert days(turns) == {"netflix": "2026-12-01"}
    assert [d["action"] for d in turns.drafts()] == ["edit"]


def test_a_correction_can_change_every_record_of_the_message(user, turns):
    two_records(user, turns)
    result = call(user, "correct_tracker_record", {"all_from_message": True},
                  turns.next(), "both were on 2026-12-01")
    assert "error" not in result
    assert days(turns) == {"momo": "2026-12-01", "netflix": "2026-12-01"}


def test_a_pending_draft_can_also_be_named(user, turns):
    two_records(user, turns, save=False)
    control = turns.next()
    call(user, "correct_tracker_record", {"match": "momo"}, control,
         "the momo was on 2026-12-01")
    assert days(turns) == {"momo": "2026-12-01"}  # only the named draft was touched
    assert len(control.proposals) == 2 and len(control.touched_proposals()) == 1


def test_a_word_that_matches_no_record_asks(user, turns):
    two_records(user, turns)
    result = call(user, "correct_tracker_record", {"match": "uber"}, turns.next(),
                  "the uber was on 2026-12-01")
    assert "No record matched" in result["error"]
    assert turns.drafts() == []


def test_a_word_that_matches_two_records_asks(user, turns):
    control = turns.next()
    message = "10 on tea and 20 on tea snack"
    for note, amount in (("tea", 10), ("tea snack", 20)):
        call(user, "propose_tracker_record",
             {"category": "food", "note": note, "amounts": [{"amount": amount, "unit": "rs"}]},
             control, message)
    result = call(user, "correct_tracker_record", {"match": "tea"}, turns.next(),
                  "the tea was on 2026-12-01")
    assert "Several records match" in result["error"]


def test_amounts_cannot_change_for_all_records_at_once(user, turns):
    two_records(user, turns)
    result = call(user, "correct_tracker_record",
                  {"all_from_message": True, "amounts": [{"amount": 5, "unit": "rs"}]},
                  turns.next(), "both were 5")
    assert "error" in result and turns.drafts() == []


def q(text):
    return {"role": "assistant", "content": text}


def u(text):
    return {"role": "user", "content": text}


TAPE_CHAT = [
    u("i spent 100 rs last week"), q("Which day last week was it? For example sunday."),
    u("last week sunday"), q("What was the 100 rs for? Send the amount and what it was for."),
    u("for tape"), q("Which day was it? For example yesterday, sunday or 2026-12-13."),
]
TAPE = {"category": "other", "note": "tape", "amounts": [{"amount": 100, "unit": "rs"}]}


def test_three_answers_build_one_record(user, chat):
    from datetime import date

    control = TurnControl(conversation_id=chat)
    result = call_with_history(user, TAPE, control, "sunday", TAPE_CHAT)
    assert "error" not in result
    [proposal] = control.touched_proposals("tracker")
    day = date.fromisoformat(proposal["fields"]["event_date"])
    assert day.weekday() == 6 and day < date.today()


def test_answers_in_any_order_build_one_record(user, chat):
    history = [u("100 rs for tape"), q("Which day was it?")]
    control = TurnControl(conversation_id=chat)
    assert "error" not in call_with_history(user, TAPE, control, "last sunday", history)


def test_an_answer_with_its_own_amount_stands_alone(user, chat):
    from backend.llm import tracker_tools

    assert tracker_tools._with_earlier_answers("100 rs on tape", TAPE_CHAT) == "100 rs on tape"
    assert tracker_tools._with_earlier_answers("2026-12-13", TAPE_CHAT) != "2026-12-13"


def test_a_question_that_is_not_ours_ends_the_chain(user, chat):
    from backend.llm import tracker_tools

    history = [*TAPE_CHAT, u("thanks"), q("You're welcome.")]
    assert tracker_tools._with_earlier_answers("sunday", history) == "sunday"


def test_a_note_between_the_answers_ends_the_chain(user, chat):
    from backend.llm import tracker_tools

    history = [u("100 rs last week"), q("Which day was it?"), u("sunday"), q("Noted."),
               u("for tape"), q("Which day was it?")]
    assert tracker_tools._with_earlier_answers("sunday", history) == "for tape sunday"


def test_at_most_four_earlier_messages_are_joined(user, chat):
    from backend.llm import tracker_tools

    history = []
    for n in range(6):
        history += [u(f"part{n}"), q("Which day was it?")]
    joined = tracker_tools._with_earlier_answers("sunday", history)
    assert joined == "part2 part3 part4 part5 sunday"


def test_nothing_is_joined_without_a_question_or_an_answer(user, chat):
    from backend.llm import tracker_tools

    assert tracker_tools._with_earlier_answers("sunday", [u("x"), q("Noted.")]) == "sunday"
    assert tracker_tools._with_earlier_answers("sunday", []) == "sunday"
    assert tracker_tools._with_earlier_answers("", TAPE_CHAT) == ""
    assert tracker_tools._with_earlier_answers("sunday", [q("Which day was it?")]) == "sunday"


def test_a_correction_tells_the_model_what_changed(user, turns):
    two_records(user, turns)
    result = call(user, "correct_tracker_record", {"match": "netflix", "date": "2026-12-01"},
                  turns.next(), "the netflix was on 2026-12-01")
    [change] = result["changes"]
    assert change.startswith("netflix (entertainment): ")
    assert "day" in change and "1 December 2026" in change and "→" in change
    assert "Rs 3" not in change  # the amount did not change


def test_a_correction_of_amounts_names_the_old_and_new_amount(user, turns):
    call(user, "propose_tracker_record", COFFEE, turns.next(), "spent 300 on coffee")
    result = call(user, "correct_tracker_record", {"amounts": [{"amount": 350, "unit": "rs"}]},
                  turns.next(), "sorry, it was 350")
    assert result["changes"] == ["coffee (food): amount Rs 300 → Rs 350"]


def test_every_record_of_a_correction_lists_its_change(user, turns):
    two_records(user, turns)
    result = call(user, "correct_tracker_record", {"all_from_message": True},
                  turns.next(), "both were on 2026-12-01")
    names = [c.split(" (")[0] for d in result["drafts"] for c in d["changes"]]
    assert sorted(names) == ["momo", "netflix"]
