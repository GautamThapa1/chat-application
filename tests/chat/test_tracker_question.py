"""Totals of tracker records are summed and written by code: the only model call
is the router's."""

from datetime import timedelta

import pytest

from backend.chat.grpc_test_support import make_user
from tests.proposal_testing import journal_entry, save, saved_record
from backend.chat import db, trackers
from backend.llm.journal_tools import today_for
from tests.chat.test_supervisor import Models, call, response, turn


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "tq.db"))
    monkeypatch.setenv("DATABASE_KEY", "tracker-question-key")
    db.init_db()
    return make_user("tq_user", "correct-horse")


def log(user_id, category, *amounts, days_ago=0, note=""):
    chat = db.create_conversation(user_id, "log")["id"]
    day = (today_for(user_id) - timedelta(days=days_ago)).isoformat()
    saved_record(user_id, chat, {
        "category": category, "event_date": day, "note": note,
        "amounts": [{"unit": unit, "amount_x100": x100} for unit, x100 in amounts]})


def ask(user_id, message, **query):
    models = Models(streams=[[response(call(
        "transfer_to_tracker_question", instruction=message, **query))]])
    reply, _ = turn(user_id, models, message)
    return reply, models


def test_a_total_is_summed_by_code_with_no_model_call(user):
    log(user, "food", ("npr", 45000), note="lunch")
    log(user, "food", ("npr", 80000), note="dinner")
    log(user, "transport", ("npr", 20000))

    reply, models = ask(user, "how much did I spend on food this week?",
                        period="this_week", category="food")

    assert reply.startswith("Food, this week: Rs 1,250 (2 records).")
    assert "lunch" in reply and "dinner" in reply
    assert len(models.stream_configs) == 1  # the router only


def test_mixed_units_are_totalled_separately(user):
    log(user, "food", ("npr", 30000))
    log(user, "workout", ("km", 500), ("min", 2800))

    reply, _ = ask(user, "what did I log this week?", period="this_week")

    assert reply.startswith("This week: 2 records.\n\n- Food: Rs 300 (1 record)\n"
                            "- Workout: 5 km and 28 min (1 record)\n")


def test_a_unit_question_counts_only_that_unit(user):
    log(user, "workout", ("km", 500), ("min", 2800))
    log(user, "workout", ("km", 300))

    reply, _ = ask(user, "how far did I run?", period="all", unit="km")

    assert reply.startswith("Workout, all time: 8 km (2 records).")  # "run" names workout


def test_older_records_are_outside_the_period(user):
    log(user, "food", ("npr", 10000), days_ago=40)

    reply, _ = ask(user, "food this week?", period="this_week", category="food")

    assert reply == "No records for food this week."


def test_records_are_listed_newest_first_and_at_most_ten(user):
    for day in range(12):
        log(user, "reading", ("pages", 1000), days_ago=day)

    reply, _ = ask(user, "pages this month?", period="all", category="reading")

    lines = [line for line in reply.splitlines() if line.startswith("- ")]
    assert len(lines) == 10
    assert lines[0].startswith(f"- {today_for(user).isoformat()}")
    assert "Showing the newest 10 of 12." in reply


def test_bad_dates_give_the_fixed_reply(user):
    reply, _ = ask(user, "spend between?", period="custom", start="2026-12-05", end="2026-12-01")
    assert reply == "I couldn't tell which dates you mean. Please give a period or dates."


def test_another_users_records_are_never_counted(user):
    other = make_user("tq_other", "correct-horse")
    log(other, "food", ("npr", 99900))

    reply, _ = ask(user, "food so far?", period="all", category="food")

    assert reply == "No records for food yet."


@pytest.mark.parametrize("query, reply", [
    ({"category": "coffee"}, "I can only total these categories: food, transport, shopping, "
                             "bills, health, entertainment, workout, reading, other."),
    ({"unit": "litres"}, "I can only total these units: npr, usd, km, min, pages, count."),
])
def test_an_unknown_category_or_unit_is_not_answered_with_everything(user, query, reply):
    log(user, "food", ("npr", 30000), note="coffee")
    answer, _ = ask(user, "how much on coffee?", period="this_week", **query)
    assert answer == reply


def test_a_unit_alias_from_the_router_is_understood(user):
    log(user, "food", ("npr", 30000))
    answer, _ = ask(user, "how many rupees this week?", period="this_week", unit="rupees")
    assert answer.startswith("This week: Rs 300 (1 record).")


# --- the category and unit come from the message when the router leaves them out

def test_a_reading_question_does_not_count_a_walk(user):
    # Seen live: "how much did i read?" answered with a 20 min walk.
    log(user, "workout", ("min", 2000), note="walking")
    reply, _ = ask(user, "how much did i read?", unit="min")
    assert reply == "No records for reading yet."


def test_a_spending_question_counts_only_money(user):
    log(user, "food", ("npr", 30000))
    log(user, "workout", ("km", 500))
    reply, _ = ask(user, "how much did I spend?")
    assert reply.startswith("All time: Rs 300 (1 record).")


def test_the_routers_category_wins_over_the_message(user):
    log(user, "workout", ("min", 2000))
    reply, _ = ask(user, "how much did i read?", category="workout")
    assert reply.startswith("Workout, all time: 20 min (1 record).")


def test_a_unit_the_message_never_mentions_is_ignored(user):
    log(user, "food", ("npr", 30000))
    log(user, "workout", ("km", 500))
    reply, _ = ask(user, "what did I log this week?", period="this_week", unit="km")
    assert reply.startswith("This week: 2 records.\n\n- Food: Rs 300 (1 record)\n"
                            "- Workout: 5 km (1 record)\n")


def test_a_message_naming_two_categories_picks_neither(user):
    log(user, "workout", ("km", 300))
    log(user, "reading", ("pages", 1000))
    reply, _ = ask(user, "how much did I read and walk?")
    assert "2 records" in reply



# --- an overview of every category is grouped by category

def test_an_overview_is_grouped_by_category_and_totals_money_once(user):
    # Seen live: "show my trackers" said "110 and 20 km and 20 min".
    log(user, "workout", ("min", 2000), note="walking")
    log(user, "workout", ("km", 1000), note="walking")
    log(user, "shopping", ("npr", 10000), days_ago=1)
    log(user, "food", ("npr", 1000), days_ago=1, note="lunch")
    log(user, "workout", ("km", 1000), days_ago=2, note="ran")

    reply, _ = ask(user, "show my trackers")

    assert reply.startswith(
        "All time: 5 records.\n\n"
        "- Food: Rs 10 (1 record)\n"
        "- Shopping: Rs 100 (1 record)\n"
        "- Workout: 20 km and 20 min (3 records)\n\n"
        "Total spent: Rs 110\n\n"
        "- ")
    assert reply.count("\n- 20") == 5  # every record is still listed


def test_money_in_one_category_gets_no_separate_total(user):
    log(user, "food", ("npr", 1000))
    log(user, "workout", ("km", 500))
    reply, _ = ask(user, "show my trackers")
    assert "Total spent" not in reply and "- Food: Rs 10 (1 record)" in reply


def test_rupees_and_dollars_are_totalled_separately(user):
    log(user, "food", ("npr", 45000), note="lunch")
    log(user, "food", ("usd", 500), note="pizza")
    reply, _ = ask(user, "what did I spend on food this week?", period="this_week",
                   category="food")
    assert reply.startswith("Food, this week: Rs 450 and $5 (2 records).")


def test_a_question_naming_dollars_counts_only_dollars(user):
    log(user, "food", ("npr", 45000))
    log(user, "food", ("usd", 500))
    reply, _ = ask(user, "how many dollars did I spend this week?", period="this_week",
                   unit="usd")
    assert reply.startswith("This week: $5 (1 record).")


def test_a_spending_question_counts_both_currencies_and_nothing_else(user):
    log(user, "food", ("npr", 45000))
    log(user, "transport", ("usd", 200))
    log(user, "workout", ("km", 500))
    reply, _ = ask(user, "how much did I spend this week?", period="this_week", unit="money")
    assert reply.startswith("This week: ") and "km" not in reply.split("\n")[0]
    assert "Rs 450" in reply and "$2" in reply


def test_the_overview_total_names_each_currency(user):
    log(user, "shopping", ("npr", 10000), days_ago=1)
    log(user, "food", ("npr", 1000), ("usd", 300), days_ago=1, note="lunch")
    reply, _ = ask(user, "show my trackers")
    assert "Total spent: Rs 110 and $3" in reply
