"""Tracker records: units, exact amounts, drafts and totals summed by code."""

from datetime import date
from decimal import Decimal

import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import db, trackers
from backend.llm.tracker_units import normalize_unit, numbers_in, to_x100, format_amount

LUNCH = {"category": "food", "event_date": "2026-12-07", "note": "lunch",
         "amounts": [{"unit": "money", "amount_x100": 45000}]}


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "tr.db"))
    monkeypatch.setenv("DATABASE_KEY", "trackers-key")
    db.init_db()
    return make_user("tr_user", "correct-horse")


@pytest.fixture
def other_user(user):
    return make_user("tr_other", "correct-horse")


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "A")["id"]


def saved(user_id, conversation_id, source_hash="", **changes):
    draft = trackers.create_draft(user_id, conversation_id, "create", {**LUNCH, **changes},
                                  source_hash=source_hash)
    return trackers.confirm_draft(user_id, draft["draft_id"])


def test_aliases_map_to_units_with_their_factor():
    assert normalize_unit("Rupees") == ("money", Decimal(1))
    assert normalize_unit("hours") == ("min", Decimal(60))
    assert normalize_unit("m") == ("km", Decimal("0.001"))
    with pytest.raises(db.InvalidInput):
        normalize_unit("parsecs")


def test_amounts_are_exact_hundredths():
    assert to_x100("12.50") == 1250
    assert to_x100(5) == 500
    for bad in ("0", "-3", "1.234", "1000000001", "lots"):
        with pytest.raises(db.InvalidInput):
            to_x100(bad)


def test_numbers_in_reads_digits_with_commas():
    assert numbers_in("Spent 1,250.50 and 300") == {Decimal("1250.50"), Decimal("300")}
    assert numbers_in("Ran 5km in 28min") == {Decimal("5"), Decimal("28")}


def test_amounts_are_shown_in_their_unit(monkeypatch):
    monkeypatch.delenv("TRACKER_CURRENCY", raising=False)
    assert format_amount(125000, "money") == "Rs 1,250"  # the default label
    assert format_amount(2350, "km") == "23.5 km"
    assert format_amount(14000, "min") == "140 min"
    assert format_amount(300, "count") == "3 times"


def test_a_draft_saves_nothing_until_confirmed(user, chat):
    draft = trackers.create_draft(user, chat, "create", LUNCH)
    assert trackers.totals(user, None, None)["count"] == 0
    done = trackers.confirm_draft(user, draft["draft_id"])
    assert done["action"] == "create"
    assert trackers.totals(user, None, None)["by_unit"] == {"money": 45000}
    assert trackers.confirm_draft(user, draft["draft_id"]) is None  # once only


def test_one_record_holds_amounts_in_different_units(user, chat):
    run = {"category": "workout", "event_date": "2026-12-07", "note": "run",
           "amounts": [{"unit": "km", "amount_x100": 500}, {"unit": "min", "amount_x100": 2800}]}
    saved(user, chat, **run)
    assert trackers.totals(user, None, None) | {"records": []} == {
        "by_unit": {"km": 500, "min": 2800}, "count": 1, "records": [],
        "by_category": {"workout": {"count": 1, "by_unit": {"km": 500, "min": 2800}}}}
    with pytest.raises(db.InvalidInput):
        trackers.create_draft(user, chat, "create", {**run, "amounts": run["amounts"][:1] * 2})


def test_bad_fields_are_refused(user, chat):
    for change in ({"category": "snacks"}, {"amounts": []}, {"note": "x" * 201},
                   {"amounts": [{"unit": "parsec", "amount_x100": 1}]}):
        with pytest.raises(db.InvalidInput):
            trackers.create_draft(user, chat, "create", {**LUNCH, **change})


def test_totals_filter_by_period_category_and_user(user, other_user, chat):
    saved(user, chat, event_date="2026-11-30")
    saved(user, chat, event_date="2026-12-06", amounts=[{"unit": "money", "amount_x100": 80000}])
    saved(user, chat, event_date="2026-12-06", category="transport")
    other_chat = db.create_conversation(other_user, "B")["id"]
    saved(other_user, other_chat, event_date="2026-12-06")

    week = trackers.totals(user, date(2026, 12, 1), date(2026, 12, 7), "food")
    assert week["by_unit"] == {"money": 80000} and week["count"] == 1
    assert [r["category"] for r in week["records"]] == ["food"]
    assert trackers.totals(user, None, None, unit="money")["count"] == 3


def test_an_edit_draft_replaces_the_record_and_changes_nothing_before(user, chat):
    record = saved(user, chat)
    edit = trackers.create_draft(
        user, chat, "edit", {**LUNCH, "amounts": [{"unit": "money", "amount_x100": 35000}]},
        record_id=record["record_id"])
    [listed] = trackers.list_drafts(user, chat)
    assert listed["before"]["amounts"] == [{"unit": "money", "amount_x100": 45000}]
    assert trackers.totals(user, None, None)["by_unit"] == {"money": 45000}
    trackers.confirm_draft(user, edit["draft_id"])
    totals = trackers.totals(user, None, None)
    assert totals["by_unit"] == {"money": 35000} and totals["count"] == 1


def test_confirm_applies_card_edits(user, chat):
    draft = trackers.create_draft(user, chat, "create", LUNCH)
    trackers.confirm_draft(user, draft["draft_id"], {**LUNCH, "category": "entertainment"})
    assert trackers.totals(user, None, None, "entertainment")["count"] == 1


def test_card_edits_cannot_set_a_future_date(user, chat):
    draft = trackers.create_draft(user, chat, "create", LUNCH)
    with pytest.raises(db.InvalidInput, match="future"):
        trackers.confirm_draft(user, draft["draft_id"], {**LUNCH, "event_date": "2999-01-01"})


def test_another_users_draft_cannot_be_confirmed_or_dismissed(user, other_user, chat):
    draft = trackers.create_draft(user, chat, "create", LUNCH)
    assert trackers.confirm_draft(other_user, draft["draft_id"]) is None
    assert trackers.dismiss_draft(other_user, draft["draft_id"]) is False
    assert trackers.dismiss_draft(user, draft["draft_id"]) is True
    assert trackers.list_drafts(user, chat) == []


def test_deleting_the_chat_drops_its_drafts_but_keeps_records(user, chat):
    saved(user, chat)
    trackers.create_draft(user, chat, "create", LUNCH)
    assert db.delete_conversation(user, chat)
    assert trackers.totals(user, None, None)["count"] == 1
    conn = db.get_connection()
    try:
        assert conn.execute("SELECT COUNT(*) FROM tracker_drafts").fetchone()[0] == 0
    finally:
        conn.close()


def test_recent_finds_drafts_and_records_from_the_same_message(user, chat):
    saved(user, chat, source_hash="abc")
    trackers.create_draft(user, chat, "create", {**LUNCH, "category": "transport"},
                          source_hash="abc")
    found = trackers.recent_drafts_and_records(user, chat, "abc", since=0)
    assert sorted(item["kind"] for item in found) == ["draft", "record"]
    assert trackers.recent_drafts_and_records(user, chat, "other", since=0) == []


def test_the_currency_label_is_a_setting(monkeypatch):
    monkeypatch.setenv("TRACKER_CURRENCY", "$")
    assert format_amount(125050, "money") == "$ 1,250.5"
    monkeypatch.setenv("TRACKER_CURRENCY", "")
    assert format_amount(125000, "money") == "1,250"
    assert format_amount(2350, "km") == "23.5 km"
