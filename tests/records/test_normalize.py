"""Records owns the extraction rules: Normalize reads what the model filled in
against the user's own words and timezone (Task 5)."""

import json
from datetime import datetime, timezone
from decimal import Decimal

import grpc
import pytest

from backend.generated import records_pb2
from backend.records import dates, journal, normalize, store, trackers, types, units

ENTRY = {"title": "Hike", "content": "Went up the hill.", "category": "personal", "tags": []}
LUNCH = {"category": "food", "note": "lunch", "amounts": [{"amount": "450", "unit": "rs"}]}


@pytest.fixture
def at(monkeypatch):
    """at("2026-12-11T18:30Z") pins the clock records reads 'today' from."""
    def pin(iso):
        moment = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(timezone.utc)
        monkeypatch.setattr(dates, "_now", lambda zone: moment.astimezone(zone))
    return pin


def test_journal_date_words_are_read_in_the_users_timezone(at):
    at("2026-12-11T18:30Z")  # already 12 December 00:15 in Kathmandu
    fields = normalize.normalize("journal", "create", {**ENTRY, "date": "yesterday"},
                                 "", "Asia/Kathmandu")
    assert fields["event_date"] == "2026-12-11"
    utc = normalize.normalize("journal", "create", {**ENTRY, "date": "yesterday"}, "", "UTC")
    assert utc["event_date"] == "2026-12-10"


def test_last_weekday_and_blank_date(at):
    at("2026-12-11T12:00Z")  # a Friday
    assert normalize.normalize("journal", "create", {**ENTRY, "date": "last friday"},
                               "", "UTC")["event_date"] == "2026-12-04"
    assert normalize.normalize("journal", "create", ENTRY, "", "UTC")["event_date"] == "2026-12-11"


def test_future_dates_are_refused(at):
    at("2026-12-11T12:00Z")
    with pytest.raises(store.InvalidInput, match="future"):
        normalize.normalize("journal", "create", {**ENTRY, "date": "2026-12-12"}, "", "UTC")
    with pytest.raises(store.InvalidInput, match="future"):
        normalize.normalize("tracker", "create", {**LUNCH, "date": "2026-12-12"},
                            "450 on lunch", "UTC")


def test_unreadable_date_is_invalid_argument_for_the_model(at):
    at("2026-12-11T12:00Z")
    with pytest.raises(store.InvalidInput, match="Ask the user which day"):
        normalize.normalize("journal", "create", {**ENTRY, "date": "soonish"}, "", "UTC")


def test_tracker_amount_not_in_text_is_refused(at):
    at("2026-12-11T12:00Z")
    with pytest.raises(store.InvalidInput, match="not in the user's message"):
        normalize.normalize("tracker", "create", LUNCH, "lunch was pricey", "UTC")


def test_tracker_units_and_amounts_become_exact_hundredths(at):
    at("2026-12-11T12:00Z")
    fields = normalize.normalize("tracker", "create", {
        "category": "Workout", "note": "run", "date": "today",
        "amounts": [{"amount": 1.5, "unit": "hours"}, {"amount": "5", "unit": "km"}]},
        "ran 5 km in 1.5 hours", "UTC")
    assert fields == {"category": "workout", "event_date": "2026-12-11", "note": "run",
                      "amounts": [{"unit": "km", "amount_x100": 500},
                                  {"unit": "min", "amount_x100": 9000}]}


def test_tracker_amounts_already_in_hundredths_are_kept(at):
    at("2026-12-11T12:00Z")
    saved = {"category": "food", "event_date": "2026-12-10", "note": "lunch",
             "amounts": [{"unit": "money", "amount_x100": 45000}]}
    assert normalize.normalize("tracker", "edit", saved, "", "UTC") == saved


def test_create_with_unnormalised_fields_is_refused(records_db):
    with pytest.raises(store.InvalidInput, match="normalised"):
        journal.create(7, {**ENTRY, "title": "  Hike  ", "event_date": "2026-12-01"}, "k1")
    with pytest.raises(store.InvalidInput, match="normalised"):
        trackers.create(7, {"category": "Food", "event_date": "2026-12-01", "note": "lunch",
                            "amounts": [{"unit": "money", "amount_x100": 45000}]}, "k2")
    assert journal.create(7, {**ENTRY, "event_date": "2026-12-01"}, "k3")["title"] == "Hike"


def test_normalize_over_grpc(run_records, at):
    at("2026-12-11T12:00Z")

    async def scenario(stub, meta):
        ok = await stub.Normalize(records_pb2.NormalizeRequest(
            type="tracker", action="create", fields_json=json.dumps(LUNCH),
            source_text="450 on lunch"), metadata=meta(7, "UTC"))
        assert json.loads(ok.fields_json)["amounts"] == [{"unit": "money", "amount_x100": 45000}]
        with pytest.raises(grpc.aio.AioRpcError) as refused:
            await stub.Normalize(records_pb2.NormalizeRequest(
                type="tracker", action="create", fields_json=json.dumps(LUNCH),
                source_text="lunch"), metadata=meta(7, "UTC"))
        assert refused.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "not in the user's message" in refused.value.details()

    run_records(scenario)


def test_record_tools_come_from_list_record_types(monkeypatch):
    """The library's proposal tools take their parameters from the schema
    records publishes, so the two cannot drift apart."""
    from backend.llm.schemas import DECLARATIONS_BY_NAME, google_schema_to_json_schema

    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "1")
    published = {t["name"]: t for t in types.describe()}
    for name in ("journal", "tracker", "book"):
        for tool in published[name]["tool_declarations"]:
            ours = google_schema_to_json_schema(DECLARATIONS_BY_NAME[tool["name"]].parameters)
            assert ours == tool["parameters"], tool["name"]
            assert DECLARATIONS_BY_NAME[tool["name"]].description == tool["description"]
        assert published[name]["prompt_section"]


@pytest.mark.parametrize("text, expected", [
    ("", "2026-12-04"), ("today", "2026-12-04"), ("Yesterday", "2026-12-03"),
    ("last friday", "2026-11-27"), ("last thursday", "2026-12-03"),
    ("2026-11-02", "2026-11-02"),
])
def test_event_dates(at, text, expected):
    at("2026-12-04T12:00Z")  # a Friday
    assert dates.resolve(text, "UTC").isoformat() == expected


@pytest.mark.parametrize("text", ["2026-12-05", "a while ago", "tomorrow"])
def test_future_or_vague_dates_are_refused(at, text):
    at("2026-12-04T12:00Z")
    with pytest.raises(store.InvalidInput):
        dates.resolve(text, "UTC")


def test_aliases_map_to_units_with_their_factor():
    assert units.unit("Rupees") == ("money", Decimal(1))
    assert units.unit("hours") == ("min", Decimal(60))
    assert units.unit("m") == ("km", Decimal("0.001"))
    with pytest.raises(store.InvalidInput):
        units.unit("parsecs")


def test_amounts_are_exact_hundredths():
    assert units.to_x100("12.50") == 1250
    assert units.to_x100(5) == 500
    for bad in ("0", "-3", "1.234", "1000000001", "lots"):
        with pytest.raises(store.InvalidInput):
            units.to_x100(bad)


def test_numbers_in_reads_digits_with_commas():
    assert units.numbers_in("Spent 1,250.50 and 300") == {Decimal("1250.50"), Decimal("300")}
    assert units.numbers_in("Ran 5km in 28min") == {Decimal("5"), Decimal("28")}


def test_records_and_the_library_read_units_and_categories_alike():
    """records/units.py and records/trackers.py copy the library's tables
    (the layout forbids sharing); they must stay equal."""
    from backend.llm import tracker_units

    assert units.ALIASES == tracker_units.ALIASES
    assert trackers.UNITS == tracker_units.UNITS
    assert trackers.CATEGORIES == tracker_units.CATEGORIES
    assert trackers.MAX_AMOUNTS == tracker_units.MAX_AMOUNTS
    assert trackers.MAX_NOTE_CHARS == tracker_units.MAX_NOTE_CHARS


@pytest.mark.parametrize("fields", [
    {"title": " Hike ", "content": " Up ", "event_date": "2026-12-01", "category": "personal",
     "tags": ["Hills", "hills", " x ", ""]},
    {"title": "T", "content": "C", "event_date": "2026-12-01", "category": "work", "tags": None},
])
def test_web_app_cleans_journal_card_edits_as_records_does(fields):
    """The web app cleans a card's edits before the save; records refuses fields
    it would clean differently, so the two cleaners must agree."""
    from backend.orchestrator import record_logic

    assert record_logic.validate_journal(fields) == journal.validate_fields(fields)


@pytest.mark.parametrize("fields", [
    {"category": " Food ", "event_date": "2026-12-01", "note": "  hot   lunch ",
     "amounts": [{"unit": "min", "amount_x100": 100}, {"unit": "money", "amount_x100": 5}]},
])
def test_web_app_cleans_tracker_card_edits_as_records_does(fields):
    from backend.orchestrator import record_logic

    assert record_logic.validate_tracker(fields) == trackers.validate(fields)
