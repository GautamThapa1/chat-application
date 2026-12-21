"""Tracker records in records: exact amounts, totals per unit, versions."""

from datetime import date

import grpc
import pytest

from backend.generated import records_pb2
from backend.records import store, trackers
from tests.records.conftest import code_of

LUNCH = {"category": "food", "event_date": "2026-12-07", "note": "lunch",
         "amounts": [{"unit": "npr", "amount_x100": 45000}]}
RUN = {"category": "workout", "event_date": "2026-12-07", "note": "run",
       "amounts": [{"unit": "km", "amount_x100": 500}, {"unit": "min", "amount_x100": 2800}]}
USER, OTHER = 7, 8


def add(user=USER, fields=None, **extra):
    add.n = getattr(add, "n", 0) + 1
    return trackers.create(user, fields or LUNCH, f"k{add.n}", **extra)


def test_one_record_holds_amounts_in_different_units(records_db):
    record = add(fields=RUN)
    assert record["amounts"] == RUN["amounts"]
    with pytest.raises(store.InvalidInput):
        trackers.validate({**RUN, "amounts": RUN["amounts"][:1] * 2})


@pytest.mark.parametrize("change", [
    {"category": "snacks"}, {"amounts": []}, {"note": "x" * 201},
    {"amounts": [{"unit": "parsec", "amount_x100": 1}]},
    {"amounts": [{"unit": "npr", "amount_x100": 1.5}]},
])
def test_bad_fields_are_refused(change):
    with pytest.raises(store.InvalidInput):
        trackers.validate({**LUNCH, **change})


def test_a_future_date_is_refused():
    with pytest.raises(store.InvalidInput, match="future"):
        trackers.validate({**LUNCH, "event_date": "2999-01-01"}, "UTC")


def test_totals_never_add_units_together(records_db):
    add(fields=RUN)
    add(fields={**RUN, "amounts": [{"unit": "km", "amount_x100": 300}]})
    add()
    found = trackers.totals(USER, None, None)
    assert found["by_unit"] == {"npr": 45000, "km": 800, "min": 2800}
    assert found["by_category"]["workout"] == {"count": 2, "by_unit": {"km": 800, "min": 2800}}
    assert trackers.totals(USER, None, None, unit="km")["by_unit"] == {"km": 800}


def test_totals_filter_by_period_category_and_user(records_db):
    add(fields={**LUNCH, "event_date": "2026-11-30"})
    add(fields={**LUNCH, "event_date": "2026-12-06",
                "amounts": [{"unit": "npr", "amount_x100": 80000}]})
    add(fields={**LUNCH, "event_date": "2026-12-06", "category": "transport"})
    add(user=OTHER)
    week = trackers.totals(USER, date(2026, 12, 1), date(2026, 12, 7), "food")
    assert week["by_unit"] == {"npr": 80000} and week["count"] == 1
    assert trackers.totals(USER, None, None, unit="money")["count"] == 3


def test_list_recent_and_newest(records_db):
    a = add(conversation_id=1, source_hash="abc")
    b = add(fields={**LUNCH, "event_date": "2026-12-08"}, conversation_id=1)
    assert [r["record_id"] for r in trackers.list_records(USER)[0]] == [b["record_id"],
                                                                       a["record_id"]]
    assert [r["record_id"] for r in trackers.recent(USER, 1, "abc", 0)] == [a["record_id"]]
    assert trackers.newest(USER, 1)["record_id"] == b["record_id"]
    assert trackers.newest(OTHER, 1) is None


def test_update_delete_and_clear(records_db):
    record = add()
    changed = trackers.update(USER, record["record_id"], RUN, record["version"], "u1")
    assert changed["amounts"] == RUN["amounts"]
    with pytest.raises(store.StaleVersion):
        trackers.delete(USER, record["record_id"], record["version"], "d1")
    trackers.delete(USER, record["record_id"], changed["version"], "d2")
    add()
    add(fields=RUN)
    assert trackers.clear(USER, "food", "c1") == {"deleted_count": 1, "category": "food"}
    assert trackers.totals(USER, None, None)["count"] == 1


def amount(unit, x100):
    return records_pb2.TrackerAmount(unit=unit, amount_x100=x100)


def test_rpcs_create_total_and_refuse_stale(run_records):
    async def scenario(stub, meta):
        fields = records_pb2.TrackerFields(category="workout", event_date="2026-12-07",
                                           amounts=[amount("km", 500), amount("min", 2800)])
        record = await stub.CreateTrackerRecord(records_pb2.CreateTrackerRecordRequest(
            fields=fields, key="c1", conversation_id=2, source_hash="h"), metadata=meta(USER))
        totals = await stub.TrackerTotals(records_pb2.TrackerTotalsRequest(),
                                          metadata=meta(USER))
        assert [(a.unit, a.amount_x100) for a in totals.by_unit] == [("km", 500), ("min", 2800)]
        recent = await stub.RecentTrackerRecords(records_pb2.RecentTrackerRecordsRequest(
            conversation_id=2, source_hash="h"), metadata=meta(USER))
        assert [r.record_id for r in recent.records] == [record.record_id]
        await stub.UpdateTrackerRecord(records_pb2.UpdateTrackerRecordRequest(
            record_id=record.record_id, version=record.version, key="u1",
            fields=records_pb2.TrackerFields(category="workout", event_date="2026-12-07",
                                             amounts=[amount("km", 600)])), metadata=meta(USER))
        assert await code_of(stub.DeleteTrackerRecord(records_pb2.DeleteRequest(
            id=record.record_id, version=record.version, key="d1"), metadata=meta(USER))) \
            == grpc.StatusCode.FAILED_PRECONDITION
        mine = await stub.ListTrackerRecords(records_pb2.ListTrackerRecordsRequest(),
                                             metadata=meta(OTHER))
        assert mine.total == 0
        assert await code_of(stub.ListTrackerRecords(records_pb2.ListTrackerRecordsRequest(
            start="soon"), metadata=meta(USER))) == grpc.StatusCode.INVALID_ARGUMENT
    run_records(scenario)


def test_npr_and_usd_totals_are_kept_apart(records_db):
    add()
    add(fields={**LUNCH, "amounts": [{"unit": "usd", "amount_x100": 500}]})
    found = trackers.totals(USER, None, None)
    assert found["by_unit"] == {"npr": 45000, "usd": 500}


def test_totals_for_money_cover_both_currencies_and_nothing_else(records_db):
    add()
    add(fields={**LUNCH, "amounts": [{"unit": "usd", "amount_x100": 500}]})
    add(fields=RUN)
    found = trackers.totals(USER, None, None, unit="money")
    assert found["by_unit"] == {"npr": 45000, "usd": 500}
    assert trackers.totals(USER, None, None, unit="usd")["by_unit"] == {"usd": 500}
