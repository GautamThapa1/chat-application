from datetime import date

import pytest

from backend.service import db
from backend.service.journal_dates import describe_range, period_range, resolve_event_date

TODAY = date(2026, 12, 4)  # a Friday


@pytest.mark.parametrize("period, expected", [
    ("today", (TODAY, TODAY)),
    ("yesterday", (date(2026, 12, 3),) * 2),
    ("this_week", (date(2026, 11, 30), TODAY)),
    ("last_week", (date(2026, 11, 23), date(2026, 11, 29))),
    ("this_month", (date(2026, 12, 1), TODAY)),
    ("last_month", (date(2026, 11, 1), date(2026, 11, 30))),
    ("this_year", (date(2026, 1, 1), TODAY)),
    ("all", (None, None)),
    ("", (None, None)),
])
def test_periods(period, expected):
    assert period_range(period, TODAY) == expected


def test_last_month_in_january_is_last_december():
    assert period_range("last_month", date(2027, 1, 10)) == (
        date(2026, 12, 1), date(2026, 12, 31))


def test_custom_period():
    assert period_range("custom", TODAY, "2026-11-05", "2026-11-10") == (
        date(2026, 11, 5), date(2026, 11, 10))


@pytest.mark.parametrize("args", [
    ("fortnight",), ("custom",), ("custom", "2026-11-10", "2026-11-05"),
    ("custom", "soon", "2026-11-05"),
])
def test_bad_periods(args):
    with pytest.raises(db.InvalidInput):
        period_range(args[0], TODAY, *args[1:])


@pytest.mark.parametrize("text, expected", [
    ("", TODAY), ("today", TODAY), ("Yesterday", date(2026, 12, 3)),
    ("last friday", date(2026, 11, 27)), ("last thursday", date(2026, 12, 3)),
    ("2026-11-02", date(2026, 11, 2)),
])
def test_event_dates(text, expected):
    assert resolve_event_date(text, TODAY) == expected


@pytest.mark.parametrize("text", ["2026-12-05", "a while ago", "tomorrow"])
def test_future_or_vague_dates_are_refused(text):
    with pytest.raises(db.InvalidInput):
        resolve_event_date(text, TODAY)


@pytest.mark.parametrize("start, end, expected", [
    (date(2026, 11, 1), date(2026, 11, 30), "1–30 November 2026"),
    (TODAY, TODAY, "4 December 2026"),
    (date(2026, 11, 30), TODAY, "30 November 2026 – 4 December 2026"),
    (None, None, "all dates"),
])
def test_describe_range(start, end, expected):
    assert describe_range(start, end) == expected
