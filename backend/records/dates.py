"""Date words for journal entries, tracker records and books, read in the
user's timezone ("today", "yesterday", "last <weekday>" or YYYY-MM-DD)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from backend.records import store

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
UNCLEAR = ("The date must be today, yesterday, 'last <weekday>' or YYYY-MM-DD. "
           "Ask the user which day if it is unclear.")


def _zone(timezone: str) -> ZoneInfo:
    try:
        return ZoneInfo(timezone or "UTC")
    except (KeyError, ValueError):
        return ZoneInfo("UTC")


def _now(zone: ZoneInfo) -> datetime:
    return datetime.now(zone)


def today(timezone: str) -> date:
    return _now(_zone(timezone)).date()


def resolve(text: str, timezone: str) -> date:
    """The day the words name in the user's timezone; never the future."""
    now = today(timezone)
    value = " ".join(str(text or "").lower().split())
    if value in ("", "today"):
        return now
    if value == "yesterday":
        return now - timedelta(days=1)
    weekday = value.removeprefix("last ")
    if value.startswith("last ") and weekday in _WEEKDAYS:
        return now - timedelta(days=(now.weekday() - _WEEKDAYS.index(weekday)) % 7 or 7)
    try:
        day = date.fromisoformat(value)
    except ValueError:
        raise store.InvalidInput(UNCLEAR) from None
    if day > now:
        raise store.InvalidInput("The date cannot be in the future.")
    return day
