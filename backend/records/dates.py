"""Date words for journal entries, tracker records and books, read in the
user's timezone ("today", "yesterday", "last <weekday>" or YYYY-MM-DD)."""

from __future__ import annotations

import re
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


_DAY_WORDS = re.compile(
    r"\blast\s+week\s+(?:" + "|".join(_WEEKDAYS) + r")\b"
    r"|\b(?:(?:last|this|on)\s+)?(?:" + "|".join(_WEEKDAYS) + r")\b"
    r"|\btoday\b|\byesterday\b|\b\d{4}-\d{2}-\d{2}\b",
    re.IGNORECASE)


ASK_DAY = ("The message does not say which day. Ask the user: Which day was it? "
           "For example today, yesterday, sunday, last sunday or 2026-12-14. "
           "Make no call until they answer.")

# A stretch of time that is not one day: the record needs a day, so ask.
_VAGUE = re.compile(
    r"\b(?:this|last|past|previous)\s+(?:week|weekend|month)\b|\brecently\b"
    r"|\bthe other day\b|\bearlier\b|\b(?:few|couple of|several)\s+days\s+ago\b"
    r"|\blately\b", re.IGNORECASE)


def days_named(text: str, timezone: str) -> set[date]:
    """Every day the user's own words name (see in_message)."""
    days = set()
    for found in _DAY_WORDS.findall(str(text or "")):
        words = found.lower().split()
        if len(words) == 3:  # "last week sunday" is "last sunday"
            days.add(resolve(f"last {words[2]}", timezone))
        elif len(words) == 2 and words[0] == "last":
            days.add(resolve(found, timezone))
        elif words[-1] in _WEEKDAYS:
            now = today(timezone)
            days.add(now - timedelta(days=(now.weekday() - _WEEKDAYS.index(words[-1])) % 7))
        else:
            days.add(resolve(found, timezone))
    return days


def in_message(text: str, timezone: str) -> date | None:
    """The one day the user's own words name, or None if they name none or
    more than one (then the caller decides). A bare weekday ("on sunday",
    "this sunday") is the latest one up to today; "last <weekday>" is always
    in the past. Never the future: a future date raises InvalidInput."""
    days = days_named(text, timezone)
    return next(iter(days)) if len(days) == 1 else None


def needs_a_day(text: str, timezone: str) -> bool:
    """True if the message speaks of a stretch of time ("this week",
    "recently") and names no day at all."""
    return bool(_VAGUE.search(str(text or""))) and not days_named(text, timezone)
