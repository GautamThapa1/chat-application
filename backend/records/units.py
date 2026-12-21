"""Tracker units as the user writes them, and the amounts they wrote.

The aliases are kept in step with backend/llm/tracker_units.py (the library
uses them to tell filler words from what a record was for).
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from backend.records import store
from backend.records.trackers import MAX_AMOUNT_X100, UNITS

ALIASES = {
    **{name: ("npr", Decimal(1)) for name in ("npr", "rs", "rs.", "rupee", "rupees")},
    **{name: ("usd", Decimal(1)) for name in ("usd", "$", "dollar", "dollars")},
    **{name: ("km", Decimal(1)) for name in (
        "km", "kms", "kilometer", "kilometers", "kilometre", "kilometres")},
    **{name: ("km", Decimal("0.001")) for name in (
        "m", "meter", "meters", "metre", "metres")},
    **{name: ("min", Decimal(1)) for name in ("min", "mins", "minute", "minutes")},
    **{name: ("min", Decimal(60)) for name in ("h", "hr", "hrs", "hour", "hours")},
    **{name: ("pages", Decimal(1)) for name in ("page", "pages")},
    **{name: ("count", Decimal(1)) for name in (
        "count", "time", "times", "rep", "reps", "session", "sessions")},
}
_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def numbers_in(text: str) -> set[Decimal]:
    """Every number the text writes in digits ("1,250.50" -> 1250.50)."""
    return {Decimal(match.replace(",", "")) for match in _NUMBER.findall(text or "")}


CURRENCIES_ONLY = ('Only npr and usd amounts can be logged. Ask the user for the amount like '
                   '"100 npr" or "5 usd".')
# Money in any other currency, or with no currency named: refused, not guessed.
OTHER_MONEY = {
    "inr", "eur", "euro", "euros", "gbp", "pound", "pounds", "jpy", "yen", "aud", "cad", "cny",
    "yuan", "chf", "money", "currency", "cash", "\u20b9", "\u20ac", "\u00a3", "\u00a5"}


def unit(text: str) -> tuple[str, Decimal]:
    name = " ".join(str(text or "").lower().split())
    found = ALIASES.get(name)
    if found is None:
        if name in OTHER_MONEY:
            raise store.InvalidInput(CURRENCIES_ONLY)
        raise store.InvalidInput(f"Unit must be one of: {', '.join(UNITS)}.")
    return found


def to_x100(amount) -> int:
    try:
        value = Decimal(str(amount))
    except (InvalidOperation, ValueError):
        raise store.InvalidInput("An amount must be a number.") from None
    hundredths = value * 100 if value.is_finite() else Decimal(0)
    if not 0 < hundredths <= MAX_AMOUNT_X100:
        raise store.InvalidInput("An amount must be more than 0 and at most 1,000,000,000.")
    if hundredths != hundredths.to_integral_value():
        raise store.InvalidInput("An amount can have at most 2 decimal places.")
    return int(hundredths)


def said(items, source_text: str) -> list[dict]:
    """[{"amount", "unit"}] as the user wrote them -> [{"unit", "amount_x100"}].
    Items already in hundredths (a saved record) are kept as they are."""
    if not isinstance(items, list) or not items:
        raise store.InvalidInput("Give at least one amount with its unit.")
    written, clean = numbers_in(source_text), []
    for item in items:
        if not isinstance(item, dict):
            raise store.InvalidInput("Each amount needs an amount and a unit.")
        if "amount" not in item:
            clean.append(item)
            continue
        try:
            value = Decimal(str(item.get("amount")))
        except (InvalidOperation, ValueError):
            raise store.InvalidInput("Each amount must be a number.") from None
        if value not in written:
            raise store.InvalidInput(
                f"Amount {item.get('amount')} is not in the user's message. Ask the user for it.")
        name, factor = unit(str(item.get("unit") or ""))
        clean.append({"unit": name, "amount_x100": to_x100(value * factor)})
    return clean
