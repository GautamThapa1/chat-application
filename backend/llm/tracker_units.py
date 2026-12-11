"""Units, categories and exact amounts for tracker records.

Pure functions, except that money reads its label from TRACKER_CURRENCY.
"""

import os
import re
from collections import Counter
from decimal import Decimal, InvalidOperation

from backend.llm import ports

UNITS = ("money", "km", "min", "pages", "count")
CATEGORIES = (
    "food", "transport", "shopping", "bills", "health", "entertainment",
    "workout", "reading", "other",
)
MAX_AMOUNTS = 3
MAX_AMOUNT = Decimal(1_000_000_000)
MAX_NOTE_CHARS = 200

# What the user may write -> (canonical unit, factor to that unit).
ALIASES = {
    **{name: ("money", Decimal(1)) for name in (
        "money", "rs", "rs.", "rupee", "rupees", "npr", "inr", "$", "usd", "dollar",
        "dollars", "currency")},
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
_SUFFIX = {"km": " km", "min": " min", "pages": " pages", "count": " times"}


def normalize_unit(text: str) -> tuple[str, Decimal]:
    """The canonical unit and the factor that converts an amount into it."""
    found = ALIASES.get(" ".join(str(text or "").lower().split()))
    if found is None:
        raise ports.InvalidInput(f"Unit must be one of: {', '.join(UNITS)}.")
    return found


def to_x100(amount) -> int:
    """An amount as exact hundredths: 0 < amount <= 1e9, at most 2 decimals."""
    try:
        value = Decimal(str(amount))
    except (InvalidOperation, ValueError):
        raise ports.InvalidInput("An amount must be a number.") from None
    if not value.is_finite() or not 0 < value <= MAX_AMOUNT:
        raise ports.InvalidInput("An amount must be more than 0 and at most 1,000,000,000.")
    hundredths = value * 100
    if hundredths != hundredths.to_integral_value():
        raise ports.InvalidInput("An amount can have at most 2 decimal places.")
    return int(hundredths)


DEFAULT_CURRENCY = "Rs"


def format_amount(x100: int, unit: str) -> str:
    """How an amount is shown: "Rs 1,250", "23.5 km", "140 min", "3 times".

    Records store "money" without a currency, so money gets one label from
    TRACKER_CURRENCY (default "Rs"; empty shows the bare number).
    """
    value = Decimal(x100) / 100
    text = f"{value:,.2f}".rstrip("0").rstrip(".")
    if unit == "money":
        label = os.getenv("TRACKER_CURRENCY", DEFAULT_CURRENCY).strip()
        return f"{label} {text}" if label else text
    return text + _SUFFIX.get(unit, "")


def number_counts(text: str) -> Counter:
    """How many times the text writes each number in digits ("1,250.50" -> 1250.50)."""
    return Counter(Decimal(match.replace(",", "")) for match in _NUMBER.findall(text or ""))


def numbers_in(text: str) -> set[Decimal]:
    """Every number the text writes in digits."""
    return set(number_counts(text))
