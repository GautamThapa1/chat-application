"""Journal dates and periods, worked out by code from the user's today."""

from datetime import date, timedelta

from backend.llm import ports

PERIODS = (
    "today", "yesterday", "this_week", "last_week", "this_month", "last_month",
    "this_year", "all", "custom",
)
_WEEKDAYS = (
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
)


def resolve_event_date(text: str, today: date) -> date:
    """`""`, today, yesterday, `last <weekday>` or YYYY-MM-DD; never the future."""
    value = (text or "").strip().lower()
    if value in ("", "today"):
        return today
    if value == "yesterday":
        return today - timedelta(days=1)
    weekday = value.removeprefix("last ")
    if value.startswith("last ") and weekday in _WEEKDAYS:
        back = (today.weekday() - _WEEKDAYS.index(weekday)) % 7 or 7
        return today - timedelta(days=back)
    try:
        day = date.fromisoformat(value)
    except ValueError:
        raise ports.InvalidInput(
            "The date must be today, yesterday, 'last <weekday>' or YYYY-MM-DD. "
            "Ask the user which day if it is unclear."
        ) from None
    if day > today:
        raise ports.InvalidInput("A journal date cannot be in the future.")
    return day


def period_range(
    period: str, today: date, start: str = "", end: str = ""
) -> tuple[date | None, date | None]:
    """The first and last day of a period, inclusive; (None, None) for all."""
    monday = today - timedelta(days=today.weekday())
    month = today.replace(day=1)
    if period in ("", "all"):
        return None, None
    if period == "today":
        return today, today
    if period == "yesterday":
        return (today - timedelta(days=1),) * 2
    if period == "this_week":
        return monday, today
    if period == "last_week":
        return monday - timedelta(days=7), monday - timedelta(days=1)
    if period == "this_month":
        return month, today
    if period == "last_month":
        last = month - timedelta(days=1)
        return last.replace(day=1), last
    if period == "this_year":
        return today.replace(month=1, day=1), today
    if period == "custom":
        try:
            first, last = date.fromisoformat(start), date.fromisoformat(end)
        except (TypeError, ValueError):
            raise ports.InvalidInput("A custom period needs start and end dates.") from None
        if last < first:
            raise ports.InvalidInput("The period ends before it starts.")
        return first, last
    raise ports.InvalidInput(f"Unknown period: {period}.")


def format_day(value: date) -> str:
    return f"{value.day} {value:%B %Y}"


def describe_range(start: date | None, end: date | None) -> str:
    if start is None or end is None:
        return "all dates"
    if start == end:
        return format_day(start)
    if (start.year, start.month) == (end.year, end.month):
        return f"{start.day}–{format_day(end)}"
    return f"{format_day(start)} – {format_day(end)}"
