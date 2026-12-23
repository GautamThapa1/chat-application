"""What a failed Gemini call was, in words safe to log: never its message,
which can quote the request."""

from __future__ import annotations

from google.genai import errors


def limit(exc: BaseException) -> str:
    """Which limit a 429 names: "day", "minute" or "unknown"; "" for other errors."""
    if not isinstance(exc, errors.APIError) or exc.code != 429:
        return ""
    named = str(exc.details)  # quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier
    return "day" if "PerDay" in named else "minute" if "PerMinute" in named else "unknown"


def describe(exc: BaseException) -> str:
    """Its type, and Gemini's code and limit if it has them."""
    code = f" code={exc.code}" if isinstance(exc, errors.APIError) else ""
    return f"{type(exc).__name__}{code}" + (f" limit={limit(exc)}" if limit(exc) else "")
