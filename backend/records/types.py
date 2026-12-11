"""The record types the service offers (filled in by later tasks)."""

from __future__ import annotations

import os

BASE_TYPES = ("note", "memory", "task", "journal", "tracker")


def books_enabled() -> bool:
    return os.getenv("RECORDS_BOOKS_ENABLED", "0").strip().lower() in {"1", "true", "yes"}


def enabled_types() -> list[str]:
    return [*BASE_TYPES, *(["book"] if books_enabled() else [])]
