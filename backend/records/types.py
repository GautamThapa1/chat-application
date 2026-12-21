"""The record types records offers: for each, the tools the LLM fills in
(JSON Schema, published by ListRecordTypes) and a short prompt section.
The library's declarations are checked against these by a test
(tests/records/test_normalize.py), so the two cannot drift apart."""

from __future__ import annotations

import os

BASE_TYPES = ("journal", "tracker")
_DATE = {"type": "string",
         "description": "today, yesterday, 'last <weekday>' or YYYY-MM-DD. Omit for today."}
_JOURNAL_FIELDS = {
    "title": {"type": "string", "description": "A short title."},
    "content": {"type": "string", "description": "What happened, in the user's words."},
    "date": _DATE,
    "category": {"type": "string", "description": "work or personal."},
    "tags": {"type": "array", "description": "Up to 5 short tags.",
             "items": {"type": "string"}},
}
_TRACKER_FIELDS = {
    "category": {"type": "string", "description": (
        "food, transport, shopping, bills, health, entertainment, workout, reading "
        "or other.")},
    "amounts": {
        "type": "array",
        "description": "Each number the user wrote, with its unit (1 to 3, units differ).",
        "items": {"type": "object", "properties": {
            "amount": {"type": "number", "description": "Exactly as the user wrote it."},
            "unit": {"type": "string", "description": (
                "The user's unit: npr (Rs) or usd ($) for money, km, m, min, hours, pages, times...")},
        }, "required": ["amount", "unit"]},
    },
    "date": _DATE,
    "note": {"type": "string", "description": "A word or two the user used, e.g. lunch."},
}


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    parameters = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return {"name": name, "description": description, "parameters": parameters}


_TRACKER_TARGET_FIELDS = {
    "match": {"type": "string", "description": (
        "A word of the note of the one record to change (\"netflix\"), when the "
        "user names which one.")},
    "all_from_message": {"type": "boolean", "description": (
        "True to change every record the last message made (\"both\", \"all of "
        "them\"). Not with amounts.")},
}


TYPES = {
    "journal": {
        "prompt_section": "Journal entries: something that happened to the user, "
                          "with a title, what happened, a day, work or personal, and tags.",
        "tool_declarations": [
            _tool("propose_journal_entry",
                  "Draft a journal entry about something that happened to the user. "
                  "Nothing is saved until the user confirms the draft.",
                  _JOURNAL_FIELDS, ["title", "content", "category"]),
            _tool("update_journal_entry",
                  "Draft a change to a journal entry. It applies only after the user "
                  "confirms. Use list_journal_entries first to find the ID.",
                  {"entry_id": {"type": "integer",
                                "description": "The journal entry's numeric ID.",
                                "minimum": 1.0}, **_JOURNAL_FIELDS}, ["entry_id"]),
        ],
    },
    "tracker": {
        "prompt_section": "Tracker records: amounts the user wrote in digits, with a unit "
                          "(npr, usd, km, min, pages, count), a category and a day.",
        "tool_declarations": [
            _tool("propose_tracker_record",
                  "Draft one record of something measured (money spent, distance, time, "
                  "pages, counts). It is saved only after the user confirms its card.",
                  _TRACKER_FIELDS, ["category", "amounts"]),
            _tool("correct_tracker_record",
                  "Correct the record the user just logged in this chat (\"sorry, it was "
                  "350\"). Give only what changes; category only picks which record.",
                  {**_TRACKER_FIELDS, **_TRACKER_TARGET_FIELDS}, []),
        ],
    },
    "book": {
        "prompt_section": "Books read: a book the user finished, with its title, author, "
                          "the day they finished it and an optional rating from 1 to 5.",
        "tool_declarations": [
            _tool("propose_book_record",
                  "Draft a record of a book the user finished reading. It is saved only "
                  "after the user confirms its card.",
                  {"title": {"type": "string", "description": "The book's title."},
                   "author": {"type": "string",
                              "description": "The author, if the user named one."},
                   "date": {"type": "string", "description": (
                       "When they finished it: today, yesterday, 'last <weekday>' or "
                       "YYYY-MM-DD. Omit for today.")},
                   "rating": {"type": "integer",
                              "description": "1 to 5, only if the user gave one."}},
                  ["title"]),
        ],
    },
}


def books_enabled() -> bool:
    return os.getenv("RECORDS_BOOKS_ENABLED", "0").strip().lower() in {"1", "true", "yes"}


def enabled_types() -> list[str]:
    return [name for name in TYPES if name in BASE_TYPES or books_enabled()]


def describe() -> list[dict]:
    return [{"name": name, **TYPES[name]} for name in enabled_types()]
