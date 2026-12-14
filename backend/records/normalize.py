"""Normalize: what the model filled in, read against the user's own words
and timezone, into the fields records saves (or a message the model reads)."""

from __future__ import annotations

from backend.records import books, dates, journal, store, trackers, units


def _day(fields: dict, timezone: str) -> str:
    if "date" in fields or not fields.get("event_date"):
        return dates.resolve(fields.get("date", ""), timezone).isoformat()
    return str(fields["event_date"])


def normalize(type_name: str, action: str, fields: dict, source_text: str,
              timezone: str) -> dict:
    if not isinstance(fields, dict):
        raise store.InvalidInput("The fields must be an object.")
    rest = {key: value for key, value in fields.items() if key != "date"}
    if type_name == "journal":
        return journal.validate_fields({**rest, "event_date": _day(fields, timezone)}, timezone)
    if type_name == "tracker":
        return trackers.validate({**rest, "event_date": _day(fields, timezone),
                                  "amounts": units.said(fields.get("amounts"), source_text)},
                                 timezone)
    if type_name == "book":
        books._on()
        day = (dates.resolve(fields.get("date", ""), timezone).isoformat()
               if "date" in fields or not fields.get("finished_on") else fields["finished_on"])
        return books.validate({**rest, "finished_on": day}, timezone)
    raise store.InvalidInput(f"Unknown record type: {type_name}.")
