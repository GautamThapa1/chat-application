"""``backend.llm.ports.RecordsPort`` for chat: journal entries and tracker
records through the records service (records_client). Importing it registers
the adapter as the library's records access.
"""

from __future__ import annotations

from datetime import date

from backend.chat import journal, record_proposals, trackers
from backend.chat.records_client import client
from backend.llm import ports


class RecordsAdapter:
    def normalize(self, user_id: int, type_name: str, action: str, fields: dict,
                  source_text: str = "") -> dict:
        return client().normalize(user_id, type_name, action, fields, source_text)

    # Journal
    def journal_validate_fields(self, raw: dict) -> dict:
        return journal.validate_fields(raw)

    def journal_matching_ids(self, user_id: int, start: date | None, end: date | None,
                             category: str = "", topic: str = "",
                             query_vector: list[float] | None = None,
                             model: str = "") -> list[int]:
        return client().journal_search(user_id, start, end, category, topic, query_vector,
                                       model)

    def journal_get_entries(self, user_id: int, ids: list[int]) -> list[dict]:
        return client().journal_get(user_id, ids)

    def journal_get_entry(self, user_id: int, entry_id: int) -> dict | None:
        return journal.get_entry(user_id, entry_id)

    def journal_entry_version(self, entry: dict) -> str:
        return entry.get("version") or journal.entry_version(entry)

    def apply_record_proposal(self, user_id: int, conversation_id: int, proposal: dict,
                              edits: dict | None) -> dict:
        return record_proposals.apply(user_id, conversation_id, proposal, edits)

    # Books
    def books_enabled(self, user_id: int) -> bool:
        return client().books_enabled(user_id)

    def book_list(self, user_id: int, start: date | None, end: date | None) -> list[dict]:
        return client().book_list(user_id, start, end)[0]

    # Trackers
    def tracker_get_record(self, user_id: int, record_id: int) -> dict | None:
        return client().tracker_get(user_id, record_id)

    def tracker_version(self, record: dict) -> str:
        return trackers.version_of(record)

    def tracker_totals(self, user_id: int, start: date | None, end: date | None,
                       category: str = "", unit: str = "") -> dict:
        return client().tracker_totals(user_id, start, end, category, unit)

    def tracker_records_from_message(self, user_id: int, conversation_id: int,
                                     source_hash: str, since: int) -> list[dict]:
        return client().tracker_recent(user_id, conversation_id, source_hash, since)

    def tracker_newest_record_from(self, user_id: int, conversation_id: int) -> dict | None:
        return client().tracker_newest(user_id, conversation_id)

    def tracker_list_records(self, user_id: int, start: date | None = None,
                             end: date | None = None, category: str = "") -> list[dict]:
        hidden = ("source_hash", "version", "conversation_id")
        return [{k: v for k, v in record.items() if k not in hidden}
                for record in client().tracker_list(user_id, start, end, category)[0]]


ports.set_default_records(RecordsAdapter())
