"""Chat's data for the LLM library: ``backend.llm.ports.ChatData`` on chat's tables.

Each method calls the chat function it is named after, unchanged. Importing this
module registers an adapter as the library's default, for code that runs outside
a turn (the legacy ``run_turn`` and direct tool calls in tests); a turn passes its
own explicitly. It also registers chat's checkpoint provider (AGENT_CHECKPOINTS).
"""

from __future__ import annotations

from datetime import date
from typing import Any

from backend.chat import (
    checkpoint_store, clear_cards, db, journal, memory_store, text_items, trackers,
)
from backend.llm import ports


class ChatDataAdapter:
    # Notes
    def save_note_idempotent(self, user_id: int, title: str, content: str,
                             idempotency_key: str) -> dict:
        return db.save_note_idempotent(user_id, title, content, idempotency_key)

    def update_note_idempotent(self, user_id: int, note_id: int, title: str, content: str,
                               idempotency_key: str, expected: dict | None = None) -> dict:
        if expected is None:  # the call shape the tools used before this adapter
            return db.update_note_idempotent(user_id, note_id, title, content, idempotency_key)
        return db.update_note_idempotent(
            user_id, note_id, title, content, idempotency_key, expected=expected)

    def search_notes(self, user_id: int, keyword: str) -> list[dict]:
        return db.search_notes(user_id, keyword)

    def search_notes_hybrid(self, user_id: int, keyword: str, query_embedding: list[float],
                            model: str, limit: int = 20) -> list[dict]:
        return db.search_notes_hybrid(user_id, keyword, query_embedding, model, limit)

    def note_title(self, user_id: int, note_id: int) -> str | None:
        return text_items.title_of(text_items.NOTE, user_id, note_id)

    def note_save_request(self, user_id: int, title: str, content: str) -> tuple:
        return text_items.save_request(text_items.NOTE, user_id, title, content)

    # Memories
    def save_memory_idempotent(self, user_id: int, title: str, content: str,
                               idempotency_key: str) -> dict:
        return memory_store.save_memory_idempotent(user_id, title, content, idempotency_key)

    def update_memory_idempotent(self, user_id: int, memory_id: int, title: str, content: str,
                                 idempotency_key: str, expected: dict | None = None) -> dict:
        if expected is None:  # the call shape the tools used before this adapter
            return memory_store.update_memory_idempotent(user_id, memory_id, title, content, idempotency_key)
        return memory_store.update_memory_idempotent(
            user_id, memory_id, title, content, idempotency_key, expected=expected)

    def search_memories(self, user_id: int, keyword: str) -> list[dict]:
        return memory_store.search_memories(user_id, keyword)

    def search_memories_hybrid(self, user_id: int, keyword: str, query_embedding: list[float],
                               model: str, limit: int = 20) -> list[dict]:
        return memory_store.search_memories_hybrid(
            user_id, keyword, query_embedding, model, limit)

    def list_memories(self, user_id: int, limit: int = 20,
                      offset: int = 0) -> tuple[list[dict], int]:
        return memory_store.list_memories(user_id, limit, offset)

    def memory_title(self, user_id: int, memory_id: int) -> str | None:
        return text_items.title_of(text_items.MEMORY, user_id, memory_id)

    def memory_save_request(self, user_id: int, title: str, content: str) -> tuple:
        return text_items.save_request(text_items.MEMORY, user_id, title, content)

    # Tasks
    def create_task_idempotent(self, user_id: int, title: str, due_at_local: str,
                               idempotency_key: str) -> dict:
        return db.create_task_idempotent(user_id, title, due_at_local, idempotency_key)

    def create_task_request(self, user_id: int, title: str, due_at_local: str) -> tuple:
        return db.create_task_request(user_id, title, due_at_local)

    def update_task_deadline_idempotent(self, user_id: int, task_id: int, due_at_local: str,
                                        idempotency_key: str) -> dict:
        return db.update_task_deadline_idempotent(
            user_id, task_id, due_at_local, idempotency_key)

    def complete_task_idempotent(self, user_id: int, task_id: int,
                                 idempotency_key: str) -> dict:
        return db.complete_task_idempotent(user_id, task_id, idempotency_key)

    def get_tasks(self, user_id: int) -> list[dict]:
        return db.get_tasks(user_id)

    def task_title(self, user_id: int, task_id: int) -> str | None:
        return db.task_title(user_id, task_id)

    def open_task_title(self, user_id: int, task_id: int) -> str | None:
        return db.open_task_title(user_id, task_id)

    # Creates keyed on the turn
    def run_turn_create(self, user_id: int, key: str, operation: str, payload: dict,
                        execute: Any, claimed: set) -> tuple[str, dict, str]:
        return db.run_turn_create(user_id, key, operation, payload, execute, claimed)

    def turn_seed(self, user_id: int, conversation_id: int, anchor: int, prompt: str,
                  attachment_ids: list[str], mode: str) -> str:
        return db.turn_seed(user_id, conversation_id, anchor, prompt, attachment_ids, mode)

    # Web search quota, delete cards, the user
    def reserve_web_search(self, user_id: int, daily_limit: int, monthly_limit: int,
                           now: int | None = None, user_monthly_limit: int = 100) -> bool:
        return db.reserve_web_search(
            user_id, daily_limit, monthly_limit, now, user_monthly_limit)

    def clear_card_request(self, user_id: int, conversation_id: int, action: str,
                           scope: str = "", ttl_seconds: int = 600) -> None:
        return clear_cards.request(user_id, conversation_id, action, scope, ttl_seconds)

    def user_timezone(self, user_id: int) -> str:
        return db.get_user_timezone(user_id)

    # Journal
    def journal_load_question(self, user_id: int, conversation_id: int) -> dict | None:
        return journal.load_question(user_id, conversation_id)

    def journal_save_question(self, user_id: int, conversation_id: int, state: dict) -> None:
        return journal.save_question(user_id, conversation_id, state)

    def journal_validate_fields(self, raw: dict) -> dict:
        return journal.validate_fields(raw)

    def journal_matching_ids(self, user_id: int, start: date | None, end: date | None,
                             category: str = "", topic: str = "",
                             query_vector: list[float] | None = None,
                             model: str = "") -> list[int]:
        return journal.matching_ids(user_id, start, end, category, topic, query_vector, model)

    def journal_get_entries(self, user_id: int, ids: list[int]) -> list[dict]:
        return journal.get_entries(user_id, ids)

    def journal_get_entry(self, user_id: int, entry_id: int) -> dict | None:
        return journal.get_entry(user_id, entry_id)

    def journal_entry_version(self, entry: dict) -> str:
        return journal.entry_version(entry)

    def journal_list_drafts(self, user_id: int, conversation_id: int) -> list[dict]:
        return journal.list_drafts(user_id, conversation_id)

    def journal_dismiss_draft(self, user_id: int, draft_id: int) -> bool:
        return journal.dismiss_draft(user_id, draft_id)

    def journal_create_draft(self, user_id: int, conversation_id: int, action: str,
                             fields: dict, entry_id: int | None = None, base_version: str = "",
                             regenerating: bool = False, anchor: int = 0,
                             reusable: list[int] | None = None) -> dict:
        return journal.create_draft(
            user_id, conversation_id, action, fields, entry_id=entry_id,
            base_version=base_version, regenerating=regenerating, anchor=anchor,
            reusable=reusable)

    def journal_confirm_draft(self, user_id: int, draft_id: int,
                              edits: dict | None = None) -> dict | None:
        return journal.confirm_draft(user_id, draft_id, edits)

    # Trackers
    def tracker_create_draft(self, user_id: int, conversation_id: int, action: str,
                             fields: dict, record_id: int | None = None,
                             source_hash: str = "", anchor: int = 0) -> dict:
        return trackers.create_draft(
            user_id, conversation_id, action, fields, record_id=record_id,
            source_hash=source_hash, anchor=anchor)

    def tracker_validate(self, fields: dict) -> dict:
        return trackers.validate(fields)

    def tracker_list_drafts(self, user_id: int, conversation_id: int) -> list[dict]:
        return trackers.list_drafts(user_id, conversation_id)

    def tracker_update_draft(self, user_id: int, draft_id: int, fields: dict) -> dict | None:
        return trackers.update_draft(user_id, draft_id, fields)

    def tracker_totals(self, user_id: int, start: date | None, end: date | None,
                       category: str = "", unit: str = "") -> dict:
        return trackers.totals(user_id, start, end, category, unit)

    def tracker_recent_drafts_and_records(self, user_id: int, conversation_id: int,
                                          source_hash: str, since: int) -> list[dict]:
        return trackers.recent_drafts_and_records(user_id, conversation_id, source_hash, since)

    def tracker_newest_record_from(self, user_id: int, conversation_id: int) -> dict | None:
        return trackers.newest_record_from(user_id, conversation_id)

    def tracker_list_records(self, user_id: int, start: date | None = None,
                             end: date | None = None, category: str = "") -> list[dict]:
        return trackers.list_records(user_id, start, end, category)


ports.set_default(ChatDataAdapter())
ports.set_default_checkpoints(checkpoint_store.turn_checkpoint)
