"""What the LLM library needs from the service that runs it.

The library has no database. Every read or write of user data goes through a
``ChatData`` object the host passes in: the runner takes it as ``data=`` and makes
it current for the turn (``use``), and library code reaches it with ``data()``.
A host may also register one default (``set_default``) for code that runs outside
a turn, such as the legacy ``run_turn`` and direct tool calls in tests.

Method names and arguments match the chat functions they stand for, so the host's
adapter is a thin mapping. The errors are defined here; the host raises (or
aliases) these same classes so both sides catch them.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from typing import Any, Iterator, Protocol, runtime_checkable

TURN_KEY_PREFIX = "turn:"


class InvalidInput(ValueError):
    """Bad input, with a message written for the user.

    Services show this message to the browser (and tools to the model). Any other
    ValueError may carry internal detail, so it is logged and replaced with a
    generic message.
    """


class IdempotencyConflict(InvalidInput):
    """A retry key was reused with different arguments."""


class RecordsUnavailable(Exception):
    """The store that saves records could not be reached; try again later."""


class DocumentsUnavailable(Exception):
    """The service that holds uploaded documents could not be reached."""


@runtime_checkable
class ChatData(Protocol):
    # Notes
    def save_note_idempotent(self, user_id: int, title: str, content: str,
                             idempotency_key: str) -> dict: ...
    def update_note_idempotent(self, user_id: int, note_id: int, title: str, content: str,
                               idempotency_key: str, expected: dict | None = None) -> dict: ...
    def search_notes(self, user_id: int, keyword: str) -> list[dict]: ...
    def search_notes_hybrid(self, user_id: int, keyword: str, query_embedding: list[float],
                            model: str, limit: int = 20) -> list[dict]: ...
    def note_title(self, user_id: int, note_id: int) -> str | None: ...
    def note_save_request(self, user_id: int, title: str, content: str) -> tuple: ...

    # Memories
    def save_memory_idempotent(self, user_id: int, title: str, content: str,
                               idempotency_key: str) -> dict: ...
    def update_memory_idempotent(self, user_id: int, memory_id: int, title: str, content: str,
                                 idempotency_key: str, expected: dict | None = None) -> dict: ...
    def search_memories(self, user_id: int, keyword: str) -> list[dict]: ...
    def search_memories_hybrid(self, user_id: int, keyword: str, query_embedding: list[float],
                               model: str, limit: int = 20) -> list[dict]: ...
    def list_memories(self, user_id: int, limit: int = 20,
                      offset: int = 0) -> tuple[list[dict], int]: ...
    def memory_title(self, user_id: int, memory_id: int) -> str | None: ...
    def memory_save_request(self, user_id: int, title: str, content: str) -> tuple: ...

    # Tasks
    def create_task_idempotent(self, user_id: int, title: str, due_at_local: str,
                               idempotency_key: str) -> dict: ...
    def create_task_request(self, user_id: int, title: str, due_at_local: str) -> tuple: ...
    def update_task_idempotent(self, user_id: int, task_id: int, title: str | None,
                               due_at_local: str | None, idempotency_key: str) -> dict: ...
    def complete_task_idempotent(self, user_id: int, task_id: int,
                                 idempotency_key: str) -> dict: ...
    def get_tasks(self, user_id: int) -> list[dict]: ...
    def task_title(self, user_id: int, task_id: int) -> str | None: ...
    def open_task_title(self, user_id: int, task_id: int) -> str | None: ...

    # Creates keyed on the turn
    def run_turn_create(self, user_id: int, key: str, operation: str, payload: dict,
                        execute: Any, claimed: set) -> tuple[str, dict, str]: ...
    def turn_seed(self, user_id: int, conversation_id: int, anchor: int, prompt: str,
                  attachment_ids: list[str], mode: str) -> str: ...

    # Web search quota, delete cards, the user
    def reserve_web_search(self, user_id: int, daily_limit: int, monthly_limit: int,
                           now: int | None = None, user_monthly_limit: int = 100,
                           credits: int = 1, extra: bool = False) -> bool: ...
    def clear_card_request(self, user_id: int, conversation_id: int, action: str,
                           scope: str = "", ttl_seconds: int = 600) -> None: ...
    def user_timezone(self, user_id: int) -> str: ...

    # Journal
    def journal_load_question(self, user_id: int, conversation_id: int) -> dict | None: ...
    def journal_save_question(self, user_id: int, conversation_id: int, state: dict) -> None: ...


@runtime_checkable
class RecordsPort(Protocol):
    """Journal entries and tracker records, which the records service holds."""

    # Records' extraction rules: date words in the user's timezone, amounts the
    # user wrote, units and categories. Raises InvalidInput (the model reads it).
    def normalize(self, user_id: int, type_name: str, action: str, fields: dict,
                  source_text: str = "") -> dict: ...

    def journal_validate_fields(self, raw: dict) -> dict: ...
    def journal_matching_ids(self, user_id: int, start: date | None, end: date | None,
                             category: str = "", topic: str = "",
                             query_vector: list[float] | None = None,
                             model: str = "") -> list[int]: ...
    def journal_get_entries(self, user_id: int, ids: list[int]) -> list[dict]: ...
    def journal_get_entry(self, user_id: int, entry_id: int) -> dict | None: ...
    def journal_entry_version(self, entry: dict) -> str: ...

    # Record proposals: apply one exactly once (its proposal_id is the key).
    # Raises InvalidInput (shown on the card) or RecordsUnavailable.
    def apply_record_proposal(self, user_id: int, conversation_id: int, proposal: dict,
                              edits: dict | None) -> dict: ...

    # Books (records decides whether they are on; off, book_list raises)
    def books_enabled(self, user_id: int) -> bool: ...
    def book_list(self, user_id: int, start: date | None, end: date | None) -> list[dict]: ...
    def book_get(self, user_id: int, book_id: int) -> dict | None: ...  # with version

    # Journal entries or books ("journal", "book") still saved from one message
    # of a chat (proposals.message_source): Regenerate offers no copy of them.
    def saved_from_message(self, user_id: int, type_name: str, conversation_id: int,
                           source_hash: str) -> list[int]: ...

    # News: shared public articles (no user_id on the rows; the call still names the user).
    def search_news(self, user_id: int, query: str, query_vector: list[float] | None,
                    model: str, days: int, limit: int = 10,
                    latest: bool = False) -> list[dict]: ...

    # Trackers
    def tracker_get_record(self, user_id: int, record_id: int) -> dict | None: ...
    def tracker_version(self, record: dict) -> str: ...
    def tracker_totals(self, user_id: int, start: date | None, end: date | None,
                       category: str = "", unit: str = "") -> dict: ...
    def tracker_records_from_message(self, user_id: int, conversation_id: int,
                                     source_hash: str, since: int) -> list[dict]: ...
    def tracker_newest_record_from(self, user_id: int, conversation_id: int) -> dict | None: ...
    def tracker_list_records(self, user_id: int, start: date | None = None,
                             end: date | None = None, category: str = "") -> list[dict]: ...


_records: RecordsPort | None = None


def set_default_records(records: RecordsPort | None) -> None:
    """The host's records access (None clears it)."""
    global _records
    _records = records


def records() -> RecordsPort:
    if _records is None:
        raise RuntimeError("No records access registered (ports.set_default_records).")
    return _records


@runtime_checkable
class DocumentsPort(Protocol):
    """The user's uploaded documents, read-only. Raises InvalidInput ("Document
    not found." too) or DocumentsUnavailable."""

    # {"passages": [{document_id, chunk_no, page, title, text}], "pending": n}
    def search_documents(self, user_id: int, query: str, document_id: int = 0,
                         limit: int = 6) -> dict: ...
    # {"title", "pages", "total_chunks", "passages"}, in order from `from_chunk`
    def read_document(self, user_id: int, document_id: int, from_chunk: int = 0,
                      max_chars: int = 12000) -> dict: ...
    def list_documents(self, user_id: int) -> list[dict]: ...  # document_id, title, pages, status
    def document_titles(self, user_id: int) -> list[str]: ...  # newest first; empty: none


_documents: DocumentsPort | None = None


def set_default_documents(documents: DocumentsPort | None) -> None:
    """The host's documents access (None: documents are switched off)."""
    global _documents
    _documents = documents


def documents() -> DocumentsPort | None:
    return _documents


_current: ContextVar[ChatData | None] = ContextVar("llm_chat_data", default=None)
_default: ChatData | None = None
_default_checkpoints = None


def set_default(data: ChatData | None) -> None:
    """The host's data for code that runs outside a turn (None clears it)."""
    global _default
    _default = data


@contextmanager
def use(data: ChatData | None) -> Iterator[None]:
    """Make `data` current for the code inside (and the threads it starts)."""
    token = _current.set(data)
    try:
        yield
    finally:
        _current.reset(token)


def set_default_checkpoints(provider) -> None:
    """The host's `provider(user_id, conversation_id) -> (checkpointer, thread_id)`
    for turns that pass none; (None, None) means the state is not saved."""
    global _default_checkpoints
    _default_checkpoints = provider


def default_checkpoints(user_id: int, conversation_id: int) -> tuple[Any, str | None]:
    if _default_checkpoints is None:
        return None, None
    return _default_checkpoints(user_id, conversation_id)


def data() -> ChatData:
    """The current turn's data, else the host's default."""
    found = _current.get() or _default
    if found is None:
        raise RuntimeError("No ChatData: the service running the LLM library must pass one.")
    return found


__all__ = [
    "ChatData", "IdempotencyConflict", "InvalidInput", "TURN_KEY_PREFIX",
    "data", "default_checkpoints", "set_default", "set_default_checkpoints", "use",
]
