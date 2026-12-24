"""Synchronous Gemini chat generation and direct service-side tool dispatch."""

import hashlib
import json
import logging
import os
import re
import secrets
from collections.abc import Iterator
from contextlib import closing
import dataclasses
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from google.genai import types

from backend.llm.embeddings import QUERY_TASK_TYPE, embed_text, embedding_model
from backend.llm import book_tools, change_lines, document_tools, journal_tools, ports, tracker_tools, tracker_units
from backend.llm.turn_control import TurnControl

logger = logging.getLogger(__name__)

DEFAULT_MAX_INPUT_TOKENS = 24_000
MAX_INPUT_TOKENS_ENV = "GEMINI_MAX_INPUT_TOKENS"
MAX_TOOL_ROUNDS = 5
MAX_TOOL_CALLS_PER_ROUND = 8
# Limits on what one list or search result may add to the model's context.
MAX_LIST_ITEMS = 50
MAX_ITEM_CHARS = 2_000

def load_system_prompt(path: Path) -> str:
    """Read the system prompt; refuse to start without one."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(f"System prompt file could not be read: {path}") from exc
    if not text:
        raise RuntimeError(f"System prompt file is empty: {path}")
    return text


# Edit the prompt in this file. It is read once at startup.
SYSTEM_INSTRUCTION = load_system_prompt(
    Path(__file__).parent / "prompts" / "system_prompt.txt"
)

MAX_BULK_TASKS = 50
def _schema(
    schema_type: str,
    *,
    description: str = "",
    minimum: int | None = None,
    min_length: int | None = None,
) -> types.Schema:
    return types.Schema(
        type=schema_type,
        description=description or None,
        minimum=minimum,
        min_length=min_length,
    )


def _object_schema(
    properties: dict[str, types.Schema],
    required: list[str] | None = None,
) -> types.Schema:
    return types.Schema(
        type="OBJECT",
        properties=properties,
        required=required or [],
    )


FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(
        name="save_note",
        description="Save a titled note for the signed-in user.",
        parameters=_object_schema(
            {
                "title": _schema("STRING", description="A short note title.", min_length=1),
                "content": _schema("STRING", description="The note text.", min_length=1),
            },
            required=["title", "content"],
        ),
    ),
    types.FunctionDeclaration(
        name="save_memory",
        description=(
            "Save one concise, non-sensitive fact about the signed-in user as "
            "long-term memory. Use only when the user explicitly asks you to "
            "remember it; never save credentials or sensitive information."
        ),
        parameters=_object_schema(
            {
                "title": _schema("STRING", description="A short memory title.", min_length=1),
                "content": _schema(
                    "STRING",
                    description="The stable personal fact to remember.",
                    min_length=1,
                ),
            },
            required=["title", "content"],
        ),
    ),
    types.FunctionDeclaration(
        name="update_note",
        description="Edit a note belonging to the signed-in user.",
        parameters=_object_schema(
            {
                "note_id": _schema(
                    "INTEGER", description="The note's numeric ID.", minimum=1
                ),
                "title": _schema("STRING", description="The updated note title.", min_length=1),
                "content": _schema("STRING", description="The updated note text.", min_length=1),
            },
            required=["note_id", "title", "content"],
        ),
    ),
    types.FunctionDeclaration(
        name="update_memory",
        description="Edit a long-term memory belonging to the signed-in user.",
        parameters=_object_schema(
            {
                "memory_id": _schema(
                    "INTEGER", description="The memory's numeric ID.", minimum=1
                ),
                "title": _schema("STRING", description="The updated memory title.", min_length=1),
                "content": _schema("STRING", description="The updated memory text.", min_length=1),
            },
            required=["memory_id", "title", "content"],
        ),
    ),
    types.FunctionDeclaration(
        name="delete_memory",
        description=(
            "Delete one long-term memory belonging to the signed-in user. "
            "Search or list memories first if its numeric ID is not known."
        ),
        parameters=_object_schema(
            {
                "memory_id": _schema(
                    "INTEGER", description="The memory's numeric ID.", minimum=1
                ),
            },
            required=["memory_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="delete_note",
        description=(
            "Delete one note belonging to the signed-in user. Search or list "
            "notes first if its numeric ID is not known."
        ),
        parameters=_object_schema(
            {
                "note_id": _schema(
                    "INTEGER", description="The note's numeric ID.", minimum=1
                ),
            },
            required=["note_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="search_notes",
        description="Search the signed-in user's notes by meaning and keywords.",
        parameters=_object_schema(
            {"keyword": _schema("STRING", description="Text to search for.", min_length=1)},
            required=["keyword"],
        ),
    ),
    types.FunctionDeclaration(
        name="search_memories",
        description=(
            "Search the signed-in user's long-term memories by meaning and keywords."
        ),
        parameters=_object_schema(
            {"keyword": _schema("STRING", description="Text to search for.", min_length=1)},
            required=["keyword"],
        ),
    ),
    types.FunctionDeclaration(
        name="list_notes",
        description="List all notes belonging to the signed-in user.",
        parameters=_object_schema({}),
    ),
    types.FunctionDeclaration(
        name="list_memories",
        description="List long-term memories belonging to the signed-in user.",
        parameters=_object_schema({}),
    ),
    types.FunctionDeclaration(
        name="clear_memories",
        description=(
            "Delete all long-term memories of the signed-in user. Call when "
            "the user asks to forget or delete everything you remember; a card "
            "asks them to press Delete all before anything is deleted."
        ),
        parameters=_object_schema({}),
    ),
    types.FunctionDeclaration(
        name="clear_notes",
        description=(
            "Delete all notes belonging to the signed-in user. Call when "
            "requested; the application requires a separate explicit "
            "confirmation before executing the deletion."
        ),
        parameters=_object_schema({}),
    ),
    types.FunctionDeclaration(
        name="create_task",
        description=(
            "Create a task for the signed-in user. Preserve explicit dates and "
            "times exactly. Pass relative dates literally as 'today', "
            "'tomorrow' or a weekday ('sunday', 'next friday'), optionally "
            "followed by a time such as ' at 3 PM', ' at 3:00 PM', or "
            "' at 15:00'; the server resolves them using the user's timezone. "
            "Pass explicit dates as local ISO date/datetime. Date-only values "
            "default to 9:00 AM."
        ),
        parameters=_object_schema(
            {
                "title": _schema("STRING", description="The task title.", min_length=1),
                "due_at_local": _schema(
                    "STRING",
                    description=(
                        "Optional local ISO date/datetime, or literal "
                        "today/tomorrow or a weekday ('sunday', 'next friday'), "
                        "optionally followed by a time such as ' at 3 PM', "
                        "' at 3:00 PM', or ' at 15:00'."
                    ),
                ),
            },
            required=["title"],
        ),
    ),
    types.FunctionDeclaration(
        name="create_tasks",
        description=(
            "Create several tasks for the signed-in user. Use it for two or "
            "more tasks and put the whole list in one call, at most 50. Each "
            "title and deadline follows the same rules as create_task."
        ),
        parameters=_object_schema(
            {
                "tasks": types.Schema(
                    type="ARRAY",
                    description="The tasks to create, in the user's order.",
                    items=_object_schema(
                        {
                            "title": _schema(
                                "STRING", description="The task title.", min_length=1
                            ),
                            "due_at_local": _schema(
                                "STRING",
                                description=(
                                    "Optional local ISO date/datetime, or literal "
                                    "today/tomorrow optionally followed by a time "
                                    "such as ' at 3 PM' or ' at 15:00'."
                                ),
                            ),
                        },
                        required=["title"],
                    ),
                ),
            },
            required=["tasks"],
        ),
    ),
    types.FunctionDeclaration(
        name="update_task",
        description=(
            "Rename a task, change its deadline, or both, on the same task. Send "
            "only what changes. Use list_tasks first if the task's numeric ID is "
            "not known."
        ),
        parameters=_object_schema(
            {
                "task_id": _schema(
                    "INTEGER", description="The task's numeric ID.", minimum=1
                ),
                "title": _schema(
                    "STRING",
                    description="The whole new title. Leave out to keep the title.",
                ),
                "due_at_local": _schema(
                    "STRING",
                    description=(
                        "New ISO local date or datetime. Date-only values mean "
                        "9:00 AM. Leave out to keep the deadline. To clear it, "
                        "send an empty string and no title."
                    ),
                ),
            },
            required=["task_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="list_tasks",
        description="List tasks belonging to the signed-in user.",
        parameters=_object_schema({}),
    ),
    types.FunctionDeclaration(
        name="delete_task",
        description=(
            "Permanently delete one of the signed-in user's tasks. Use "
            "list_tasks first if the task's numeric ID is not known."
        ),
        parameters=_object_schema(
            {
                "task_id": _schema(
                    "INTEGER", description="The task's numeric ID.", minimum=1
                ),
            },
            required=["task_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="clear_tasks",
        description=(
            "Delete all tasks belonging to the signed-in user. Call when "
            "requested; the application requires a separate explicit "
            "confirmation before executing the deletion."
        ),
        parameters=_object_schema({}),
    ),
    types.FunctionDeclaration(
        name="complete_task",
        description="Mark one of the signed-in user's tasks as complete.",
        parameters=_object_schema(
            {
                "task_id": _schema(
                    "INTEGER", description="The task's numeric ID.", minimum=1
                ),
            },
            required=["task_id"],
        ),
    ),
]

_JOURNAL_FIELDS = {
    "title": _schema("STRING", description="A short title."),
    "content": _schema("STRING", description="What happened, in the user's words."),
    "date": _schema(
        "STRING",
        description="today, yesterday, 'last <weekday>' or YYYY-MM-DD. Omit for today.",
    ),
    "category": _schema("STRING", description="work or personal."),
    "tags": types.Schema(
        type="ARRAY", description="Up to 5 short tags.", items=_schema("STRING")
    ),
}
_ENTRY_ID = _schema("INTEGER", description="The journal entry's numeric ID.", minimum=1)

FUNCTION_DECLARATIONS += document_tools.DECLARATIONS
FUNCTION_DECLARATIONS += [
    types.FunctionDeclaration(
        name="search_news",
        description=(
            "Search the stored news articles (shared, fetched daily) by meaning and "
            "keywords. Results are numbered: cite them as [n]; never write a link."
        ),
        parameters=_object_schema(
            {
                "query": _schema("STRING", description="What to look for.", min_length=1),
                "days": types.Schema(
                    type="INTEGER", minimum=1, maximum=30,
                    description="How many days back to look (1 to 30). Default 7."),
                "latest": _schema(
                    "BOOLEAN", description=(
                        "True for a general request for the latest news with no topic: "
                        "returns the newest articles of each source.")),
            },
            required=["query"],
        ),
    ),
    types.FunctionDeclaration(
        name="propose_journal_entry",
        description=(
            "Draft a journal entry about something that happened to the user. "
            "Nothing is saved until the user confirms the draft."
        ),
        parameters=_object_schema(
            _JOURNAL_FIELDS, required=["title", "content", "category"]
        ),
    ),
    types.FunctionDeclaration(
        name="list_journal_entries",
        description="List the user's journal entries, 50 per page.",
        parameters=_object_schema({
            "period": _schema(
                "STRING",
                description=(
                    "today, yesterday, this_week, last_week, this_month, "
                    "last_month, this_year, all or custom."
                ),
            ),
            "start": _schema("STRING", description="YYYY-MM-DD, for custom."),
            "end": _schema("STRING", description="YYYY-MM-DD, for custom."),
            "topic": _schema("STRING", description="Words or a subject to look for."),
            "category": _schema("STRING", description="work or personal."),
            "page": _schema("INTEGER", description="Page number, from 1.", minimum=1),
        }),
    ),
    types.FunctionDeclaration(
        name="update_journal_entry",
        description=(
            "Draft a change to a journal entry. It applies only after the user "
            "confirms. Use list_journal_entries first to find the ID."
        ),
        parameters=_object_schema(
            {"entry_id": _ENTRY_ID, **_JOURNAL_FIELDS}, required=["entry_id"]
        ),
    ),
    types.FunctionDeclaration(
        name="delete_journal_entry",
        description=(
            "Ask to delete a journal entry. It is deleted only after the user "
            "confirms. Use list_journal_entries first to find the ID."
        ),
        parameters=_object_schema({"entry_id": _ENTRY_ID}, required=["entry_id"]),
    ),
    types.FunctionDeclaration(
        name="clear_journal",
        description=(
            "Delete every journal entry of the signed-in user. Call when the "
            "user asks to delete their whole journal or all entries; a card asks "
            "them to press Delete all before anything is deleted."
        ),
        parameters=_object_schema({}),
    ),
]
_TRACKER_FIELDS = {
    "category": _schema("STRING", description=(
        "food, transport, shopping, bills, health, entertainment, workout, reading "
        "or other.")),
    "amounts": types.Schema(
        type="ARRAY",
        description="Each number the user wrote, with its unit (1 to 3, units differ).",
        items=types.Schema(type="OBJECT", properties={
            "amount": _schema("NUMBER", description="Exactly as the user wrote it."),
            "unit": _schema("STRING", description=(
                "The user's unit: npr (Rs) or usd ($) for money, km, m, min, hours, pages, times...")),
        }, required=["amount", "unit"]),
    ),
    "date": _schema(
        "STRING",
        description="today, yesterday, 'last <weekday>' or YYYY-MM-DD. Omit for today.",
    ),
    "note": _schema("STRING", description="A word or two the user used, e.g. lunch."),
}
_TRACKER_TARGET_FIELDS = {
    "match": _schema("STRING", description=(
        "A word of the note of the one record to change (\"netflix\"), when the "
        "user names which one.")),
    "all_from_message": _schema("BOOLEAN", description=(
        "True to change every record the last message made (\"both\", \"all of "
        "them\"). Not with amounts.")),
}
FUNCTION_DECLARATIONS += [
    types.FunctionDeclaration(
        name="propose_tracker_record",
        description=(
            "Draft one record of something measured (money spent, distance, time, "
            "pages, counts). It is saved only after the user confirms its card."
        ),
        parameters=_object_schema(_TRACKER_FIELDS, required=["category", "amounts"]),
    ),
    types.FunctionDeclaration(
        name="correct_tracker_record",
        description=(
            "Correct the record the user just logged in this chat (\"sorry, it was "
            "350\"). Give only what changes; category only picks which record."
        ),
        parameters=_object_schema(
            {**_TRACKER_FIELDS, **_TRACKER_TARGET_FIELDS}, required=[]),
    ),
    types.FunctionDeclaration(
        name="list_tracker_records",
        description=(
            "List the user's saved records, newest first (at most 50), with their "
            "record_id. Use it to find a record before deleting it."
        ),
        parameters=_object_schema({
            "period": _schema("STRING", description=(
                "today, yesterday, this_week, last_week, this_month, last_month, "
                "this_year, all or custom.")),
            "start": _schema("STRING", description="YYYY-MM-DD, for custom."),
            "end": _schema("STRING", description="YYYY-MM-DD, for custom."),
            "category": _TRACKER_FIELDS["category"],
        }),
    ),
    types.FunctionDeclaration(
        name="delete_tracker_record",
        description=(
            "Ask to delete one saved record. It is deleted only after the user "
            "confirms its card. Use list_tracker_records first to find the ID."
        ),
        parameters=_object_schema({"record_id": _schema(
            "INTEGER", description="The record's numeric ID.", minimum=1)},
            required=["record_id"]),
    ),
    types.FunctionDeclaration(
        name="clear_tracker_records",
        description=(
            "Delete all the user's saved records, or all in one category. Call it "
            "when asked; the application asks the user to type a confirmation "
            "phrase before anything is deleted."
        ),
        parameters=_object_schema({"category": _schema("STRING", description=(
            "Only this category: food, transport, shopping, bills, health, "
            "entertainment, workout, reading or other. Omit for every record."))}),
    ),
]
FUNCTION_DECLARATIONS += [
    types.FunctionDeclaration(
        name="propose_book_record",
        description=(
            "Draft a record of a book the user finished reading. It is saved only "
            "after the user confirms its card."
        ),
        parameters=_object_schema({
            "title": _schema("STRING", description="The book's title."),
            "author": _schema("STRING", description="The author, if the user named one."),
            "date": _schema("STRING", description=(
                "When they finished it: today, yesterday, 'last <weekday>' or "
                "YYYY-MM-DD. Omit for today.")),
            "rating": _schema("INTEGER", description="1 to 5, only if the user gave one."),
        }, required=["title"]),
    ),
]
_BOOK_ID = _schema("INTEGER", description="The book's numeric ID from list_books.",
                   minimum=1)
FUNCTION_DECLARATIONS += [
    types.FunctionDeclaration(
        name="list_books",
        description=(
            "List the user's saved books, newest first (at most 50), with their IDs. "
            "Call it before update_book or delete_book."
        ),
        parameters=_object_schema({}),
    ),
    types.FunctionDeclaration(
        name="update_book",
        description=(
            "Ask to change one saved book. Give only what changes. It is changed "
            "only after the user confirms its card."
        ),
        parameters=_object_schema({
            "book_id": _BOOK_ID,
            "title": _schema("STRING", description="The new title."),
            "author": _schema("STRING", description="The new author."),
            "date": _schema("STRING", description=(
                "The new day they finished it: today, yesterday, 'last <weekday>' or "
                "YYYY-MM-DD.")),
            "rating": _schema("INTEGER", description="The new rating, 1 to 5."),
        }, required=["book_id"]),
    ),
    types.FunctionDeclaration(
        name="delete_book",
        description=(
            "Ask to delete one saved book. It is deleted only after the user "
            "confirms its card. Use list_books first to find the ID."
        ),
        parameters=_object_schema({"book_id": _BOOK_ID}, required=["book_id"]),
    ),
]
BOOK_TOOLS = frozenset({"propose_book_record", "list_books", "update_book", "delete_book"})
TRACKER_TOOLS = frozenset({
    "propose_tracker_record", "correct_tracker_record", "list_tracker_records",
    "delete_tracker_record",
})

JOURNAL_TOOLS = frozenset({
    "propose_journal_entry", "list_journal_entries", "update_journal_entry",
    "delete_journal_entry",
})

TOOLS = [types.Tool(function_declarations=FUNCTION_DECLARATIONS)]
TOOL_CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
    tools=TOOLS,
    tool_config=types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(mode="AUTO")
    ),
)
FINAL_RESPONSE_CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
)

_TOOL_FIELDS = {
    "save_note": ({"title", "content"}, {"title", "content"}),
    "save_memory": ({"title", "content"}, {"title", "content"}),
    "update_memory": (
        {"memory_id", "title", "content"},
        {"memory_id", "title", "content"},
    ),
    "delete_memory": ({"memory_id"}, {"memory_id"}),
    "delete_note": ({"note_id"}, {"note_id"}),
    "update_note": (
        {"note_id", "title", "content"},
        {"note_id", "title", "content"},
    ),
    "search_notes": ({"keyword"}, {"keyword"}),
    "search_memories": ({"keyword"}, {"keyword"}),
    "search_news": ({"query"}, {"query", "days", "latest"}),
    **document_tools.FIELDS,
    "list_notes": (set(), set()),
    "list_memories": (set(), set()),
    "clear_memories": (set(), set()),
    "clear_notes": (set(), set()),
    "create_task": ({"title"}, {"title", "due_at_local"}),
    "create_tasks": ({"tasks"}, {"tasks"}),
    "update_task": ({"task_id"}, {"task_id", "title", "due_at_local"}),
    "list_tasks": (set(), set()),
    "complete_task": ({"task_id"}, {"task_id"}),
    "delete_task": ({"task_id"}, {"task_id"}),
    "clear_tasks": (set(), set()),
    "propose_journal_entry": (
        {"title", "content", "category"},
        {"title", "content", "category", "date", "tags"},
    ),
    "list_journal_entries": (
        set(), {"period", "start", "end", "topic", "category", "page"}),
    "update_journal_entry": (
        {"entry_id"}, {"entry_id", "title", "content", "category", "date", "tags"}),
    "delete_journal_entry": ({"entry_id"}, {"entry_id"}),
    "clear_journal": (set(), set()),
    "propose_tracker_record": (
        {"category", "amounts"}, {"category", "amounts", "date", "note"}),
    "correct_tracker_record": (
        set(), {"category", "amounts", "date", "note", "match", "all_from_message"}),
    "list_tracker_records": (set(), {"period", "start", "end", "category"}),
    "delete_tracker_record": ({"record_id"}, {"record_id"}),
    "clear_tracker_records": (set(), {"category"}),
    "propose_book_record": ({"title"}, {"title", "author", "date", "rating"}),
    "list_books": (set(), set()),
    "update_book": ({"book_id"}, {"book_id", "title", "author", "date", "rating"}),
    "delete_book": ({"book_id"}, {"book_id"}),
}


# Every tool that creates, changes, or deletes stored data.
# Repeating one of these makes a second item; the others are safe to repeat.
# create_tasks is not listed: it keys each task separately (_create_tasks).
CREATE_TOOLS = frozenset({"save_note", "save_memory", "create_task"})
WRITE_TOOLS = frozenset({
    "save_note", "save_memory", "update_note", "update_memory", "delete_memory",
    "delete_note",
    "clear_notes", "create_task", "create_tasks", "update_task", "complete_task",
    "delete_task", "clear_tasks", "propose_journal_entry",
    "update_journal_entry", "delete_journal_entry", "propose_tracker_record",
    "correct_tracker_record", "delete_tracker_record", "clear_tracker_records",
    "clear_memories", "clear_journal", "propose_book_record", "update_book",
    "delete_book",
})
# Adds a regenerated reply may make. They are keyed on the turn (_create_key),
# which a regeneration shares with the original, so an item still there is
# returned as it is, or updated (with an Undo card) if reworded and unchanged
# by the user since, and only one the user undid (deleted) is added again.
REGENERATE_ADDS = frozenset({"save_note", "save_memory", "create_task", "create_tasks"})


def _allowed_while_regenerating(name: str, control: TurnControl) -> bool:
    # A proposal saves nothing, so a regenerated reply may offer it again.
    if name in {"propose_journal_entry", "propose_tracker_record", "propose_book_record"}:
        return True
    keyed = control.conversation_id is not None and control.turn_anchor is not None
    return name in REGENERATE_ADDS and keyed


def allowed_now(name: str, control: TurnControl | None) -> bool:
    """Whether this turn may run the tool: a regenerated reply changes nothing
    but its own adds."""
    return (control is None or control.allow_writes or name not in WRITE_TOOLS
            or _allowed_while_regenerating(name, control))


# Regenerate re-answers a message the original reply already handled, so the
# change it asked for was made then, but the user may have undone it since (an
# undo card, the sidebar). The model checks instead of claiming either way.
_WRITES_BLOCKED_MESSAGE = (
    "Changes are blocked while regenerating an answer, so this answer changes "
    "nothing. The original reply made this change, but the user may have undone "
    "it since. Check the current state with list or search tools and say what it "
    "is now: if the change is in place, say so; if not, say it was not made again "
    "and the user can ask for it. Do not use a status label for a change this "
    "answer did not make."
)


@dataclass(frozen=True)
class ToolExecutionResult:
    response: dict[str, Any]
    confirmation_prompt: str | None = None
    # Fields added to the browser's copy of the result only, never the
    # model's: a saved note's text, or what an update replaced
    # ({"undo": {"before": ..., "after": ...}}), for the cards under a reply.
    browser: dict[str, Any] | None = None

    @property
    def undo(self) -> dict[str, Any] | None:
        return (self.browser or {}).get("undo")


def _undo(result: dict, fields: tuple[str, ...]) -> dict[str, Any] | None:
    """{"undo": before and after} of an update, or None if it changed nothing."""
    before = result.get("before")
    if not isinstance(before, dict):
        return None
    after = {field: result[field] for field in fields}
    before = {field: before.get(field, "") for field in fields}
    return None if before == after else {"undo": {"before": before, "after": after}}


_TEXT_FIELDS = ("title", "content")
_TASK_UNDO_FIELDS = ("title", "due_at_utc", "legacy_due_date", "timezone")


TurnEvent = (
    tuple[Literal["chunk", "final"], str]
    | tuple[Literal["tool_result"], str, dict[str, Any]]
)


def _max_input_tokens() -> int:
    value = os.getenv(MAX_INPUT_TOKENS_ENV, str(DEFAULT_MAX_INPUT_TOKENS))
    try:
        limit = int(value)
    except ValueError as exc:
        raise ValueError(f"{MAX_INPUT_TOKENS_ENV} must be a positive integer.") from exc
    if limit < 1:
        raise ValueError(f"{MAX_INPUT_TOKENS_ENV} must be a positive integer.")
    return limit


ATTACHMENT_PLACEHOLDER = "[File attached]"


def _contents_for_history(
    history: list[dict[str, str]],
    message: str,
    images: list[dict] | None = None,
) -> list[types.Content]:
    """History as text only, then the current message with its images.

    A saved message with no text (images only) is replayed as a placeholder,
    because Gemini rejects empty text parts. Only the current message carries
    image parts, after its text, which is left out when blank.
    """
    contents = [
        types.Content(
            role="user" if item["role"] == "user" else "model",
            parts=[types.Part.from_text(text=item["content"] or ATTACHMENT_PLACEHOLDER)],
        )
        for item in history
    ]
    parts = [types.Part.from_text(text=message)] if message.strip() or not images else []
    parts.extend(
        types.Part.from_bytes(data=image["data"], mime_type=image["mime"])
        for image in images or []
    )
    contents.append(types.Content(role="user", parts=parts))
    return contents


def _count_tokens_sync(gemini_client, model: str, contents: list[types.Content]) -> int:
    result = gemini_client.models.count_tokens(model=model, contents=contents)
    if result.total_tokens is None:
        raise ValueError("Gemini did not return an input token count.")
    return result.total_tokens


def _bounded_contents_search(
    message: str,
    history: list[dict[str, str]],
    images: list[dict] | None = None,
):
    """The one token-trimming search, shared by the sync and async callers.

    A generator: it yields candidate contents, is sent each one's token
    count, and returns the contents to use (dropping the oldest turns).
    """
    token_limit = _max_input_tokens()
    contents = _contents_for_history(history, message, images)
    if (yield contents) <= token_limit:
        return contents

    current_message = _contents_for_history([], message, images)
    if (yield current_message) > token_limit:
        raise ValueError("The current message exceeds the Gemini input token limit.")

    starts = [0]
    starts.extend(
        index
        for index, item in enumerate(history)
        if index > 0 and item["role"] == "user"
    )
    starts.append(len(history))

    too_many_history = 0
    fits = len(starts) - 1
    while too_many_history + 1 < fits:
        midpoint = (too_many_history + fits) // 2
        candidate = _contents_for_history(history[starts[midpoint]:], message, images)
        if (yield candidate) <= token_limit:
            fits = midpoint
        else:
            too_many_history = midpoint

    return _contents_for_history(history[starts[fits]:], message, images)


def bounded_contents_sync(
    message: str,
    gemini_client,
    model: str,
    history: list[dict[str, str]],
    images: list[dict] | None = None,
) -> list[types.Content]:
    """Build token-bounded Gemini contents using the synchronous client."""
    search = _bounded_contents_search(message, history, images)
    try:
        candidate = next(search)
        while True:
            candidate = search.send(_count_tokens_sync(gemini_client, model, candidate))
    except StopIteration as done:
        return done.value


async def _count_tokens_async(aio_client, model: str, contents: list[types.Content]) -> int:
    result = await aio_client.models.count_tokens(model=model, contents=contents)
    if result.total_tokens is None:
        raise ValueError("Gemini did not return an input token count.")
    return result.total_tokens


async def bounded_contents_async(
    message: str,
    aio_client,
    model: str,
    history: list[dict[str, str]],
    images: list[dict] | None = None,
) -> list[types.Content]:
    """`bounded_contents_sync`, counting tokens with the async client."""
    search = _bounded_contents_search(message, history, images)
    try:
        candidate = next(search)
        while True:
            candidate = search.send(
                await _count_tokens_async(aio_client, model, candidate)
            )
    except StopIteration as done:
        return done.value


def _validate_arguments(name: str, arguments: Any) -> dict[str, Any]:
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict) or any(
        not isinstance(key, str) for key in arguments
    ):
        raise ValueError("Tool arguments must be an object.")

    required, allowed = _TOOL_FIELDS[name]
    missing = required - arguments.keys()
    extra = arguments.keys() - allowed
    if missing:
        raise ValueError(f"Missing tool arguments: {', '.join(sorted(missing))}.")
    if extra:
        raise ValueError(f"Unexpected tool arguments: {', '.join(sorted(extra))}.")

    if name in {
        "save_note",
        "save_memory",
        "update_note",
        "update_memory",
        "create_task",
    }:
        title = arguments.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("The title must be a non-empty string.")
        arguments = {**arguments, "title": title.strip()}

    if name in {"save_note", "save_memory", "update_note", "update_memory"}:
        content = arguments.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The content must be a non-empty string.")
        arguments = {**arguments, "content": content.strip()}
        if name in {"update_note", "update_memory"}:
            id_field = "note_id" if name == "update_note" else "memory_id"
            entity_id = arguments.get(id_field)
            if (
                isinstance(entity_id, bool)
                or not isinstance(entity_id, int)
                or not 1 <= entity_id <= 2**63 - 1
            ):
                raise ValueError(f"The {id_field} must be a positive 64-bit integer.")
    elif name in {"search_notes", "search_memories"}:
        keyword = arguments.get("keyword")
        if not isinstance(keyword, str) or not keyword.strip():
            raise ValueError("The keyword must be a non-empty string.")
        arguments = {**arguments, "keyword": keyword.strip()}
    elif name == "search_news":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("The query must be a non-empty string.")
        days = arguments.get("days", 7)
        if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 30:
            raise ValueError("The days must be a whole number from 1 to 30.")
        latest = arguments.get("latest", False)
        if not isinstance(latest, bool):
            raise ValueError("latest must be true or false.")
        arguments = {**arguments, "query": query.strip()[:300], "days": days, "latest": latest}
    elif name in document_tools.NAMES:
        arguments = document_tools.validate(name, arguments)
    elif name == "correct_tracker_record":
        match = arguments.get("match", "")
        if not isinstance(match, str):
            raise ValueError("The match must be a string.")
        if not isinstance(arguments.get("all_from_message", False), bool):
            raise ValueError("all_from_message must be true or false.")
        arguments = {**arguments, "match": match.strip()[:100]}
        if not arguments["match"]:
            arguments.pop("match")
    elif name == "create_tasks":
        # Each task is validated on its own later, so one bad entry is reported.
        tasks = arguments.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("The tasks must be a non-empty list.")
    elif name in {"create_task", "update_task"}:
        titled, dated = "title" in arguments, "due_at_local" in arguments
        due_at_local = arguments.get("due_at_local", "")
        if not isinstance(due_at_local, str):
            raise ValueError("The due_at_local must be a string.")
        arguments = {**arguments, "due_at_local": due_at_local.strip()}
        if name == "update_task":
            task_id = arguments.get("task_id")
            if (
                isinstance(task_id, bool)
                or not isinstance(task_id, int)
                or not 1 <= task_id <= 2**63 - 1
            ):
                raise ValueError("The task_id must be a positive 64-bit integer.")
            title = arguments.pop("title", "")
            if not isinstance(title, str):
                raise ValueError("The title must be a string.")
            if title.strip():
                arguments["title"] = title.strip()
                # The model may fill a deadline it was not asked about with "":
                # beside a title that means "keep it", never "clear it".
                if not arguments["due_at_local"]:
                    del arguments["due_at_local"]
            elif not arguments["due_at_local"] and (titled or not dated):
                raise ValueError("Give a new title, a new deadline, or both.")
    elif name in {"complete_task", "delete_task", "delete_memory", "delete_note",
                  "delete_tracker_record", "update_book", "delete_book"}:
        id_field = {"delete_memory": "memory_id", "delete_note": "note_id",
                    "delete_tracker_record": "record_id", "update_book": "book_id",
                    "delete_book": "book_id"}.get(name, "task_id")
        entity_id = arguments.get(id_field)
        if (
            isinstance(entity_id, bool)
            or not isinstance(entity_id, int)
            or not 1 <= entity_id <= 2**63 - 1
        ):
            raise ValueError(f"The {id_field} must be a positive 64-bit integer.")

    return arguments


def _with_idempotency_key(key: str | None) -> str:
    return key or secrets.token_urlsafe(24)


def _canonical_call(name: str, args: dict) -> str:
    return json.dumps([name, args], sort_keys=True, ensure_ascii=False)


def _create_key(name: str, args: dict, control: TurnControl) -> str:
    """The key of the nth create of a tool in this turn, however it is worded.

    "turn:<turn>:<slot>": a rerun of the turn takes the same slots, and
    ports.data().run_turn_create decides whether it returns, revises or adds an item.
    The same call twice in one turn reuses the key it resolved to.
    """
    canonical = _canonical_call(name, args)
    if canonical in control.create_keys:
        return control.create_keys[canonical]
    slot = control.create_slots.get(name, 0)
    control.create_slots[name] = slot + 1
    anchor = (control.create_anchor if control.create_anchor is not None
              else control.turn_anchor)
    turn = json.dumps([control.conversation_id, anchor, control.create_seed, name])
    digest = hashlib.sha256(turn.encode("utf-8", "surrogatepass")).hexdigest()
    key = f"{ports.TURN_KEY_PREFIX}{digest}:{slot}"
    control.create_keys[canonical] = key
    return key


def _release_create_key(name: str, args: dict, control: TurnControl | None) -> None:
    """Give back the slot of a create that failed on its arguments (such as an
    unreadable deadline), so a refused call uses no slot."""
    if control is None:
        return
    key = control.create_keys.pop(_canonical_call(name, args), None)
    slot = control.create_slots.get(name, 0) - 1
    if key is not None and slot >= 0 and key.endswith(f":{slot}"):
        if slot:
            control.create_slots[name] = slot
        else:
            del control.create_slots[name]


def _run_create(name: str, args: dict, user_id: int, key: str | None,
                control: TurnControl | None) -> tuple[str, dict]:
    """(outcome, item) of a save_note, save_memory or create_task.

    The outcome is "created", "repeated" (an item this turn made before) or
    "revised" (that item given the new values; `before` holds the old ones).
    """
    if control is None or not key or not key.startswith(ports.TURN_KEY_PREFIX):
        write = {"save_note": ports.data().save_note_idempotent,
                 "save_memory": ports.data().save_memory_idempotent}.get(name)
        if write is None:
            return "created", ports.data().create_task_idempotent(
                user_id, args["title"], args["due_at_local"], _with_idempotency_key(key))
        return "created", write(
            user_id, args["title"], args["content"], _with_idempotency_key(key))
    if name == "create_task":
        request = ports.data().create_task_request(user_id, args["title"], args["due_at_local"])
    else:
        save_request = (ports.data().note_save_request if name == "save_note"
                        else ports.data().memory_save_request)
        request = save_request(user_id, args["title"], args["content"])
    outcome, item, used = ports.data().run_turn_create(user_id, key, *request, control.claimed_items)
    control.create_keys[_canonical_call(name, args)] = used
    return outcome, item


def _revised_message(noun: str) -> str:
    return (f"An earlier answer to this same message had added this {noun}, so it was "
            "updated to these values instead of being added again.")


_CLEAR_WHAT = {"clear_notes": "notes", "clear_tasks": "tasks",
               "clear_memories": "memories", "clear_journal": "journal entries"}


def _delete_card(action: str, id_field: str, item_id: int, noun: str, title: str | None,
                 user_id: int, control: TurnControl | None) -> ToolExecutionResult:
    """Ask to delete one note, task or memory with a card; nothing is deleted
    until the user presses Delete on it (clear_cards.confirm, an HTTP route)."""
    if title is None:
        return ToolExecutionResult({"error": f"{noun.capitalize()} not found.",
                                    id_field: item_id})
    if control is None or control.conversation_id is None:
        return ToolExecutionResult({"error": "Deleting needs a saved chat."})
    ports.data().clear_card_request(user_id, control.conversation_id, action, str(item_id))
    key = f"{action}:{item_id}"
    if key not in control.clear_cards:
        control.clear_cards.append(key)
    return ToolExecutionResult({
        id_field: item_id,
        "title": title,
        "status": "🗑️ Delete card ready",
        "message": (f"The chat already shows a card for this; nothing is deleted until "
                    f'the user presses Delete on it. Reply with just: Press Delete on the '
                    f'card to delete the {noun} "{title}". Do not say you will prepare, '
                    "create or show a card, and do not say it was deleted."),
    })


def _clear_card(action: str, user_id: int, control: TurnControl | None,
                scope: str = "") -> ToolExecutionResult:
    """Ask for a delete-all with a card; nothing is deleted until the user
    presses Delete all on it (clear_cards.confirm, an HTTP route)."""
    if control is None or control.conversation_id is None:
        return ToolExecutionResult({"error": "Deleting everything needs a saved chat."})
    ports.data().clear_card_request(user_id, control.conversation_id, action, scope)
    if action not in control.clear_cards:
        control.clear_cards.append(action)
    what = _CLEAR_WHAT.get(action) or (f"{scope} records" if scope else "tracker records")
    return ToolExecutionResult({
        "status": "🗑️ Delete-all card ready",
        "message": (f"The chat already shows a card for this; nothing is deleted until "
                    f"the user presses Delete all on it. Reply with just: Press Delete all "
                    f"on the card to delete all {what}. Do not say you will prepare, create "
                    "or show a card, and do not say anything was deleted."),
    })


def _deadline_fields(due_at_utc: str, timezone_name: str | None) -> dict:
    """The deadline as the user reads it ("" if there is none)."""
    if not due_at_utc or "T" not in due_at_utc:
        return {"due_at_local_display": ""}
    instant = datetime.fromisoformat(due_at_utc.replace("Z", "+00:00"))
    local = instant.astimezone(ZoneInfo(timezone_name or "UTC"))
    return {"due_at_local_display": local.strftime("%b %-d, %Y at %-I:%M %p")}


def _past_warning(due_at_utc: str) -> dict:
    if not due_at_utc or "T" not in due_at_utc:
        return {}
    instant = datetime.fromisoformat(due_at_utc.replace("Z", "+00:00"))
    if instant > datetime.now(timezone.utc):
        return {}
    return {"warning": "This deadline is in the past, so no reminder will be sent."}


def _shortened(text: str) -> str:
    return text if len(text) <= MAX_ITEM_CHARS else text[:MAX_ITEM_CHARS] + "…"


def _create_tasks(
    user_id: int,
    items: list,
    idempotency_key: str | None,
    control: TurnControl | None,
) -> ToolExecutionResult:
    """Save each task of a list on its own and report what happened to each."""
    if len(items) > MAX_BULK_TASKS:
        return ToolExecutionResult({
            "error": (
                f"Too many tasks: at most {MAX_BULK_TASKS} can be added at once. "
                "Nothing was saved. Ask the user to send a shorter list."
            ),
            "not_added_count": len(items),
        })

    added, updated, shown_updated, failed, repeated, seen = [], [], [], [], [], set()
    shown_added = []  # the browser's copy of `added`, with changed_since marks
    for position, item in enumerate(items, start=1):
        title = item.get("title") if isinstance(item, dict) else None
        title = title.strip() if isinstance(title, str) else ""
        key = None
        try:
            args = _validate_arguments("create_task", item)
            entry = (args["title"], args["due_at_local"])
            if entry in seen:
                repeated.append({"position": position, "title": title})
                continue
            seen.add(entry)
            if control is not None and control.turn_anchor is not None:
                # The same key as a single create_task, so neither repeats the other.
                key = _create_key("create_task", args, control)
            elif idempotency_key:
                key = hashlib.sha256(
                    f"{idempotency_key}:{position}".encode()
                ).hexdigest()
            else:
                key = _with_idempotency_key(None)
            outcome, task = _run_create("create_task", args, user_id, key, control)
        except ValueError as exc:  # a bad entry or an unreadable deadline
            if key and key.startswith(ports.TURN_KEY_PREFIX):
                _release_create_key("create_task", args, control)
            failed.append({"position": position, "title": title, "reason": str(exc)})
        except Exception:
            # Earlier tasks are already saved, so the user must still hear of them.
            logger.exception("Could not save task %d of a list.", position)
            failed.append(
                {"position": position, "title": title, "reason": "Could not be saved."}
            )
        else:
            if outcome == "revised":
                # A rerun of this turn revised the task it had added: an
                # update, which the card can undo by writing `before` back.
                fields = {"position": position, **_task_fields(task, args["due_at_local"])}
                updated.append(fields)
                shown_updated.append({**fields, **(_undo(task, _TASK_UNDO_FIELDS) or {})})
            else:
                changed = bool(task.pop("changed_since", False))
                # As for a single create_task: a ticked task is reported done.
                done = {"completed": True} if changed and task.get("completed") else {}
                added.append({**_task_fields(task, args["due_at_local"]), **done})
                # The user changed or ticked a task this turn had added: the
                # card must not offer to delete it.
                shown_added.append({**added[-1], "changed_since": True} if changed
                                   else added[-1])

    if not failed:
        labels = {change_lines.task_status(task.get("undo")) for task in shown_updated}
        status = ("📌 Tasks added" if added or not updated
                  else labels.pop() if len(labels) == 1 else "📅 Task updated")
    elif added or updated:
        status = "⚠️ Some tasks were not added"
    else:
        status = "⚠️ No tasks were added"
    response = {
        "added": added,
        "failed": failed,
        "repeated": repeated,
        "added_count": len(added),
        "failed_count": len(failed),
        "status": status,
    }
    browser = {}
    if shown_added != added:
        browser["added"] = shown_added
    if not updated:
        return ToolExecutionResult(response, browser=browser or None)
    response.update({
        "updated": updated,
        "updated_count": len(updated),
        "message": ("An earlier answer to this same message had added the tasks under "
                    "`updated`, so they were updated, not added again."),
    })
    browser["updated"] = shown_updated
    return ToolExecutionResult(response, browser=browser)


# A deadline given as a day only ("2026-12-18", "friday") is set for 9:00 AM
# (records' tasks.py), which the user did not choose: say so where it shows.
NO_TIME_GIVEN = " (no time given)"


def _no_time_given(due_at_local: str | None) -> bool:
    value = (due_at_local or "").strip()
    return bool(value) and not re.search(r"\bat\b|\d:\d|T\d", value, re.IGNORECASE)


def _task_fields(task: dict, due_at_local: str | None = None) -> dict:
    """What a tool result says about a task that was just written, with the
    deadline as the user gave it (`due_at_local`)."""
    due_at_utc = task["due_at_utc"] or task.get("legacy_due_date", "")
    deadline = _deadline_fields(due_at_utc, task["timezone"])
    if deadline["due_at_local_display"] and _no_time_given(due_at_local):
        deadline["due_at_local_display"] += NO_TIME_GIVEN
    return {
        "task_id": task["id"],
        "title": task["title"],
        "due_at_utc": due_at_utc,
        **deadline,
        **_past_warning(due_at_utc),
        "timezone": task["timezone"],
    }


# Which id each tool's result gives, and which tools change an item by id.
_ID_SOURCES = {
    "list_tasks": "task_id", "create_task": "task_id", "create_tasks": "task_id",
    "update_task": "task_id", "complete_task": "task_id",
    "list_notes": "note_id", "search_notes": "note_id", "save_note": "note_id",
    "update_note": "note_id",
    "list_memories": "memory_id", "search_memories": "memory_id",
    "save_memory": "memory_id", "update_memory": "memory_id",
    "list_tracker_records": "record_id",
    "list_books": "book_id",
}
_CHANGES_BY_ID = {
    "update_task": "task_id", "complete_task": "task_id", "delete_task": "task_id",
    "update_note": "note_id", "delete_note": "note_id",
    "update_memory": "memory_id", "delete_memory": "memory_id",
    "delete_tracker_record": "record_id",
    "update_book": "book_id", "delete_book": "book_id",
}
_LISTING = {"task_id": "list_tasks", "note_id": "list_notes or search_notes",
            "memory_id": "list_memories or search_memories",
            "record_id": "list_tracker_records", "book_id": "list_books"}


def _ids_in(value, field: str) -> set[int]:
    """Every id under "id" or `field` anywhere in a tool result."""
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("id", field) and isinstance(item, int) and not isinstance(item, bool):
                found.add(item)
            else:
                found |= _ids_in(item, field)
    elif isinstance(value, list):
        for item in value:
            found |= _ids_in(item, field)
    return found


def _unseen_id(name: str, args: dict, control: TurnControl | None) -> str | None:
    """An error if this call changes an item whose id no result gave this turn.

    History keeps message text only, so the model never has ids from earlier
    turns; a number such as "remove no 5" is a position in a list it showed.
    Seen live: delete_task(task_id=5) without listing first.
    """
    field = _CHANGES_BY_ID.get(name)
    if control is None or field is None:
        return None
    if args[field] in control.seen_ids.get(field, set()):
        return None
    return (
        f"Not run: {field} {args[field]} did not come from a result in this turn, "
        f"so it may be a guess. Call {_LISTING[field]} first and use the id it "
        "gives for the item the user means. A number the user gives, such as "
        '"no 5", is that item\'s position in the list shown to them, not its id.'
    )


def _remember_ids(name: str, response: dict, control: TurnControl | None) -> None:
    field = _ID_SOURCES.get(name)
    if control is not None and field is not None and "error" not in response:
        control.seen_ids.setdefault(field, set()).update(_ids_in(response, field))


def dispatch_tool_call(
    name: str | None,
    arguments: Any,
    user_id: int,
    *,
    user_message: str,
    history: list[dict[str, str]],
    confirmation_token: str,
    gemini_client=None,
    idempotency_key: str | None = None,
    control: TurnControl | None = None,
) -> ToolExecutionResult:
    """Validate and execute one declared tool against in-process storage."""
    result = _dispatch_tool_call(
        name, arguments, user_id, user_message=user_message, history=history,
        confirmation_token=confirmation_token, gemini_client=gemini_client,
        idempotency_key=idempotency_key, control=control,
    )
    _remember_ids(name, result.response, control)
    return _with_changes(name, arguments, result, control)


def _task_due_display(fields: dict) -> str:
    """A task's deadline as the user reads it, from its stored fields."""
    due = fields.get("due_at_utc") or fields.get("legacy_due_date") or ""
    return _deadline_fields(due, fields.get("timezone"))["due_at_local_display"]


def _with_changes(name: str | None, arguments: Any, result: ToolExecutionResult,
                  control: TurnControl | None) -> ToolExecutionResult:
    """Say what the call changed, in plain lines (change_lines.py): the model
    cannot see the card, so the result and the reply carry the facts."""
    lines = change_lines.for_tool(
        name or "", arguments if isinstance(arguments, dict) else {},
        result.response, result.browser, _task_due_display)
    if not lines:
        return result
    if control is not None:
        control.changes.extend(line for line in lines if line not in control.changes)
    return dataclasses.replace(result, response={**result.response, "changes": lines})


def _dispatch_tool_call(
    name: str | None,
    arguments: Any,
    user_id: int,
    *,
    user_message: str,
    history: list[dict[str, str]],
    confirmation_token: str,
    gemini_client=None,
    idempotency_key: str | None = None,
    control: TurnControl | None = None,
) -> ToolExecutionResult:
    if name not in _TOOL_FIELDS:
        raise ValueError(f"Unknown Gemini tool: {name!r}.")

    try:
        args = _validate_arguments(name, arguments)
    except ValueError as exc:
        return ToolExecutionResult({"error": str(exc)})

    if not allowed_now(name, control):
        return ToolExecutionResult({"error": _WRITES_BLOCKED_MESSAGE})

    unseen = _unseen_id(name, args, control)
    if unseen:
        return ToolExecutionResult({"error": unseen})

    if (name == "save_memory" and control is not None
            and control.journal_turn.get("block_memory")):
        return ToolExecutionResult({"error": (
            "Not saved to memory: this is a journal request and the user did not "
            "ask you to remember anything. The journal draft covers it."
        )})

    if name in CREATE_TOOLS and control is not None and control.turn_anchor is not None:
        idempotency_key = _create_key(name, args, control)

    if name in JOURNAL_TOOLS:
        return ToolExecutionResult(
            journal_tools.run(name, args, user_id, control, gemini_client, user_message))

    if name in BOOK_TOOLS:
        return ToolExecutionResult(book_tools.run(name, args, user_id, control, user_message))

    if name in TRACKER_TOOLS:
        return ToolExecutionResult(
            tracker_tools.run(name, args, user_id, control, user_message, history))

    if name == "save_note":
        outcome, note = _run_create(name, args, user_id, idempotency_key, control)
        changed = bool(note.pop("changed_since", False))
        if outcome == "revised":
            return ToolExecutionResult({
                "note_id": note["id"],
                "title": note["title"],
                "status": "📝 Note updated",
                "message": _revised_message("note"),
            }, browser=_undo(note, _TEXT_FIELDS))
        browser = {"content": note["content"]}
        if changed:
            browser["changed_since"] = True
        return ToolExecutionResult({
            "note_id": note["id"],
            "title": note["title"],
            "status": "📝 Note added",
        }, browser=browser)

    if name == "save_memory":
        outcome, memory = _run_create(name, args, user_id, idempotency_key, control)
        changed = bool(memory.pop("changed_since", False))
        if outcome == "revised":
            return ToolExecutionResult({
                "memory_id": memory["id"],
                "title": memory["title"],
                "status": "🧠 Memory updated",
                "message": _revised_message("memory"),
            }, browser=_undo(memory, _TEXT_FIELDS))
        return ToolExecutionResult({
            "memory_id": memory["id"],
            "title": memory["title"],
            "content": memory["content"],
            "status": "🧠 Memory saved",
        }, browser={"changed_since": True} if changed else None)

    if name == "update_note":
        result = ports.data().update_note_idempotent(
            user_id,
            args["note_id"],
            args["title"],
            args["content"],
            _with_idempotency_key(idempotency_key),
        )
        if not result["found"]:
            return ToolExecutionResult({"error": "Note not found."})
        return ToolExecutionResult({
            "note_id": result["id"],
            "title": result["title"],
            "status": "📝 Note updated",
        }, browser=_undo(result, _TEXT_FIELDS))

    if name == "update_memory":
        result = ports.data().update_memory_idempotent(
            user_id,
            args["memory_id"],
            args["title"],
            args["content"],
            _with_idempotency_key(idempotency_key),
        )
        if not result["found"]:
            return ToolExecutionResult({"error": "Memory not found."})
        return ToolExecutionResult({
            "memory_id": result["id"],
            "title": result["title"],
            "status": "🧠 Memory updated",
        }, browser=_undo(result, _TEXT_FIELDS))

    if name == "delete_note":
        title = ports.data().note_title(user_id, args["note_id"])
        return _delete_card(name, "note_id", args["note_id"], "note", title, user_id, control)

    if name == "delete_memory":
        title = ports.data().memory_title(user_id, args["memory_id"])
        return _delete_card(name, "memory_id", args["memory_id"], "memory", title, user_id, control)

    if name == "search_news":
        from backend.llm import news_tools

        response, browser = news_tools.search(
            user_id, args["query"], args["days"], gemini_client, control,
            latest=args["latest"])
        return ToolExecutionResult(response, browser=browser)

    if name in document_tools.NAMES:
        response, browser = document_tools.run(name, args, user_id, control or TurnControl())
        return ToolExecutionResult(response, browser=browser or None)

    if name in {"search_notes", "list_notes", "search_memories", "list_memories"}:
        is_memory = name in {"search_memories", "list_memories"}
        search_requested = name in {"search_notes", "search_memories"}
        keyword = args["keyword"] if search_requested else ""
        if search_requested and gemini_client is not None:
            model = embedding_model()
            try:
                query_embedding = embed_text(
                    gemini_client,
                    keyword,
                    task_type=QUERY_TASK_TYPE,
                    model=model,
                )
            except Exception:
                logger.warning(
                    "Semantic %s query embedding failed; using keyword search.",
                    "memory" if is_memory else "note",
                    exc_info=True,
                )
                rows = (
                    ports.data().search_memories(user_id, keyword)
                    if is_memory
                    else ports.data().search_notes(user_id, keyword)
                )
            else:
                rows = (
                    ports.data().search_memories_hybrid(
                        user_id, keyword, query_embedding, model, limit=20
                    )
                    if is_memory
                    else ports.data().search_notes_hybrid(
                        user_id, keyword, query_embedding, model, limit=20
                    )
                )
        elif search_requested:
            rows = (
                ports.data().search_memories(user_id, keyword)
                if is_memory
                else ports.data().search_notes(user_id, keyword)
            )
        elif is_memory:
            rows, _ = ports.data().list_memories(user_id, limit=20)
        else:
            rows = ports.data().search_notes(user_id, "")

        response_key = "memories" if is_memory else "notes"
        rows = list(rows)
        omitted = max(0, len(rows) - MAX_LIST_ITEMS)
        if omitted:
            # Searches are ranked best first; the note list is oldest first.
            rows = rows[:MAX_LIST_ITEMS] if search_requested else rows[omitted:]
        response = {
            response_key: [
                {
                    "id": row["id"],
                    "title": row["title"],
                    "content": _shortened(row["content"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ],
        }
        if omitted:
            response["omitted"] = omitted
        return ToolExecutionResult(response)

    if name in {"clear_notes", "clear_memories", "clear_journal"}:
        return _clear_card(name, user_id, control)

    if name == "create_tasks":
        return _create_tasks(user_id, args["tasks"], idempotency_key, control)

    if name in {"create_task", "update_task"}:
        outcome = "updated"
        try:
            if name == "create_task":
                outcome, task = _run_create(
                    name, args, user_id, idempotency_key, control)
            else:
                task = ports.data().update_task_idempotent(
                    user_id, args["task_id"], args.get("title"), args.get("due_at_local"),
                    _with_idempotency_key(idempotency_key),
                )
        except ports.IdempotencyConflict:
            raise
        except ValueError as exc:  # e.g. a deadline the server cannot read
            if name == "create_task" and (idempotency_key or "").startswith(
                    ports.TURN_KEY_PREFIX):
                _release_create_key(name, args, control)
            return ToolExecutionResult({"error": str(exc)})
        if name == "update_task" and not task.get("found"):
            return ToolExecutionResult({"error": "Task not found."})
        changed = bool(task.pop("changed_since", False))
        if outcome in ("created", "repeated"):
            done = {"completed": True} if changed and task.get("completed") else {}
            return ToolExecutionResult(
                {**_task_fields(task, args.get("due_at_local")), **done,
                 "status": "📌 Task added"},
                browser={"changed_since": True} if changed else None)
        extra = {"message": _revised_message("task")} if outcome == "revised" else {}
        fields, undo = _task_fields(task, args.get("due_at_local")), _undo(task, _TASK_UNDO_FIELDS)
        if name == "update_task" and "due_at_local" not in args:
            fields.pop("warning", None)  # an old deadline this call did not touch
        if undo is None and name == "update_task" and isinstance(task.get("before"), dict):
            return ToolExecutionResult({**fields, "message": (
                "The task already had these values, so nothing changed. To clear a "
                "deadline, send an empty due_at_local and no title.")})
        return ToolExecutionResult({
            **fields, "status": change_lines.task_status((undo or {}).get("undo")), **extra,
        }, browser=undo)

    if name == "list_tasks":
        tasks = ports.data().get_tasks(user_id)
        return ToolExecutionResult({
            "tasks": [
                {
                    "id": task["id"],
                    "title": task["title"],
                    "due_at_utc": task["due_at_utc"] or task["legacy_due_date"],
                    **_deadline_fields(task["due_at_utc"], task["timezone"]),
                    "timezone": task["timezone"],
                    "completed": task["completed"],
                    "status": "✅ Completed" if task["completed"] else "⏳ Pending",
                }
                for task in tasks
            ],
        })

    if name == "delete_task":
        title = ports.data().task_title(user_id, args["task_id"])
        return _delete_card(name, "task_id", args["task_id"], "task", title, user_id, control)

    if name == "clear_tasks":
        return _clear_card("clear_tasks", user_id, control)

    if name == "clear_tracker_records":
        # Checked like the other tracker tools' categories: after the
        # regenerate block, inside the tool.
        category = str(args.get("category") or "").strip().lower()
        if category and category not in tracker_units.CATEGORIES:
            return ToolExecutionResult({"error": (
                f"The category must be one of: {', '.join(tracker_units.CATEGORIES)}.")})
        return _clear_card("clear_trackers", user_id, control, category)

    if name == "complete_task":
        task_id = args["task_id"]
        # Read first: only a task this call marks done gets a card with Undo.
        was_open = ports.data().open_task_title(user_id, task_id)
        result = ports.data().complete_task_idempotent(
            user_id, task_id, _with_idempotency_key(idempotency_key)
        )
        return ToolExecutionResult({
            "task_id": task_id,
            "success": result["success"],
            "status": (
                "✅ Task completed"
                if result["success"]
                else "⚠️ Task not found or not completed"
            ),
        }, browser={"title": was_open} if result["success"] and was_open else None)

    raise ValueError(f"No handler for Gemini tool: {name!r}.")


def _response_content_and_calls(
    response,
) -> tuple[types.Content | None, list[types.FunctionCall]]:
    candidates = response.candidates or []
    if not candidates or candidates[0].content is None:
        return None, []

    content = candidates[0].content
    calls = [
        part.function_call
        for part in content.parts or []
        if part.function_call is not None
    ]
    return content, calls


def _final_text(response, confirmation_prompt: str | None = None) -> str:
    text = response.text
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Gemini returned an empty tool response.")
    if confirmation_prompt and confirmation_prompt not in text:
        text = f"{text.rstrip()}\n\n{confirmation_prompt}"
    return text


def _tool_idempotency_key(
    request_id: str,
    round_index: int,
    call_index: int,
    call,
) -> str:
    if request_id:
        request_hash = hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:64]
        return f"{request_hash}:{round_index}:{call_index}"
    return getattr(call, "id", None) or secrets.token_urlsafe(24)


def run_turn(
    message: str,
    gemini_client,
    model: str,
    history: list[dict[str, str]],
    user_id: int,
    request_id: str,
) -> Iterator[TurnEvent]:
    """Yield text chunks, tool results, and a final response synchronously.
    Sends the tool response back to Gemini"""
    contents = bounded_contents_sync(message, gemini_client, model, history)
    stream = gemini_client.models.generate_content_stream(
        model=model,
        contents=contents,
        config=TOOL_CONFIG,
    )
    parts = [] # All content parts returned by Gemini, including text and function calls.
    calls = [] # Only the function calls requested by Gemini.
    with closing(stream):
        for chunk in stream:
            candidates = chunk.candidates or []
            if not candidates or candidates[0].content is None:
                continue
            for part in candidates[0].content.parts or []:
                parts.append(part)
                if part.function_call is not None:
                    calls.append(part.function_call)
                elif part.text:
                    yield ("chunk", part.text)

    if not calls:
        return

    # Creating the model response content for history
    content = types.Content(role="model", parts=parts)
    confirmation_token = secrets.token_urlsafe(8)
    confirmation_prompt = None
    for round_index in range(MAX_TOOL_ROUNDS):
        if len(calls) > MAX_TOOL_CALLS_PER_ROUND:
            raise ValueError("Gemini requested too many tools at once.")
        contents.append(content)
        tool_responses = []

        # Executing the tools
        for call_index, call in enumerate(calls):
            if not call.name:
                raise ValueError("Gemini returned a tool call without a name.")
            result = dispatch_tool_call(
                call.name,
                call.args,
                user_id,
                user_message=message,
                history=history,
                confirmation_token=confirmation_token,
                gemini_client=gemini_client,
                idempotency_key=_tool_idempotency_key(
                    request_id, round_index, call_index, call
                ),
            )
            yield ("tool_result", call.name, result.response)
            if result.confirmation_prompt:
                confirmation_prompt = result.confirmation_prompt
            tool_responses.append(
                types.Part.from_function_response(
                    name=call.name,
                    response=result.response,
                )
            )
        contents.append(types.Content(role="user", parts=tool_responses))

        config = FINAL_RESPONSE_CONFIG if confirmation_prompt else TOOL_CONFIG
        response = gemini_client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        content, calls = _response_content_and_calls(response)
        if not calls:
            yield ("final", _final_text(response, confirmation_prompt))
            return
        if content is None:
            raise ValueError("Gemini returned tool calls without response content.")

    raise ValueError("Gemini exceeded the maximum tool-call rounds.")
