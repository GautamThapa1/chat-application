"""One plain line per thing a write tool did, for every kind of item.

The model cannot see a card, only the tool's result, so on its own a reply says
"updated" and not what. Code reads each write tool's result here and writes the
facts; the tool puts them in its result as "changes" and `TurnControl` adds them
under the reply (the model keeps one short sentence and cannot drop or reword
them). Titles are cut, and a note's text is never copied: "text changed".
"""

from __future__ import annotations

from datetime import date
from typing import Callable

from backend.llm.journal_dates import format_day
from backend.llm.tracker_units import format_amount

MAX_TITLE = 80
MAX_TASK_LINES = 10
NOT_NEW = ("Already drafted", "Already saved")
DELETE_CARD = "delete card ready"

_KIND = {
    "save_note": "Note", "update_note": "Note", "delete_note": "Note",
    "save_memory": "Memory", "update_memory": "Memory", "delete_memory": "Memory",
    "create_task": "Task", "create_tasks": "Task", "update_task": "Task",
    "complete_task": "Task", "delete_task": "Task",
}
_CLEARS = {"clear_notes": "notes", "clear_memories": "memories", "clear_tasks": "tasks",
           "clear_journal": "journal entries", "clear_tracker_records": "tracker records"}


def _title(text) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= MAX_TITLE else text[:MAX_TITLE - 1] + "…"


def _day(iso: str) -> str:
    try:
        return format_day(date.fromisoformat(iso))
    except (TypeError, ValueError):
        return str(iso or "")


def _amounts(amounts: list[dict]) -> str:
    return ", ".join(format_amount(a["amount_x100"], a["unit"]) for a in amounts)


def _join(label: str, parts: list[str]) -> list[str]:
    return [f"{label}: {'; '.join(parts)}"] if parts else []


def _text_edit(kind: str, before: dict, after: dict,
               due_display: Callable[[dict], str] | None = None) -> list[str]:
    """A note, memory or task changed: its title, text or deadline."""
    parts = []
    if before.get("title") != after.get("title"):
        parts.append(f'title "{_title(before.get("title"))}" → "{_title(after.get("title"))}"')
    if "content" in after and before.get("content", "") != after.get("content", ""):
        parts.append("text changed")
    if due_display is not None and due_display(before) != due_display(after):
        parts.append(f"deadline {due_display(before) or 'none'} → {due_display(after) or 'none'}")
    return _join(f'{kind} "{_title(after.get("title"))}"', parts)


def _journal(response: dict) -> list[str]:
    action, entry = response.get("action"), response
    name = f'"{_title(entry.get("title"))}"'
    if action == "delete":
        return [f"Journal entry {name}: {DELETE_CARD}"]
    if action == "create":
        return [f"Journal draft {name} ({entry.get('category')}), {_day(entry.get('event_date'))}"]
    before = response.get("before") or {}
    parts = []
    if before.get("title") != entry.get("title"):
        parts.append(f'title "{_title(before.get("title"))}" → {name}')
    if before.get("event_date") != entry.get("event_date"):
        parts.append(f"day {_day(before.get('event_date'))} → {_day(entry.get('event_date'))}")
    if before.get("category") != entry.get("category"):
        parts.append(f"category {before.get('category')} → {entry.get('category')}")
    if before.get("content") != entry.get("content"):
        parts.append("text changed")
    if before.get("tags") != entry.get("tags"):
        parts.append("tags changed")
    return _join(f"Journal draft {name}", parts)


def _book(response: dict) -> list[str]:
    action, name = response.get("action"), f'"{_title(response.get("title"))}"'
    if action == "delete":
        return [f"Book {name}: {DELETE_CARD}"]
    if action != "edit":
        by = f" by {response['author']}" if response.get("author") else ""
        rated = f", rated {response['rating']}" if response.get("rating") else ""
        return [f"Book draft {name}{by}, finished {_day(response.get('finished_on'))}{rated}"]
    before, parts = response.get("before") or {}, []
    for field, label in (("title", "title"), ("author", "author"), ("rating", "rating")):
        if before.get(field) != response.get(field):
            parts.append(f"{label} {before.get(field) or 'none'} → {response.get(field) or 'none'}")
    if before.get("finished_on") != response.get("finished_on"):
        parts.append(f"finished {_day(before.get('finished_on'))} → "
                     f"{_day(response.get('finished_on'))}")
    return _join(f"Book draft {name}", parts)


def _tracker(name: str, response: dict) -> list[str]:
    if name == "correct_tracker_record":
        drafts = response.get("drafts") or [response]
        return [line for draft in drafts for line in draft.get("changes") or []]
    label = _title(response.get("note") or response.get("category"))
    if response.get("action") == "delete":
        return [f'Record "{label}": {DELETE_CARD}']
    return [f"Record draft: {label} ({response.get('category')}), "
            f"{_amounts(response.get('amounts') or [])}, {_day(response.get('event_date'))}"]


def _tasks(response: dict, due_display: Callable[[dict], str] | None) -> list[str]:
    lines = []
    for task in (response.get("added") or [])[:MAX_TASK_LINES]:
        due = f", due {task['due_at_local_display']}" if task.get("due_at_local_display") else ""
        lines.append(f'Task "{_title(task.get("title"))}" added{due}')
    extra = len(response.get("added") or []) - MAX_TASK_LINES
    if extra > 0:
        lines.append(f"and {extra} more tasks added")
    for task in response.get("updated") or []:
        lines.append(f'Task "{_title(task.get("title"))}": deadline now '
                     f'{task.get("due_at_local_display") or "none"}')
    return lines


def for_tool(name: str, args: dict, response: dict, browser: dict | None,
             due_display: Callable[[dict], str] | None = None) -> list[str]:
    """The lines for one finished tool call; nothing if it failed, changed
    nothing or only repeated an earlier answer. `due_display(fields)` gives a
    task's deadline as the user reads it."""
    if not isinstance(response, dict) or "error" in response or "not_run" in response:
        return []
    if response.get("status") in NOT_NEW:
        return []
    browser = browser or {}
    kind = _KIND.get(name)
    undo = browser.get("undo") or {}
    revised = "updated" in str(response.get("status", "")).lower()
    if name in _CLEARS:
        scope = f" ({args['category']})" if name == "clear_tracker_records" and args.get(
            "category") else ""
        return [f"All {_CLEARS[name]}{scope}: delete-all card ready"]
    if name in ("delete_note", "delete_memory", "delete_task"):
        return [f'{kind} "{_title(response.get("title"))}": {DELETE_CARD}']
    if name == "create_tasks":
        return _tasks(response, due_display)
    if name == "complete_task":
        title = browser.get("title")
        return [f'Task "{_title(title)}" marked done'] if title else []
    if name in ("save_note", "save_memory", "update_note", "update_memory") and (
            revised or name.startswith("update_")):
        return _text_edit(kind, undo.get("before") or {}, {**(undo.get("after") or {}),
                          "title": (undo.get("after") or {}).get("title", response.get("title"))}
                          ) if undo else []
    if name in ("save_note", "save_memory"):
        return [f'{kind} "{_title(response.get("title"))}" added']
    if name == "update_task" or (name == "create_task" and revised):
        return _text_edit(kind, undo.get("before") or {}, undo.get("after") or {},
                          due_display) if undo else []
    if name == "create_task":
        due = response.get("due_at_local_display")
        return [f'Task "{_title(response.get("title"))}" added' + (f", due {due}" if due else "")]
    if name in ("propose_journal_entry", "update_journal_entry", "delete_journal_entry"):
        return _journal(response)
    if name in ("propose_book_record", "update_book", "delete_book"):
        return _book(response)
    if name in ("propose_tracker_record", "correct_tracker_record", "delete_tracker_record"):
        return _tracker(name, response)
    return []
