"""Delete cards: clearing notes, tasks, tracker records, memories or the
journal, or deleting one note, task or memory, waits for the user.

A delete tool only records a pending request (pending_confirmations, 10
minutes, single use). The browser shows it as a card; the user's "Delete all"
or "Delete" confirms it over an authenticated HTTP route, which the model
cannot reach. `scope` narrows the request and is stored with it: a tracker
category for a clear (one card per chat and action), the item's id for a
single delete (one card per item). Confirming names the card but cannot widen it.

Chat keeps the cards only. What they delete lives in records, so the web app
runs the delete (plan 2b): ClaimClearCard names the card's stable key,
records deletes under it, FinishClearCard uses the card up.
"""

import secrets
import time

from backend.chat import db

# Every card action (delete-alls and single deletes).
ACTIONS = frozenset({"clear_notes", "clear_tasks", "clear_trackers", "clear_memories",
                     "clear_journal", "delete_note", "delete_memory", "delete_task"})

# Single deletes: action -> item kind.
SINGLE = {
    "delete_note": "note",
    "delete_memory": "memory",
    "delete_task": "task",
}


def request(user_id: int, conversation_id: int, action: str, scope: str = "",
            ttl_seconds: int = db.CONFIRMATION_TTL_SECONDS) -> None:
    """Ask with a card. A new delete-all replaces an older one of that action;
    single deletes get one card per item."""
    if action not in ACTIONS:
        raise ValueError(f"Unknown delete card: {action}.")
    if action in SINGLE and not scope.isdigit():
        raise ValueError("A single delete needs the item's id.")
    db.create_pending_confirmation(
        user_id, conversation_id, action, secrets.token_urlsafe(16),
        ttl_seconds=ttl_seconds, scope=scope, one_per_action=action not in SINGLE)


def list_cards(user_id: int, conversation_id: int) -> list[dict]:
    """Pending delete cards of this chat, as stored: the web app counts what
    each would delete and drops a single delete whose item is gone."""
    conn = db.get_connection()
    try:
        rows = conn.execute(
            """SELECT action, scope FROM pending_confirmations
                WHERE user_id = ? AND conversation_id = ? AND expires_at > ?
                ORDER BY action, rowid""",
            (user_id, conversation_id, int(time.time())),
        ).fetchall()
        return [{"action": row["action"], "scope": row["scope"]} for row in rows]
    finally:
        conn.close()


def dismiss(user_id: int, conversation_id: int, action: str, scope: str | None = None) -> bool:
    """Keep: drop the card (a single delete's by its scope) and delete nothing."""
    conn = db.get_connection()
    try:
        with conn:
            return conn.execute(
                f"""DELETE FROM pending_confirmations
                     WHERE user_id = ? AND conversation_id = ? AND action = ?
                       {'' if scope is None or action not in SINGLE else 'AND scope = ?'}""",
                (user_id, conversation_id, action,
                 *([] if scope is None or action not in SINGLE else [scope])),
            ).rowcount > 0
    finally:
        conn.close()
