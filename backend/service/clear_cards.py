"""Delete-all cards: clearing notes, tasks, tracker records, memories or the
journal waits for the user.

A clear tool only records a pending request (pending_confirmations, one per
chat and action, 10 minutes). The browser shows it as a card; the user's
"Delete all" confirms it over an authenticated HTTP route, which the model
cannot reach. A tracker clear may be for one category (`scope`), stored with
the request, so confirming cannot widen it.
"""

import secrets
import time

from backend.service import db, journal, memory_store, trackers

# action -> (the delete-all that runs on confirm, what it deletes)
ACTIONS = {
    "clear_notes": db.clear_notes_idempotent,
    "clear_tasks": db.clear_tasks_idempotent,
    "clear_trackers": trackers.clear_records_idempotent,
    "clear_memories": memory_store.clear_memories_idempotent,
    "clear_journal": journal.clear_entries_idempotent,
}


def request(user_id: int, conversation_id: int, action: str, scope: str = "",
            ttl_seconds: int = db.CONFIRMATION_TTL_SECONDS) -> None:
    """Ask for this delete-all with a card (a new request replaces an older one)."""
    if action not in ACTIONS:
        raise ValueError(f"Unknown delete-all: {action}.")
    db.create_pending_confirmation(
        user_id, conversation_id, action, secrets.token_urlsafe(16),
        ttl_seconds=ttl_seconds, scope=scope)


def _count(conn, user_id: int, action: str, scope: str) -> int:
    if action == "clear_notes":
        sql, params = "SELECT COUNT(*) FROM items WHERE user_id = ? AND kind = 'note'", [user_id]
    elif action == "clear_tasks":
        sql, params = "SELECT COUNT(*) FROM tasks WHERE user_id = ?", [user_id]
    elif action in ("clear_memories", "clear_journal"):
        kind = "memory" if action == "clear_memories" else "journal"
        sql, params = "SELECT COUNT(*) FROM items WHERE user_id = ? AND kind = ?", [user_id, kind]
    else:
        sql, params = "SELECT COUNT(*) FROM tracker_records WHERE user_id = ?", [user_id]
        if scope:
            sql, params = sql + " AND category = ?", [user_id, scope]
    return conn.execute(sql, params).fetchone()[0]


def list_cards(user_id: int, conversation_id: int) -> list[dict]:
    """Pending delete-alls of this chat, with how many each would delete now."""
    conn = db.get_connection()
    try:
        rows = conn.execute(
            """SELECT action, scope FROM pending_confirmations
                WHERE user_id = ? AND conversation_id = ? AND expires_at > ?
                ORDER BY action""",
            (user_id, conversation_id, int(time.time())),
        ).fetchall()
        return [{"action": row["action"], "scope": row["scope"],
                 "count": _count(conn, user_id, row["action"], row["scope"])}
                for row in rows]
    finally:
        conn.close()


def confirm(user_id: int, conversation_id: int, action: str) -> dict:
    """Run a pending delete-all once; db.ConfirmationInvalid if there is none."""
    if action not in ACTIONS:
        raise ValueError(f"Unknown delete-all: {action}.")
    result = ACTIONS[action](
        user_id, secrets.token_urlsafe(24), confirmation=(conversation_id, None))
    return {"action": action, "scope": result.get("category", ""),
            "deleted_count": result["deleted_count"]}


def dismiss(user_id: int, conversation_id: int, action: str) -> bool:
    conn = db.get_connection()
    try:
        with conn:
            return conn.execute(
                """DELETE FROM pending_confirmations
                    WHERE user_id = ? AND conversation_id = ? AND action = ?""",
                (user_id, conversation_id, action),
            ).rowcount > 0
    finally:
        conn.close()
