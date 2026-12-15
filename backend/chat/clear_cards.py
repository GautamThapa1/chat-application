"""Delete cards: clearing notes, tasks, tracker records, memories or the
journal, or deleting one note, task or memory, waits for the user.

A delete tool only records a pending request (pending_confirmations, 10
minutes, single use). The browser shows it as a card; the user's "Delete all"
or "Delete" confirms it over an authenticated HTTP route, which the model
cannot reach. `scope` narrows the request and is stored with it: a tracker
category for a clear (one card per chat and action), the item's id for a
single delete (one card per item). Confirming names the card but cannot widen it.
"""

import secrets
import time

from backend.chat import db, journal, memory_store, records_client, text_items, trackers

# action -> (the delete-all that runs on confirm, what it deletes)
ACTIONS = {
    "clear_notes": db.clear_notes_idempotent,
    "clear_tasks": db.clear_tasks_idempotent,
    "clear_trackers": trackers.clear_records_idempotent,
    "clear_memories": memory_store.clear_memories_idempotent,
    "clear_journal": journal.clear_entries_idempotent,
}


# action -> (item kind, how one is deleted inside a transaction)
SINGLE = {
    "delete_note": "note",
    "delete_memory": "memory",
    "delete_task": "task",
}


def _delete_one(action: str):
    """The delete that runs when the user presses Delete on a single card."""
    def run(user_id: int, idempotency_key: str, *, confirmation) -> dict:
        def execute(conn) -> dict:
            item_id = int(db._consume_confirmation(conn, user_id, action, confirmation))
            if action == "delete_task":
                done = db.delete_task_in_transaction(conn, user_id, item_id)
            else:
                kind = text_items.KINDS[SINGLE[action]]
                done = text_items.delete_in_transaction(conn, kind, user_id, item_id)
            return {"deleted_count": 1 if done["success"] else 0}

        return db.run_idempotent_request(user_id, idempotency_key, f"confirm_{action}", {}, execute)
    return run


ACTIONS.update({action: _delete_one(action) for action in SINGLE})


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


def _title(conn, user_id: int, action: str, scope: str) -> str | None:
    """The title of the item a single delete is for, or None if it is gone."""
    if action == "delete_task":
        row = conn.execute("SELECT title FROM tasks WHERE id = ? AND user_id = ?",
                           (int(scope), user_id)).fetchone()
    else:
        row = conn.execute("SELECT title FROM items WHERE id = ? AND user_id = ? AND kind = ?",
                           (int(scope), user_id, SINGLE[action])).fetchone()
    return row["title"] if row else None


def _count(conn, user_id: int, action: str, scope: str) -> int:
    if action == "clear_notes":
        sql, params = "SELECT COUNT(*) FROM items WHERE user_id = ? AND kind = 'note'", [user_id]
    elif action == "clear_tasks":
        sql, params = "SELECT COUNT(*) FROM tasks WHERE user_id = ?", [user_id]
    elif action == "clear_memories":
        sql, params = "SELECT COUNT(*) FROM items WHERE user_id = ? AND kind = 'memory'", [user_id]
    elif action == "clear_journal":  # journal and trackers live in records
        return records_client.client().journal_page(user_id, 1, 0)[1]
    else:
        return records_client.client().tracker_list(user_id, category=scope, limit=1)[1]
    return conn.execute(sql, params).fetchone()[0]


ITEM_ACTIONS = frozenset({"clear_notes", "clear_tasks", "clear_memories",
                          "delete_note", "delete_task", "delete_memory"})


def list_cards(user_id: int, conversation_id: int, items_unread: bool = False) -> list[dict]:
    """Pending delete cards of this chat: how many each would delete now, and
    a single delete's item title. A single delete whose item is gone is dropped.
    With `items_unread`, note, memory and task cards come back as stored."""
    conn = db.get_connection()
    try:
        rows = conn.execute(
            """SELECT action, scope FROM pending_confirmations
                WHERE user_id = ? AND conversation_id = ? AND expires_at > ?
                ORDER BY action, rowid""",
            (user_id, conversation_id, int(time.time())),
        ).fetchall()
        cards = []
        for row in rows:
            action, scope = row["action"], row["scope"]
            if items_unread and action in ITEM_ACTIONS:
                cards.append({"action": action, "scope": scope, "count": 0, "title": ""})
            elif action in SINGLE:
                title = _title(conn, user_id, action, scope)
                if title is not None:
                    cards.append({"action": action, "scope": scope, "count": 1, "title": title})
            else:
                cards.append({"action": action, "scope": scope,
                              "count": _count(conn, user_id, action, scope)})
        return cards
    finally:
        conn.close()


def confirm(user_id: int, conversation_id: int, action: str, scope: str = "") -> dict:
    """Run a pending delete once; db.ConfirmationInvalid if there is none.

    A delete-all has one card per action, so `scope` is not needed; a single
    delete is picked by its scope, the item's id."""
    if action not in ACTIONS:
        raise ValueError(f"Unknown delete card: {action}.")
    confirmation = (conversation_id, None, scope) if action in SINGLE else (conversation_id, None)
    result = ACTIONS[action](user_id, secrets.token_urlsafe(24), confirmation=confirmation)
    return {"action": action, "scope": scope if action in SINGLE else result.get("category", ""),
            "deleted_count": result["deleted_count"]}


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
