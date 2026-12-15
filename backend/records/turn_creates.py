"""Creates keyed on a chat turn, and the lasting Undo cards (plan 2b, task 3).

`run_turn_create` is chat's, unchanged: a rerun of a turn (resend, edit,
regenerate) takes the same slots, so it returns items it made, revises one the
user has not changed since, or adds a new one. The turn's key ("turn:<hash>:
<slot>") is built by the LLM library from chat's turn seed.

Lasting cards (`reply_changes`) live here, next to the items they undo: every
write that changes or deletes an item drops its cards in its own transaction
(`drop_reply_changes`), so a card never writes back stale values. Chat's
conversation and message ids are plain numbers here (records calls nobody).
"""

from __future__ import annotations

import json
import logging
import time

from backend.records import items, store, tasks

logger = logging.getLogger(__name__)

# The cards a saved reply keeps: tool -> (kind, id field).
CHANGE_CARDS = {
    "update_note": ("note", "note_id"),
    "save_note": ("note", "note_id"),
    "update_memory": ("memory", "memory_id"),
    "save_memory": ("memory", "memory_id"),
    "update_task": ("task", "task_id"),
    "create_task": ("task", "task_id"),
}
# The create operation whose fields `_unchanged_since` compares, by kind.
_KIND_OPERATION = {"note": "save_note", "memory": "save_memory", "task": "create_task"}
_OPERATION_KIND = {"save_note": "note", "save_memory": "memory", "create_task": "task"}


def create_tables(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reply_changes (
            change_id       INTEGER PRIMARY KEY,
            user_id         INTEGER NOT NULL,
            conversation_id INTEGER NOT NULL,
            message_id      INTEGER NOT NULL,
            kind            TEXT NOT NULL CHECK (kind IN ('note','memory','task')),
            item_id         INTEGER NOT NULL,
            card_json       TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_reply_changes_item "
                 "ON reply_changes(user_id, kind, item_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_reply_changes_chat "
                 "ON reply_changes(user_id, conversation_id, message_id)")


drop_reply_changes = items.drop_reply_changes


def _turn_item(conn, operation: str, user_id: int, item_id) -> dict | None:
    """The current fields of the item a turn create made, or None if gone."""
    if operation == "create_task":
        row = conn.execute("SELECT * FROM tasks WHERE id = ? AND user_id = ?",
                           (item_id, user_id)).fetchone()
        return None if row is None else tasks._task_from_row(row)
    row = conn.execute(
        "SELECT title, content FROM items WHERE id = ? AND user_id = ? AND kind = ?",
        (item_id, user_id, _OPERATION_KIND[operation])).fetchone()
    return None if row is None else {
        "id": item_id, "title": row["title"], "content": row["content"], "created_at": ""}


def _unchanged_since(operation: str, stored: dict, current: dict) -> bool:
    """True if the user has not changed (or ticked) the item since it was stored."""
    if operation == "create_task":
        fields = ("title", "due_at_utc", "legacy_due_date")
        if current["completed"]:
            return False
    else:
        fields = ("title", "content")
    return all(stored.get(field) == current.get(field) for field in fields)


def _repeat_response(operation: str, stored: dict, current: dict) -> dict:
    """The stored response while the user has not touched the item, else its
    current values with `changed_since` (moved to the browser only)."""
    if _unchanged_since(operation, stored, current):
        return stored
    return {**current, "changed_since": True}


def _revise_turn_item(conn, operation: str, user_id: int, item_id: int, payload: dict,
                      timezone_name: str) -> dict:
    """Give the item the payload's values; the result keeps `before`, for Undo."""
    if operation == "create_task":
        result = tasks.edit_in_transaction(conn, user_id, item_id, payload["title"],
                                           payload["due_at_local"], timezone_name)
    else:
        result = items.update_in_transaction(conn, _OPERATION_KIND[operation], user_id,
                                             item_id, payload["title"], payload["content"])
    return {k: v for k, v in result.items() if k != "found"}


def turn_create(user_id: int, kind: str, key: str, fields: dict, claimed: list,
                timezone_name: str) -> dict:
    """One create keyed on a turn slot, for the web app's TurnCreate RPC."""
    if not isinstance(key, str) or not key.startswith(items.TURN_KEY_PREFIX) or not \
            key.rpartition(":")[2].isdigit() or len(key) > 128:
        raise store.InvalidInput("A turn key looks like turn:<hash>:<slot>.")
    if not isinstance(fields, dict):
        raise store.InvalidInput("Invalid request.")
    if kind == "task":
        request = tasks.create_request(user_id, fields.get("title", ""),
                                       fields.get("due_at_local", ""), timezone_name)
    elif kind in items.KINDS:
        request = items.save_request(kind, user_id, fields.get("title", ""),
                                     fields.get("content", ""))
    else:
        raise store.InvalidInput("The kind must be note, memory or task.")
    try:
        seen = {(str(operation), int(item_id)) for operation, item_id in claimed}
    except (TypeError, ValueError):
        raise store.InvalidInput("Invalid request.") from None
    outcome, item, used = run_turn_create(user_id, key, *request, seen, timezone_name)
    return {"outcome": outcome, "item": item, "used": used,
            "claimed": sorted([list(pair) for pair in seen], key=repr)}


# --------------------------------------------------------------------------- #
# Lasting cards
# --------------------------------------------------------------------------- #
def store_reply_changes(user_id: int, conversation_id: int, message_id: int, cards: list,
                        key: str) -> dict:
    """Keep a saved reply's update cards, once per key; an item keeps only its
    newest card, and only while it still holds `undo.after` (a task also not done)."""
    if not isinstance(cards, list) or not all(isinstance(c, dict) for c in cards):
        raise store.InvalidInput("Invalid request.")

    def execute(conn) -> dict:
        kept = 0
        for card in cards:
            try:
                kind, id_field = CHANGE_CARDS[card["tool"]]
                item_id = int(card["result"][id_field])
                after = card["result"]["undo"]["after"]
            except (KeyError, TypeError, ValueError):
                raise store.InvalidInput("Invalid request.") from None
            drop_reply_changes(conn, user_id, kind, item_id)
            operation = _KIND_OPERATION[kind]
            current = _turn_item(conn, operation, user_id, item_id)
            if current is None or not _unchanged_since(operation, after, current):
                continue
            conn.execute(
                """INSERT INTO reply_changes
                   (user_id, conversation_id, message_id, kind, item_id, card_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (user_id, conversation_id, message_id, kind, item_id, json.dumps(card)))
            kept += 1
        return {"kept": kept}

    return items.run_idempotent(user_id, key, "store_reply_changes",
                                {"conversation_id": conversation_id,
                                 "message_id": message_id, "cards": cards}, execute)


def list_reply_changes(user_id: int, conversation_id: int) -> dict[int, list[dict]]:
    """A conversation's update cards by message id, oldest first."""
    rows = store.read(lambda conn: conn.execute(
        """SELECT message_id, card_json FROM reply_changes
            WHERE user_id = ? AND conversation_id = ? ORDER BY change_id""",
        (user_id, conversation_id)).fetchall())
    cards: dict[int, list[dict]] = {}
    for row in rows:
        try:
            card = json.loads(row["card_json"])
        except ValueError as exc:
            # One bad row must not stop the conversation from loading.
            logger.warning("Skipped an unreadable change card: message %s, %s",
                           row["message_id"], type(exc).__name__)
            continue
        cards.setdefault(row["message_id"], []).append(card)
    return cards


def move_reply_changes(user_id: int, conversation_id: int, from_message_ids: list[int],
                       to_message_id: int) -> int:
    """An edit keeps the cards of the replies it removes on its new reply."""
    def work(conn):
        marks = ",".join("?" for _ in from_message_ids) or "NULL"
        return conn.execute(
            f"""UPDATE reply_changes SET message_id = ?
                 WHERE user_id = ? AND conversation_id = ? AND message_id IN ({marks})""",
            (to_message_id, user_id, conversation_id, *from_message_ids)).rowcount

    return items._write(work)


def drop_conversation_changes(user_id: int, conversation_id: int,
                              message_ids: list[int] | None = None) -> int:
    """Drop the cards of some replies, or (None) of the whole conversation."""
    def work(conn):
        if message_ids is None:
            return conn.execute(
                "DELETE FROM reply_changes WHERE user_id = ? AND conversation_id = ?",
                (user_id, conversation_id)).rowcount
        marks = ",".join("?" for _ in message_ids) or "NULL"
        return conn.execute(
            f"""DELETE FROM reply_changes WHERE user_id = ? AND conversation_id = ?
                 AND message_id IN ({marks})""",
            (user_id, conversation_id, *message_ids)).rowcount

    return items._write(work)


def run_turn_create(
    user_id: int,
    key: str,
    operation: str,
    payload: dict,
    execute,
    claimed: set,
    timezone_name: str = "UTC",
) -> tuple[str, dict, str]:
    """Run a create keyed on a turn slot ("turn:<turn>:<slot>", gemini_chat).

    A rerun of a turn (resend, edit, regenerate) takes the same slots, so it
    must not add its items again, nor overwrite anything the user kept:
    1. A slot of this turn and tool that stored the same values, whose item
       still exists and was not returned this turn, is returned as it is.
    2. Else this slot's item is revised to the new values, only if it still
       exists, the user has not changed (or ticked) it since, and it was not
       returned this turn. The response keeps `before`, for an Undo card.
    3. Else a new item is made at the next free slot.
    `claimed` holds (operation, id) of the items this turn returned; the one
    returned here is added. Returns (outcome, response, key used), outcome
    being "repeated", "revised" or "created".
    """
    prefix, _, slot_text = key.rpartition(":")
    prefix += ":"
    slot = int(slot_text)
    payload_hash = items._payload_hash(payload)

    conn = store.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            rows = conn.execute(
                """SELECT idempotency_key, operation, payload_hash, status,
                          response_json
                     FROM api_idempotency
                    WHERE user_id = ? AND idempotency_key >= ?
                      AND idempotency_key < ?""",
                (user_id, prefix, prefix[:-1] + ";"),
            ).fetchall()
            by_slot = {}
            for row in rows:
                tail = row["idempotency_key"][len(prefix):]
                if tail.isdigit():
                    by_slot[int(tail)] = row

            def usable(row):
                """The stored response if its item exists and is unclaimed."""
                if row["status"] != "completed" or row["operation"] != operation:
                    return None, None
                stored = json.loads(row["response_json"])
                if (operation, stored.get("id")) in claimed:
                    return None, None
                return stored, _turn_item(conn, operation, user_id, stored.get("id"))

            def keep(stored, at):
                claimed.add((operation, stored.get("id")))
                return stored, f"{prefix}{at}"

            # 1. The same values stored on any slot: this slot first.
            own = by_slot.get(slot)
            if (own is not None and own["status"] == "completed"
                    and own["operation"] == operation
                    and own["payload_hash"] == payload_hash):
                stored = json.loads(own["response_json"])
                current = _turn_item(conn, operation, user_id, stored.get("id"))
                if current is not None:
                    keep(stored, slot)
                    return ("repeated", _repeat_response(operation, stored, current),
                            f"{prefix}{slot}")
            for at in sorted(by_slot):
                row = by_slot[at]
                if row["payload_hash"] != payload_hash:
                    continue
                stored, current = usable(row)
                if current is not None:
                    keep(stored, at)
                    return ("repeated", _repeat_response(operation, stored, current),
                            f"{prefix}{at}")

            # 2. This slot's item, if the user has not changed it since.
            target = slot
            if own is not None:
                stored, current = usable(own)
                if current is not None and _unchanged_since(operation, stored, current):
                    response = _revise_turn_item(
                        conn, operation, user_id, stored["id"], payload, timezone_name)
                    saved = {k: v for k, v in response.items() if k != "before"}
                    conn.execute(
                        """UPDATE api_idempotency
                              SET payload_hash = ?, response_json = ?, updated_at = ?
                            WHERE user_id = ? AND idempotency_key = ?""",
                        (payload_hash, json.dumps(saved, sort_keys=True), now,
                         user_id, own["idempotency_key"]),
                    )
                    claimed.add((operation, response["id"]))
                    return "revised", response, own["idempotency_key"]
                gone = (own["status"] == "completed" and stored is not None
                        and current is None)
                if not gone:
                    # 3. Kept by the user or by this turn: a new slot.
                    target = max(by_slot) + 1

            response = execute(conn)
            if not isinstance(response, dict):
                raise TypeError("Idempotent mutation responses must be dictionaries.")
            conn.execute(
                """INSERT OR REPLACE INTO api_idempotency
                       (user_id, idempotency_key, operation, payload_hash,
                        status, response_json, lease_until, created_at, updated_at)
                   VALUES (?, ?, ?, ?, 'completed', ?, 0, ?, ?)""",
                (user_id, f"{prefix}{target}", operation, payload_hash,
                 json.dumps(response, sort_keys=True), now, now),
            )
            return ("created", *keep(response, target))
    finally:
        conn.close()
