"""Tracker records (amounts with a unit, category and date), their drafts and totals.

A record is a `tracker_records` row plus 1-3 `tracker_amounts` rows, one per
unit, stored as exact hundredths. Nothing creates or changes a record except a
confirmed draft or the user's own edit or delete from the sidebar (never the
model). Totals are SQL sums. Every query filters by `user_id`.
"""

import hashlib
import json
import logging
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

from backend.service import db
from backend.service.tracker_units import (
    CATEGORIES, MAX_AMOUNT, MAX_AMOUNTS, MAX_NOTE_CHARS, UNITS,
)

logger = logging.getLogger(__name__)

DRAFT_TTL_SECONDS = 24 * 3600
MAX_LISTED_RECORDS = 10
_UNIT_LIST = ", ".join(f"'{unit}'" for unit in UNITS)
_CATEGORY_LIST = ", ".join(f"'{name}'" for name in CATEGORIES)


def create_tables(conn) -> None:
    """Create the tracker tables inside init_db()'s transaction."""
    # conversation_id has no foreign key: a record outlives the chat it came from.
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS tracker_records (
            record_id       INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            category        TEXT NOT NULL CHECK (category IN ({_CATEGORY_LIST})),
            event_date      TEXT NOT NULL,
            note            TEXT NOT NULL DEFAULT '',
            conversation_id INTEGER,
            source_hash     TEXT NOT NULL DEFAULT '',
            created_at      INTEGER NOT NULL
        )
    """)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS tracker_amounts (
            record_id   INTEGER NOT NULL
                        REFERENCES tracker_records(record_id) ON DELETE CASCADE,
            unit        TEXT NOT NULL CHECK (unit IN ({_UNIT_LIST})),
            amount_x100 INTEGER NOT NULL CHECK (amount_x100 > 0),
            PRIMARY KEY (record_id, unit)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS tracker_records_by_date
            ON tracker_records(user_id, event_date)
    """)
    # The first drafts table allowed only create and edit in a CHECK, which
    # SQLite cannot alter in place: it is rebuilt with delete (rows and ids
    # kept). Nothing references this table.
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'tracker_drafts'"
    ).fetchone()
    migrate = row is not None and "'delete'" not in row[0]
    if migrate:
        logger.info("Migrating table tracker_drafts: adding delete drafts (rows kept)")
        conn.execute("ALTER TABLE tracker_drafts RENAME TO tracker_drafts_old")
    # A record waiting for the user's Save. `amounts` is JSON: drafts are never summed.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tracker_drafts (
            draft_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL,
            conversation_id INTEGER NOT NULL,
            action          TEXT NOT NULL CHECK (action IN ('create', 'edit', 'delete')),
            record_id       INTEGER REFERENCES tracker_records(record_id) ON DELETE CASCADE,
            base_version    TEXT NOT NULL DEFAULT '',
            category        TEXT NOT NULL,
            event_date      TEXT NOT NULL,
            note            TEXT NOT NULL DEFAULT '',
            amounts         TEXT NOT NULL,
            source_hash     TEXT NOT NULL DEFAULT '',
            anchor          INTEGER NOT NULL DEFAULT 0,
            expires_at      INTEGER NOT NULL,
            created_at      INTEGER NOT NULL,
            FOREIGN KEY (conversation_id, user_id)
                REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE
        )
    """)
    if migrate:
        conn.execute("INSERT INTO tracker_drafts SELECT * FROM tracker_drafts_old")
        # Keep the AUTOINCREMENT counter so a draft id is never reused.
        seq = conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = 'tracker_drafts_old'").fetchone()
        if seq is not None:
            updated = conn.execute(
                "UPDATE sqlite_sequence SET seq = MAX(seq, ?) WHERE name = 'tracker_drafts'",
                (seq[0],)).rowcount
            if not updated:
                conn.execute(
                    "INSERT INTO sqlite_sequence (name, seq) VALUES ('tracker_drafts', ?)",
                    (seq[0],))
        conn.execute("DROP TABLE tracker_drafts_old")


def _read(work):
    conn = db.get_connection()
    try:
        return work(conn)
    finally:
        conn.close()


def _write(work):
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return work(conn)
    finally:
        conn.close()


def validate(fields: dict) -> dict:
    """The clean fields of a record, or db.InvalidInput."""
    category = str(fields.get("category") or "").strip().lower()
    if category not in CATEGORIES:
        raise db.InvalidInput(f"The category must be one of: {', '.join(CATEGORIES)}.")
    event_date = str(fields.get("event_date") or "")
    try:
        date.fromisoformat(event_date)
    except ValueError:
        raise db.InvalidInput("The date must be YYYY-MM-DD.") from None
    note = " ".join(str(fields.get("note") or "").split())
    if len(note) > MAX_NOTE_CHARS:
        raise db.InvalidInput(f"The note can have at most {MAX_NOTE_CHARS} characters.")
    amounts = fields.get("amounts")
    if not isinstance(amounts, list) or not 1 <= len(amounts) <= MAX_AMOUNTS:
        raise db.InvalidInput(f"A record needs 1 to {MAX_AMOUNTS} amounts.")
    clean = {}
    for item in amounts:
        unit = item.get("unit") if isinstance(item, dict) else None
        if unit not in UNITS:
            raise db.InvalidInput(f"Unit must be one of: {', '.join(UNITS)}.")
        if unit in clean:
            raise db.InvalidInput("Each amount in a record needs a different unit.")
        x100 = item.get("amount_x100")
        if type(x100) is not int or not 0 < x100 <= MAX_AMOUNT * 100:
            raise db.InvalidInput("An amount must be more than 0 and at most 1,000,000,000.")
        clean[unit] = x100
    return {
        "category": category, "event_date": event_date, "note": note,
        "amounts": [{"unit": unit, "amount_x100": clean[unit]} for unit in UNITS
                    if unit in clean],
    }


def _record(conn, user_id: int, record_id: int) -> dict | None:
    row = conn.execute(
        "SELECT * FROM tracker_records WHERE record_id = ? AND user_id = ?",
        (record_id, user_id),
    ).fetchone()
    if row is None:
        return None
    amounts = conn.execute(
        "SELECT unit, amount_x100 FROM tracker_amounts WHERE record_id = ?", (record_id,)
    ).fetchall()
    order = {unit: index for index, unit in enumerate(UNITS)}
    return {
        "record_id": row["record_id"], "category": row["category"],
        "event_date": row["event_date"], "note": row["note"],
        "conversation_id": row["conversation_id"], "source_hash": row["source_hash"],
        "created_at": row["created_at"],
        "amounts": sorted(({"unit": a["unit"], "amount_x100": a["amount_x100"]}
                           for a in amounts), key=lambda a: order[a["unit"]]),
    }


def _fields(item: dict) -> dict:
    return {name: item[name] for name in ("category", "event_date", "note", "amounts")}


def _version(record: dict) -> str:
    return json.dumps(_fields(record), sort_keys=True)


def _draft(conn, row) -> dict:
    draft = {name: row[name] for name in (
        "draft_id", "conversation_id", "action", "record_id", "category", "event_date",
        "note", "source_hash", "created_at")}
    draft["amounts"] = json.loads(row["amounts"])
    if row["action"] == "edit":
        record = _record(conn, row["user_id"], row["record_id"])
        draft["before"] = record and _fields(record)
    return draft


_PENDING = "SELECT * FROM tracker_drafts WHERE user_id = ? AND expires_at > ?"


def get_record(user_id: int, record_id: int) -> dict | None:
    return _read(lambda conn: _record(conn, user_id, record_id))


def create_draft(
    user_id: int,
    conversation_id: int,
    action: str,
    fields: dict,
    record_id: int | None = None,
    source_hash: str = "",
    anchor: int = 0,
) -> dict:
    """A pending draft. An `edit` or `delete` draft keeps the record's version,
    so a stale card cannot overwrite or delete a newer change. A `delete`
    draft takes its fields from the record, to show what will go."""
    clean = validate(fields) if action != "delete" else None

    def work(conn):
        nonlocal clean
        now = int(time.time())
        conn.execute("DELETE FROM tracker_drafts WHERE expires_at <= ?", (now,))
        version = ""
        if action in ("edit", "delete"):
            record = _record(conn, user_id, record_id)
            if record is None:
                raise db.InvalidInput("That record was not found.")
            version = _version(record)
            if action == "delete":
                clean = _fields(record)
        draft_id = conn.execute(
            """INSERT INTO tracker_drafts (user_id, conversation_id, action, record_id,
                   base_version, category, event_date, note, amounts, source_hash,
                   anchor, expires_at, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, conversation_id, action,
             record_id if action in ("edit", "delete") else None,
             version, clean["category"], clean["event_date"], clean["note"],
             json.dumps(clean["amounts"]), source_hash, anchor,
             now + DRAFT_TTL_SECONDS, now),
        ).lastrowid
        return _draft(conn, conn.execute(
            "SELECT * FROM tracker_drafts WHERE draft_id = ?", (draft_id,)).fetchone())

    return _write(work)


def update_draft(user_id: int, draft_id: int, fields: dict) -> dict | None:
    """Replace a pending draft's fields (a correction); None if it is gone."""
    clean = validate(fields)

    def work(conn):
        now = int(time.time())
        changed = conn.execute(
            """UPDATE tracker_drafts SET category = ?, event_date = ?, note = ?,
                   amounts = ?, expires_at = ?
                WHERE draft_id = ? AND user_id = ? AND expires_at > ?""",
            (clean["category"], clean["event_date"], clean["note"],
             json.dumps(clean["amounts"]), now + DRAFT_TTL_SECONDS, draft_id, user_id, now),
        ).rowcount
        if not changed:
            return None
        return _draft(conn, conn.execute(
            "SELECT * FROM tracker_drafts WHERE draft_id = ?", (draft_id,)).fetchone())

    return _write(work)


def list_drafts(user_id: int, conversation_id: int) -> list[dict]:
    def work(conn):
        rows = conn.execute(
            _PENDING + " AND conversation_id = ? ORDER BY draft_id",
            (user_id, int(time.time()), conversation_id),
        ).fetchall()
        return [_draft(conn, row) for row in rows]

    return _read(work)


def _refuse_future(user_id: int, event_date: str) -> None:
    today = datetime.now(ZoneInfo(db.get_user_timezone(user_id))).date()
    if date.fromisoformat(event_date) > today:
        raise db.InvalidInput("A record's date cannot be in the future.")


def confirm_draft(user_id: int, draft_id: int, edits: dict | None = None) -> dict | None:
    """Apply a pending draft exactly once; None if there is no such draft."""
    if edits:
        _refuse_future(user_id, validate(edits)["event_date"])

    def work(conn):
        row = conn.execute(
            _PENDING + " AND draft_id = ?", (user_id, int(time.time()), draft_id)
        ).fetchone()
        if row is None:
            return None
        record_id = row["record_id"]
        if row["action"] == "delete":
            record = _record(conn, user_id, record_id)
            if record is None or _version(record) != row["base_version"]:
                raise db.InvalidInput("This record changed after the card was made. Ask again.")
            conn.execute("DELETE FROM tracker_records WHERE record_id = ? AND user_id = ?",
                         (record_id, user_id))  # its amounts go with it (cascade)
            conn.execute("DELETE FROM tracker_drafts WHERE draft_id = ?", (draft_id,))
            return {"action": "delete", "record_id": record_id, **_fields(record)}
        clean = validate(edits or _draft(conn, row))
        if row["action"] == "edit":
            record = _record(conn, user_id, record_id)
            if record is None or _version(record) != row["base_version"]:
                raise db.InvalidInput("This record changed after the card was made. Ask again.")
            _apply_edit(conn, user_id, record_id, clean)
            conn.execute("DELETE FROM tracker_drafts WHERE draft_id = ?", (draft_id,))
            return {"action": "edit", "record_id": record_id, **clean}
        record_id = conn.execute(
            """INSERT INTO tracker_records (user_id, category, event_date, note,
                   conversation_id, source_hash, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (user_id, clean["category"], clean["event_date"], clean["note"],
             row["conversation_id"], row["source_hash"], int(time.time())),
        ).lastrowid
        conn.executemany(
            "INSERT INTO tracker_amounts (record_id, unit, amount_x100) VALUES (?, ?, ?)",
            [(record_id, a["unit"], a["amount_x100"]) for a in clean["amounts"]],
        )
        conn.execute("DELETE FROM tracker_drafts WHERE draft_id = ?", (draft_id,))
        return {"action": row["action"], "record_id": record_id, **clean}

    return _write(work)


def _apply_edit(conn, user_id: int, record_id: int, clean: dict) -> None:
    conn.execute(
        """UPDATE tracker_records SET category = ?, event_date = ?, note = ?
            WHERE record_id = ? AND user_id = ?""",
        (clean["category"], clean["event_date"], clean["note"], record_id, user_id),
    )
    conn.execute("DELETE FROM tracker_amounts WHERE record_id = ?", (record_id,))
    conn.executemany(
        "INSERT INTO tracker_amounts (record_id, unit, amount_x100) VALUES (?, ?, ?)",
        [(record_id, a["unit"], a["amount_x100"]) for a in clean["amounts"]],
    )


STALE_RECORD = "This record changed since you opened it. The list now shows the latest version."


def update_record(user_id: int, record_id: int, fields: dict, version: str) -> dict | None:
    """The user's own edit from the sidebar; None if there is no such record.

    Refused if the record changed since `version` was read, unless it already
    holds exactly these fields (a retried request)."""
    clean = validate(fields)
    _refuse_future(user_id, clean["event_date"])

    def work(conn):
        record = _record(conn, user_id, record_id)
        if record is None:
            return None
        if _fields(record) == clean:
            return record
        if version_of(record) != version:
            raise db.StaleVersion(STALE_RECORD)
        _apply_edit(conn, user_id, record_id, clean)
        return _record(conn, user_id, record_id)

    return _write(work)


def delete_record(user_id: int, record_id: int, version: str) -> bool:
    """The user's own delete from the sidebar; False if there is no such record."""
    def work(conn):
        record = _record(conn, user_id, record_id)
        if record is None:
            return False
        if version_of(record) != version:
            raise db.StaleVersion(STALE_RECORD)
        conn.execute("DELETE FROM tracker_records WHERE record_id = ? AND user_id = ?",
                     (record_id, user_id))  # its amounts go with it (cascade)
        return True

    return _write(work)


def version_of(record: dict) -> str:
    """The opaque version the browser sends back with an edit or delete."""
    return hashlib.sha256(_version(record).encode("utf-8", "surrogatepass")).hexdigest()


def dismiss_draft(user_id: int, draft_id: int) -> bool:
    return _write(lambda conn: conn.execute(
        "DELETE FROM tracker_drafts WHERE draft_id = ? AND user_id = ?", (draft_id, user_id)
    ).rowcount > 0)


def drop_drafts_from(
    conn, user_id: int, conversation_id: int, anchor: int, keep: list[int] | None = None
) -> None:
    """Drop drafts of turns built on message `anchor` or later: history lost them."""
    kept = list(keep or [])
    marks = ",".join("?" for _ in kept)
    conn.execute(
        f"""DELETE FROM tracker_drafts
             WHERE user_id = ? AND conversation_id = ? AND anchor >= ?
               {f'AND draft_id NOT IN ({marks})' if kept else ''}""",
        (user_id, conversation_id, anchor, *kept),
    )


def recent_drafts_and_records(
    user_id: int, conversation_id: int, source_hash: str, since: int
) -> list[dict]:
    """Pending drafts made from the same message in this chat (any age: they are
    still waiting), and records saved from it since `since`."""
    def work(conn):
        found = [
            {"kind": "draft", **_draft(conn, row)}
            for row in conn.execute(
                _PENDING + " AND conversation_id = ? AND source_hash = ?",
                (user_id, int(time.time()), conversation_id, source_hash),
            ).fetchall()
        ]
        for row in conn.execute(
            """SELECT record_id FROM tracker_records
                WHERE user_id = ? AND conversation_id = ? AND source_hash = ?
                  AND created_at >= ?""",
            (user_id, conversation_id, source_hash, since),
        ).fetchall():
            found.append({"kind": "record", **_record(conn, user_id, row["record_id"])})
        return found

    return _read(work)


def clear_records_idempotent(
    user_id: int, idempotency_key: str, *, confirmation: tuple[int, str] | None = None,
) -> dict:
    """Delete all the user's records, or one category's, after the typed phrase.

    The category comes from the confirmation, never from the confirming call.
    """
    if confirmation is None or not idempotency_key:
        raise ValueError("Clearing records needs a confirmation and an idempotency key.")

    def execute(conn) -> dict:
        category = db._consume_confirmation(conn, user_id, "clear_trackers", confirmation)
        deleted = conn.execute(
            f"""DELETE FROM tracker_records WHERE user_id = ?
                 {'AND category = ?' if category else ''}""",
            (user_id, *([category] if category else [])),
        ).rowcount  # amounts and edit or delete drafts go with them (cascade)
        return {"deleted_count": deleted, "category": category}

    return db.run_idempotent_request(
        user_id, idempotency_key, "clear_tracker_records", {}, execute)


MAX_LISTED = 50


def list_records(user_id: int, start: date | None = None, end: date | None = None,
                 category: str = "") -> list[dict]:
    """The user's records, newest first, at most MAX_LISTED, for picking one."""
    where, params = ["user_id = ?"], [user_id]
    if start is not None:
        where.append("event_date >= ?")
        params.append(start.isoformat())
    if end is not None:
        where.append("event_date <= ?")
        params.append(end.isoformat())
    if category:
        where.append("category = ?")
        params.append(category)

    def work(conn):
        rows = conn.execute(
            f"""SELECT record_id FROM tracker_records WHERE {' AND '.join(where)}
                 ORDER BY event_date DESC, record_id DESC LIMIT ?""",
            (*params, MAX_LISTED),
        ).fetchall()
        return [{"record_id": row["record_id"], **_fields(_record(conn, user_id, row["record_id"]))}
                for row in rows]

    return _read(work)


def list_records_page(user_id: int, limit: int = 20, offset: int = 0) -> tuple[list[dict], int]:
    """A page of the user's records, newest first, and how many there are."""
    if not 1 <= limit <= 100:
        raise db.InvalidInput("Limit must be between 1 and 100.")
    if offset < 0:
        raise db.InvalidInput("Offset cannot be negative.")

    def work(conn):
        ids = [row["record_id"] for row in conn.execute(
            """SELECT record_id FROM tracker_records WHERE user_id = ?
                ORDER BY event_date DESC, record_id DESC LIMIT ? OFFSET ?""",
            (user_id, limit, offset),
        )]
        total = conn.execute(
            "SELECT COUNT(*) FROM tracker_records WHERE user_id = ?", (user_id,)
        ).fetchone()[0]
        return [_record(conn, user_id, record_id) for record_id in ids], total

    return _read(work)


def newest_record_from(user_id: int, conversation_id: int) -> dict | None:
    """The newest record saved from this chat, for a correction after saving."""
    def work(conn):
        row = conn.execute(
            """SELECT record_id FROM tracker_records
                WHERE user_id = ? AND conversation_id = ?
                ORDER BY record_id DESC LIMIT 1""",
            (user_id, conversation_id),
        ).fetchone()
        return row and _record(conn, user_id, row["record_id"])

    return _read(work)


def totals(
    user_id: int, start: date | None, end: date | None, category: str = "", unit: str = ""
) -> dict:
    """Sums per unit and per category, the number of records, and the newest
    records (at most 10). Amounts of different units are never added."""
    where = ["r.user_id = ?"]
    params: list = [user_id]
    if start is not None:
        where.append("r.event_date >= ?")
        params.append(start.isoformat())
    if end is not None:
        where.append("r.event_date <= ?")
        params.append(end.isoformat())
    if category:
        where.append("r.category = ?")
        params.append(category)
    if unit:
        where.append("""EXISTS (SELECT 1 FROM tracker_amounts u
                                 WHERE u.record_id = r.record_id AND u.unit = ?)""")
        params.append(unit)
    match = " AND ".join(where)

    def work(conn):
        sums = conn.execute(
            f"""SELECT a.unit, SUM(a.amount_x100) AS total
                  FROM tracker_records r JOIN tracker_amounts a ON a.record_id = r.record_id
                 WHERE {match} {'AND a.unit = ?' if unit else ''}
                 GROUP BY a.unit""",
            (*params, *([unit] if unit else [])),
        ).fetchall()
        ids = [row["record_id"] for row in conn.execute(
            f"""SELECT r.record_id FROM tracker_records r WHERE {match}
                 ORDER BY r.event_date DESC, r.record_id DESC""",
            params,
        ).fetchall()]
        by_unit = {row["unit"]: row["total"] for row in sums}
        per_category: dict[str, dict] = {}
        for row in conn.execute(
            f"""SELECT r.category, COUNT(*) AS n FROM tracker_records r
                 WHERE {match} GROUP BY r.category""", params,
        ).fetchall():
            per_category[row["category"]] = {"count": row["n"], "by_unit": {}}
        for row in conn.execute(
            f"""SELECT r.category, a.unit, SUM(a.amount_x100) AS total
                  FROM tracker_records r JOIN tracker_amounts a ON a.record_id = r.record_id
                 WHERE {match} {'AND a.unit = ?' if unit else ''}
                 GROUP BY r.category, a.unit""",
            (*params, *([unit] if unit else [])),
        ).fetchall():
            per_category[row["category"]]["by_unit"][row["unit"]] = row["total"]
        for found in per_category.values():
            found["by_unit"] = {u: found["by_unit"][u] for u in UNITS if u in found["by_unit"]}
        return {
            "by_unit": {u: by_unit[u] for u in UNITS if u in by_unit},
            "by_category": {c: per_category[c] for c in CATEGORIES if c in per_category},
            "count": len(ids),
            "records": [_record(conn, user_id, record_id)
                        for record_id in ids[:MAX_LISTED_RECORDS]],
        }

    return _read(work)
