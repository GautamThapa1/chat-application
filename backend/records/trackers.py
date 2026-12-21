"""Tracker records in records: amounts with a unit, a category and a date.

A record is a `tracker_records` row plus 1-3 `tracker_amounts` rows, one per
unit, stored as exact hundredths. Totals are SQL sums per unit: amounts of
different units are never added together. Every query is scoped by user_id
and every write takes an idempotency key.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

from backend.records import store

# Kept in step with backend/llm/tracker_units.py, which records may not import.
UNITS = ("npr", "usd", "km", "min", "pages", "count")
# A query-only name for both currencies (a "how much did I spend" question).
MONEY_UNITS = ("npr", "usd")
CATEGORIES = (
    "food", "transport", "shopping", "bills", "health", "entertainment",
    "workout", "reading", "other",
)
MAX_AMOUNTS = 3
MAX_AMOUNT_X100 = 1_000_000_000 * 100
MAX_NOTE_CHARS = 200
MAX_LISTED = 50
MAX_TOTALS_RECORDS = 10
STALE_RECORD = "This record changed since you opened it. The list now shows the latest version."
_UNIT_LIST = ", ".join(f"'{unit}'" for unit in UNITS)
_CATEGORY_LIST = ", ".join(f"'{name}'" for name in CATEGORIES)


def create_tables(conn) -> None:
    # conversation_id has no foreign key: a record outlives the chat it came from.
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS tracker_records (
            record_id       INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL,
            category        TEXT NOT NULL CHECK (category IN ({_CATEGORY_LIST})),
            event_date      TEXT NOT NULL,
            note            TEXT NOT NULL DEFAULT '',
            conversation_id INTEGER,
            source_hash     TEXT NOT NULL DEFAULT '',
            created_at      INTEGER NOT NULL
        )
    """)
    # The unit CHECK cannot be altered in place: a table made before npr and usd
    # (it allowed "money") is rebuilt, its rows kept, "money" read as npr.
    old = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' "
                       "AND name = 'tracker_amounts'").fetchone()
    migrate = old is not None and "'npr'" not in old[0]
    if migrate:
        conn.execute("ALTER TABLE tracker_amounts RENAME TO tracker_amounts_old")
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS tracker_amounts (
            record_id   INTEGER NOT NULL
                        REFERENCES tracker_records(record_id) ON DELETE CASCADE,
            unit        TEXT NOT NULL CHECK (unit IN ({_UNIT_LIST})),
            amount_x100 INTEGER NOT NULL CHECK (amount_x100 > 0),
            PRIMARY KEY (record_id, unit)
        )
    """)
    if migrate:
        conn.execute("""INSERT INTO tracker_amounts (record_id, unit, amount_x100)
                        SELECT record_id, CASE unit WHEN 'money' THEN 'npr' ELSE unit END,
                               amount_x100 FROM tracker_amounts_old""")
        conn.execute("DROP TABLE tracker_amounts_old")
    conn.execute("""CREATE INDEX IF NOT EXISTS tracker_records_by_date
                    ON tracker_records(user_id, event_date)""")


def validate(fields: dict, timezone: str | None = None) -> dict:
    """The clean fields of a record; a timezone also refuses future dates."""
    category = str(fields.get("category") or "").strip().lower()
    if category not in CATEGORIES:
        raise store.InvalidInput(f"The category must be one of: {', '.join(CATEGORIES)}.")
    try:
        day = date.fromisoformat(str(fields.get("event_date") or ""))
    except ValueError:
        raise store.InvalidInput("The date must be YYYY-MM-DD.") from None
    if timezone is not None and day > _today(timezone):
        raise store.InvalidInput("A record's date cannot be in the future.")
    note = " ".join(str(fields.get("note") or "").split())
    if len(note) > MAX_NOTE_CHARS:
        raise store.InvalidInput(f"The note can have at most {MAX_NOTE_CHARS} characters.")
    amounts = fields.get("amounts")
    if not isinstance(amounts, list) or not 1 <= len(amounts) <= MAX_AMOUNTS:
        raise store.InvalidInput(f"A record needs 1 to {MAX_AMOUNTS} amounts.")
    clean = {}
    for item in amounts:
        unit = item.get("unit") if isinstance(item, dict) else None
        if unit not in UNITS:
            raise store.InvalidInput(f"Unit must be one of: {', '.join(UNITS)}.")
        if unit in clean:
            raise store.InvalidInput("Each amount in a record needs a different unit.")
        x100 = item.get("amount_x100")
        if type(x100) is not int or not 0 < x100 <= MAX_AMOUNT_X100:
            raise store.InvalidInput("An amount must be more than 0 and at most 1,000,000,000.")
        clean[unit] = x100
    return {"category": category, "event_date": day.isoformat(), "note": note,
            "amounts": [{"unit": u, "amount_x100": clean[u]} for u in UNITS if u in clean]}


def _today(timezone: str) -> date:
    try:
        zone = ZoneInfo(timezone)
    except (KeyError, ValueError):
        zone = ZoneInfo("UTC")
    return datetime.now(zone).date()


def _fields(record: dict) -> dict:
    return {name: record[name] for name in ("category", "event_date", "note", "amounts")}


def version_of(record: dict) -> str:
    """The same opaque version chat gives a record."""
    text = json.dumps(_fields(record), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _record(conn, user_id: int, record_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM tracker_records WHERE record_id = ? AND user_id = ?",
                       (record_id, user_id)).fetchone()
    if row is None:
        return None
    order = {unit: index for index, unit in enumerate(UNITS)}
    amounts = conn.execute(
        "SELECT unit, amount_x100 FROM tracker_amounts WHERE record_id = ?", (record_id,)
    ).fetchall()
    record = {name: row[name] for name in (
        "record_id", "category", "event_date", "note", "conversation_id", "source_hash",
        "created_at")}
    record["amounts"] = sorted(({"unit": a["unit"], "amount_x100": a["amount_x100"]}
                                for a in amounts), key=lambda a: order[a["unit"]])
    record["version"] = version_of(record)
    return record


def _put_amounts(conn, record_id: int, amounts: list[dict]) -> None:
    conn.execute("DELETE FROM tracker_amounts WHERE record_id = ?", (record_id,))
    conn.executemany(
        "INSERT INTO tracker_amounts (record_id, unit, amount_x100) VALUES (?, ?, ?)",
        [(record_id, a["unit"], a["amount_x100"]) for a in amounts])


def create(user_id: int, fields: dict, key: str, conversation_id: int | None = None,
           source_hash: str = "", timezone: str | None = None) -> dict:
    clean = store.normalised(validate(fields, timezone), fields)

    def work(conn):
        record_id = conn.execute(
            """INSERT INTO tracker_records (user_id, category, event_date, note,
                   conversation_id, source_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (user_id, clean["category"], clean["event_date"], clean["note"],
             conversation_id, source_hash, int(time.time()))).lastrowid
        _put_amounts(conn, record_id, clean["amounts"])
        return _record(conn, user_id, record_id)

    return store.write(user_id, key, work)


def get(user_id: int, record_id: int) -> dict | None:
    return store.read(lambda conn: _record(conn, user_id, record_id))


def _where(user_id, start, end, category):
    where, params = ["r.user_id = ?"], [user_id]
    for clause, value in (("r.event_date >= ?", start and start.isoformat()),
                          ("r.event_date <= ?", end and end.isoformat()),
                          ("r.category = ?", category)):
        if value:
            where.append(clause)
            params.append(value)
    return " AND ".join(where), params


def list_records(user_id: int, start: date | None = None, end: date | None = None,
                 category: str = "", limit: int = MAX_LISTED,
                 offset: int = 0) -> tuple[list[dict], int]:
    """Records newest first (event date, then id), and how many match."""
    if not 1 <= limit <= 100:
        raise store.InvalidInput("Limit must be between 1 and 100.")
    if offset < 0:
        raise store.InvalidInput("Offset cannot be negative.")
    match, params = _where(user_id, start, end, category)

    def work(conn):
        ids = [row[0] for row in conn.execute(
            f"""SELECT r.record_id FROM tracker_records r WHERE {match}
                 ORDER BY r.event_date DESC, r.record_id DESC LIMIT ? OFFSET ?""",
            (*params, limit, offset)).fetchall()]
        total = conn.execute(f"SELECT COUNT(*) FROM tracker_records r WHERE {match}",
                             params).fetchone()[0]
        return [_record(conn, user_id, record_id) for record_id in ids], total

    return store.read(work)


def recent(user_id: int, conversation_id: int, source_hash: str, since: int) -> list[dict]:
    """Records saved from the same message in this chat since `since`."""
    def work(conn):
        return [_record(conn, user_id, row[0]) for row in conn.execute(
            """SELECT record_id FROM tracker_records
                WHERE user_id = ? AND conversation_id = ? AND source_hash = ?
                  AND created_at >= ? ORDER BY record_id""",
            (user_id, conversation_id, source_hash, since)).fetchall()]

    return store.read(work)


def newest(user_id: int, conversation_id: int) -> dict | None:
    """The newest record saved from this chat, for a correction after saving."""
    def work(conn):
        row = conn.execute(
            """SELECT record_id FROM tracker_records WHERE user_id = ? AND conversation_id = ?
                ORDER BY record_id DESC LIMIT 1""", (user_id, conversation_id)).fetchone()
        return row and _record(conn, user_id, row[0])

    return store.read(work)


def totals(user_id: int, start: date | None, end: date | None, category: str = "",
           unit: str = "") -> dict:
    """Sums per unit and per category, the count and the newest records (at most
    10). Amounts of different units are never added."""
    match, params = _where(user_id, start, end, category)
    wanted = MONEY_UNITS if unit == "money" else ((unit,) if unit else ())
    marks = ", ".join("?" for _ in wanted)
    if wanted:
        match += f""" AND EXISTS (SELECT 1 FROM tracker_amounts u
                                  WHERE u.record_id = r.record_id AND u.unit IN ({marks}))"""
        params.extend(wanted)
    only_unit = f"AND a.unit IN ({marks})" if wanted else ""
    unit_param = list(wanted)

    def work(conn):
        joined = f"""FROM tracker_records r JOIN tracker_amounts a ON a.record_id = r.record_id
                     WHERE {match} {only_unit}"""
        by_unit = {row["unit"]: row["total"] for row in conn.execute(
            f"SELECT a.unit, SUM(a.amount_x100) AS total {joined} GROUP BY a.unit",
            (*params, *unit_param)).fetchall()}
        ids = [row[0] for row in conn.execute(
            f"""SELECT r.record_id FROM tracker_records r WHERE {match}
                 ORDER BY r.event_date DESC, r.record_id DESC""", params).fetchall()]
        per_category: dict[str, dict] = {}
        for row in conn.execute(
                f"""SELECT r.category, COUNT(*) AS n FROM tracker_records r
                     WHERE {match} GROUP BY r.category""", params).fetchall():
            per_category[row["category"]] = {"count": row["n"], "by_unit": {}}
        for row in conn.execute(
                f"""SELECT r.category, a.unit, SUM(a.amount_x100) AS total {joined}
                     GROUP BY r.category, a.unit""", (*params, *unit_param)).fetchall():
            per_category[row["category"]]["by_unit"][row["unit"]] = row["total"]
        for found in per_category.values():
            found["by_unit"] = {u: found["by_unit"][u] for u in UNITS if u in found["by_unit"]}
        return {
            "by_unit": {u: by_unit[u] for u in UNITS if u in by_unit},
            "by_category": {c: per_category[c] for c in CATEGORIES if c in per_category},
            "count": len(ids),
            "records": [_record(conn, user_id, i) for i in ids[:MAX_TOTALS_RECORDS]],
        }

    return store.read(work)


def update(user_id: int, record_id: int, fields: dict, version: str, key: str,
           timezone: str | None = None) -> dict:
    clean = validate(fields, timezone)

    def work(conn):
        record = _record(conn, user_id, record_id)
        if record is None:
            raise store.NotFound("Record not found.")
        if _fields(record) == clean:
            return record  # already applied
        if record["version"] != version:
            raise store.StaleVersion(STALE_RECORD)
        conn.execute(
            """UPDATE tracker_records SET category = ?, event_date = ?, note = ?
                WHERE record_id = ? AND user_id = ?""",
            (clean["category"], clean["event_date"], clean["note"], record_id, user_id))
        _put_amounts(conn, record_id, clean["amounts"])
        return _record(conn, user_id, record_id)

    return store.write(user_id, key, work)


def delete(user_id: int, record_id: int, version: str, key: str) -> dict:
    def work(conn):
        record = _record(conn, user_id, record_id)
        if record is None:
            raise store.NotFound("Record not found.")
        if record["version"] != version:
            raise store.StaleVersion(STALE_RECORD)
        conn.execute("DELETE FROM tracker_records WHERE record_id = ? AND user_id = ?",
                     (record_id, user_id))  # its amounts go with it (cascade)
        return {"deleted": record_id}

    return store.write(user_id, key, work)


def clear(user_id: int, category: str, key: str) -> dict:
    """Delete all the user's records, or one category's."""
    if category and category not in CATEGORIES:
        raise store.InvalidInput(f"The category must be one of: {', '.join(CATEGORIES)}.")

    def work(conn):
        deleted = conn.execute(
            f"""DELETE FROM tracker_records WHERE user_id = ?
                 {'AND category = ?' if category else ''}""",
            (user_id, *([category] if category else []))).rowcount
        return {"deleted_count": deleted, "category": category}

    return store.write(user_id, key, work)
