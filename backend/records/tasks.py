"""Tasks, their reminders and push subscriptions (plan 2b): ported from chat's db.py.

The deadline parsing, reminder scheduling, push subscriptions and reminder queue
are chat's code unchanged. The user's timezone comes with each call (the
records service has no users table): the server passes `current_timezone()`.
Task writes run through items.run_idempotent with chat's operation names, so
chat's retry rows import unchanged.
"""

from __future__ import annotations

import re
import time
from datetime import date, datetime, timedelta
from datetime import time as datetime_time
from datetime import timezone as dt_timezone
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from backend.records import items, store

TASK_WRITES = ("create_task", "update_task", "edit_task")
MAX_TASK_TITLE = 200
CHANGED_SINCE = items.CHANGED_SINCE


def _timezone_info(timezone_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, TypeError) as exc:
        raise store.InvalidInput("Timezone must be a valid IANA timezone.") from exc


_WEEKDAYS = {
    name: index
    for index, names in enumerate((
        ("monday", "mon"), ("tuesday", "tue", "tues"), ("wednesday", "wed"),
        ("thursday", "thu", "thur", "thurs"), ("friday", "fri"),
        ("saturday", "sat"), ("sunday", "sun"),
    ))
    for name in names
}
_DAY_WORD = r"today|tomorrow|(?:(?:on|this|next)\s+)?(?:" + "|".join(_WEEKDAYS) + ")"
_DEADLINE_HELP = (
    'Deadline must be "today", "tomorrow" or a weekday ("sunday", "next friday"), '
    'or a date (2026-12-01), optionally followed by " at 3 PM", or ISO 8601 such as 2026-12-01 or 2026-12-01T09:00.'
)


def _relative_day(word: str, today: date) -> date:
    """today, tomorrow, or a weekday: the next one coming (today counts,
    except after "next"). A date is that date."""
    word = " ".join(word.lower().split())
    if word[0].isdigit():
        return date.fromisoformat(word)
    if word == "today":
        return today
    if word == "tomorrow":
        return today + timedelta(days=1)
    prefix, _, name = word.rpartition(" ")
    ahead = (_WEEKDAYS[name] - today.weekday()) % 7
    if prefix == "next" and ahead == 0:
        ahead = 7
    return today + timedelta(days=ahead)


def _parse_due_at(due_at_local: str, timezone_name: str) -> int:
    if not isinstance(due_at_local, str) or not due_at_local.strip():
        raise store.InvalidInput(
            "Deadline must be an ISO 8601 date or datetime."
        )

    value = due_at_local.strip()
    zone = _timezone_info(timezone_name)

    try:
        relative = re.fullmatch(
            rf"({_DAY_WORD}|\d{{4}}-\d{{2}}-\d{{2}}(?=\s+at\s))(?:\s+at\s+(\d{{1,2}}(?::\d{{2}})?\s*[AaPp][Mm]|\d{{1,2}}:\d{{2}}))?",
            value,
            re.IGNORECASE,
        )

        if relative:
            target_date = _relative_day(relative.group(1), datetime.now(zone).date())

            time_text = relative.group(2)

            if time_text:
                normalized = time_text.upper().replace(" ", "")

                formats = ("%I:%M%p", "%I%p", "%H:%M")
                parsed_time = None

                for time_format in formats:
                    try:
                        parsed_time = datetime.strptime(
                            normalized,
                            time_format
                        ).time()
                        break
                    except ValueError:
                        continue

                if parsed_time is None:
                    raise ValueError("Invalid local deadline time.")

                local = datetime.combine(
                    target_date,
                    parsed_time
                )

            else:
                local = datetime.combine(
                    target_date,
                    datetime_time(hour=9)
                )

        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            local = datetime.combine(
                date.fromisoformat(value),
                datetime_time(hour=9)
            )

        else:
            local = datetime.fromisoformat(value)

    except ValueError as exc:
        raise store.InvalidInput(_DEADLINE_HELP) from exc

    if local.tzinfo is None:
        localized = local.replace(tzinfo=zone)

        round_trip = (
            localized.astimezone(dt_timezone.utc)
            .astimezone(zone)
            .replace(tzinfo=None)
        )

        if round_trip != local:
            raise store.InvalidInput(
                "Deadline falls in a nonexistent local time."
            )

    else:
        localized = local

    return int(
        localized.astimezone(dt_timezone.utc).timestamp()
    )

def _format_due_at(due_at_utc: int | None) -> str:
    if due_at_utc is None:
        return ""
    return (
        datetime.fromtimestamp(due_at_utc, dt_timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _schedule_task_reminder(
    conn,
    task_id: int,
    user_id: int,
    due_at_utc: int | None,
) -> None:
    if due_at_utc is None:
        conn.execute("DELETE FROM task_reminders WHERE task_id = ?", (task_id,))
        return
    scheduled_at = due_at_utc - 15 * 60
    existing = conn.execute(
        "SELECT scheduled_at FROM task_reminders WHERE task_id = ?",
        (task_id,),
    ).fetchone()
    if existing is not None and existing["scheduled_at"] == scheduled_at:
        return
    status = "pending" if due_at_utc > int(time.time()) else "expired"
    conn.execute(
        """INSERT INTO task_reminders
               (task_id, user_id, scheduled_at, status, next_attempt_at,
                attempts, lease_owner, lease_until, last_error, sent_at)
           VALUES (?, ?, ?, ?, 0, 0, NULL, 0, NULL, NULL)
           ON CONFLICT(task_id) DO UPDATE SET
               user_id = excluded.user_id,
               scheduled_at = excluded.scheduled_at,
               status = excluded.status,
               next_attempt_at = 0,
               attempts = 0,
               lease_owner = NULL,
               lease_until = 0,
               last_error = NULL,
               sent_at = NULL""",
        (task_id, user_id, scheduled_at, status),
    )



def _task_from_row(row) -> dict:
    return {
        "id": row["id"],
        "title": row["title"],
        "due_at_utc": _format_due_at(row["due_at_utc"]),
        "timezone": row["timezone"] or "UTC",
        "legacy_due_date": row["due_date"] or "",
        "completed": bool(row["completed"]),
        "created_at": row["created_at"],
    }


def save_push_subscription(
    user_id: int, endpoint: str, p256dh: str, auth: str
) -> None:
    parsed = urlsplit(endpoint)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    allowed_host = (
        hostname == "fcm.googleapis.com"
        or hostname.endswith(".fcm.googleapis.com")
        or hostname == "push.services.mozilla.com"
        or hostname.endswith(".push.services.mozilla.com")
        or hostname == "web.push.apple.com"
        or hostname.endswith(".notify.windows.com")
    )
    try:
        valid_port = parsed.port in (None, 443)
    except ValueError:
        valid_port = False
    if (
        parsed.scheme != "https"
        or not allowed_host
        or not valid_port
        or parsed.username is not None
        or parsed.password is not None
        or not parsed.path
    ):
        raise store.InvalidInput("Push endpoint must be a supported HTTPS push service.")
    conn = store.get_connection()
    try:
        with conn:
            conn.execute(
                """INSERT INTO push_subscriptions
                       (user_id, endpoint, p256dh, auth)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(endpoint) DO UPDATE SET
                       user_id = excluded.user_id,
                       p256dh = excluded.p256dh,
                       auth = excluded.auth""",
                (user_id, endpoint, p256dh, auth),
            )
    finally:
        conn.close()


def task_owner(task_id: int) -> int | None:
    conn = store.get_connection()
    try:
        row = conn.execute("SELECT user_id FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return None if row is None else row["user_id"]
    finally:
        conn.close()


def get_push_subscriptions(user_id: int) -> list[dict]:
    conn = store.get_connection()
    try:
        rows = conn.execute(
            """SELECT endpoint, p256dh, auth
                 FROM push_subscriptions
                WHERE user_id = ?""",
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def delete_push_subscription(user_id: int, endpoint: str) -> bool:
    conn = store.get_connection()
    try:
        with conn:
            deleted = conn.execute(
                "DELETE FROM push_subscriptions WHERE user_id = ? AND endpoint = ?",
                (user_id, endpoint),
            )
            return deleted.rowcount > 0
    finally:
        conn.close()


def delete_push_subscription_by_endpoint(user_id: int, endpoint: str) -> bool:
    conn = store.get_connection()
    try:
        with conn:
            deleted = conn.execute(
                "DELETE FROM push_subscriptions WHERE user_id = ? AND endpoint = ?",
                (user_id, endpoint),
            )
            return deleted.rowcount > 0
    finally:
        conn.close()


def claim_due_task_reminders(
    limit: int = 20,
    lease_owner: str = "",
) -> list[dict]:
    if not 1 <= limit <= 100:
        raise ValueError("Reminder batch size must be between 1 and 100.")
    conn = store.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            conn.execute(
                """UPDATE task_reminders
                      SET status = CASE
                              WHEN EXISTS (
                                  SELECT 1 FROM tasks
                                   WHERE tasks.id = task_reminders.task_id
                                     AND tasks.completed = 1
                              ) THEN 'cancelled'
                              ELSE 'expired'
                          END,
                          lease_owner = NULL, lease_until = 0
                    WHERE status IN ('pending', 'sending')
                      AND EXISTS (
                          SELECT 1 FROM tasks
                           WHERE tasks.id = task_reminders.task_id
                             AND (tasks.completed = 1 OR tasks.due_at_utc <= ?)
                      )""",
                (now,),
            )
            conn.execute(
                """UPDATE task_reminders
                      SET status = 'pending', lease_owner = NULL, lease_until = 0
                    WHERE status = 'sending' AND lease_until <= ?
                      AND EXISTS (
                          SELECT 1 FROM tasks
                           WHERE tasks.id = task_reminders.task_id
                             AND tasks.completed = 0
                             AND tasks.due_at_utc > ?
                      )""",
                (now, now),
            )
            rows = conn.execute(
                """SELECT r.task_id, r.user_id, r.scheduled_at, t.title,
                          t.due_at_utc, t.timezone
                     FROM task_reminders AS r
                     JOIN tasks AS t
                       ON t.id = r.task_id AND t.user_id = r.user_id
                    WHERE r.status = 'pending'
                      AND r.scheduled_at <= ?
                      AND r.next_attempt_at <= ?
                      AND t.completed = 0
                      AND t.due_at_utc > ?
                    ORDER BY r.scheduled_at, r.task_id
                    LIMIT ?""",
                (now, now, now, limit),
            ).fetchall()
            if lease_owner:
                conn.executemany(
                    """UPDATE task_reminders
                          SET status = 'sending', lease_owner = ?, lease_until = ?
                        WHERE task_id = ? AND status = 'pending'""",
                    [
                        (lease_owner, now + 120, row["task_id"])
                        for row in rows
                    ],
                )
            return [dict(row) for row in rows]
    finally:
        conn.close()


def mark_task_reminder_sent(task_id: int, lease_owner: str) -> bool:
    conn = store.get_connection()
    try:
        with conn:
            updated = conn.execute(
                """UPDATE task_reminders
                      SET status = 'sent', sent_at = ?, lease_owner = NULL,
                          lease_until = 0, last_error = NULL
                    WHERE task_id = ? AND status = 'sending'
                      AND lease_owner = ?""",
                (int(time.time()), task_id, lease_owner),
            )
            return updated.rowcount > 0
    finally:
        conn.close()


def task_reminder_is_sendable(task_id: int, lease_owner: str) -> bool:
    conn = store.get_connection()
    try:
        row = conn.execute(
            """SELECT t.due_at_utc, t.completed
                 FROM task_reminders AS r
                 JOIN tasks AS t ON t.id = r.task_id
                WHERE r.task_id = ? AND r.status = 'sending'
                  AND r.lease_owner = ?""",
            (task_id, lease_owner),
        ).fetchone()
        return bool(
            row
            and not row["completed"]
            and row["due_at_utc"] > int(time.time())
        )
    finally:
        conn.close()


def record_task_reminder_failure(
    task_id: int, lease_owner: str, error: str
) -> None:
    conn = store.get_connection()
    try:
        with conn:
            now = int(time.time())
            row = conn.execute(
                """SELECT r.attempts, t.due_at_utc, t.completed
                     FROM task_reminders AS r
                     JOIN tasks AS t ON t.id = r.task_id
                    WHERE r.task_id = ? AND r.lease_owner = ?
                      AND r.status = 'sending'""",
                (task_id, lease_owner),
            ).fetchone()
            if row is None:
                return
            status = (
                "cancelled"
                if row["completed"]
                else "expired"
                if row["due_at_utc"] <= now
                else "pending"
            )
            attempts = row["attempts"] + 1
            retry_delay = min(300, 2 ** min(attempts, 8))
            conn.execute(
                """UPDATE task_reminders
                      SET status = ?, attempts = ?, next_attempt_at = ?,
                          last_error = ?, lease_owner = NULL, lease_until = 0
                    WHERE task_id = ? AND lease_owner = ?""",
                (
                    status,
                    attempts,
                    now + retry_delay,
                    error[:500],
                    task_id,
                    lease_owner,
                ),
            )
    finally:
        conn.close()



def create_tables(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL,
            title      TEXT NOT NULL,
            due_at_utc INTEGER,
            timezone   TEXT NOT NULL DEFAULT 'UTC',
            due_date   TEXT,
            completed  INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS tasks_by_user ON tasks (user_id, completed, id)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS task_reminders (
            task_id         INTEGER PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
            user_id         INTEGER NOT NULL,
            scheduled_at    INTEGER NOT NULL,
            status          TEXT NOT NULL DEFAULT 'pending'
                            CHECK (status IN ('pending', 'sending', 'sent', 'expired', 'cancelled')),
            attempts        INTEGER NOT NULL DEFAULT 0,
            next_attempt_at INTEGER NOT NULL DEFAULT 0,
            lease_owner     TEXT,
            lease_until     INTEGER NOT NULL DEFAULT 0,
            last_error      TEXT,
            sent_at         INTEGER
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS push_subscriptions (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL,
            endpoint   TEXT NOT NULL UNIQUE,
            p256dh     TEXT NOT NULL,
            auth       TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_task_reminders_due "
                 "ON task_reminders(status, next_attempt_at, scheduled_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_push_subscriptions_user "
                 "ON push_subscriptions(user_id)")


def check_expected(expected: dict | None, current: dict) -> None:
    """Refuse an Undo unless the task still holds what the change wrote (and
    is not done); None (a sidebar edit) checks nothing."""
    if expected is None:
        return
    if current.get("completed") or any(
            (expected.get(f) or "") != (current.get(f) or "")
            for f in ("title", "due_at_utc", "legacy_due_date")):
        raise store.StaleVersion(CHANGED_SINCE)


def _clean_title(title: str) -> str:
    title = (title or "").strip()
    if not title:
        raise store.InvalidInput("Task title cannot be blank.")
    if len(title) > MAX_TASK_TITLE:
        raise store.InvalidInput(f"Task title can have at most {MAX_TASK_TITLE} characters.")
    return title


def _row(conn, user_id: int, task_id: int):
    return conn.execute("SELECT * FROM tasks WHERE id = ? AND user_id = ?",
                        (task_id, user_id)).fetchone()


def create_in_transaction(conn, user_id: int, title: str, due_at_local: str,
                          timezone_name: str) -> dict:
    due_at_utc = _parse_due_at(due_at_local, timezone_name) if due_at_local else None
    task_id = conn.execute(
        "INSERT INTO tasks (user_id, title, due_at_utc, timezone) VALUES (?, ?, ?, ?)",
        (user_id, title, due_at_utc, timezone_name)).lastrowid
    _schedule_task_reminder(conn, task_id, user_id, due_at_utc)
    return _task_from_row(_row(conn, user_id, task_id))


def create_request(user_id: int, title: str, due_at_local: str, timezone_name: str) -> tuple:
    """(operation, payload, execute) of a create_task, for run_idempotent or a turn create."""
    title = _clean_title(title)
    _timezone_info(timezone_name)
    return ("create_task", {"title": title, "due_at_local": due_at_local},
            lambda conn: create_in_transaction(conn, user_id, title, due_at_local,
                                               timezone_name))


def create(user_id: int, title: str, due_at_local: str, timezone_name: str, key: str) -> dict:
    return items.run_idempotent(user_id, key, *create_request(
        user_id, title, due_at_local, timezone_name))


def edit_in_transaction(conn, user_id: int, task_id: int, title: str | None,
                        due_at_local: str | None, timezone_name: str,
                        expected: dict | None = None) -> dict:
    """Change the title and/or deadline; None keeps that part. An empty deadline
    clears it; a done task gets no reminder until reopened."""
    if title is not None:
        title = _clean_title(title)
    task = _row(conn, user_id, task_id)
    if task is None:
        return {"found": False}
    old = _task_from_row(task)
    check_expected(expected, old)
    items.drop_reply_changes(conn, user_id, "task", task_id)
    before = {key: old[key] for key in ("title", "due_at_utc", "legacy_due_date", "timezone")}
    if title is not None:
        conn.execute("UPDATE tasks SET title = ? WHERE id = ? AND user_id = ?",
                     (title, task_id, user_id))
    if due_at_local is not None:
        due_at_utc = _parse_due_at(due_at_local, timezone_name) if due_at_local else None
        conn.execute("""UPDATE tasks SET due_at_utc = ?, timezone = ?, due_date = NULL
                         WHERE id = ? AND user_id = ?""",
                     (due_at_utc, timezone_name, task_id, user_id))
        _schedule_task_reminder(conn, task_id, user_id,
                                None if task["completed"] else due_at_utc)
    return {"found": True, **_task_from_row(_row(conn, user_id, task_id)), "before": before}


def edit(user_id: int, task_id: int, title: str | None, due_at_local: str | None,
         timezone_name: str, key: str, expected: dict | None = None) -> dict:
    """The user's edit (sidebar or Undo): the last write wins unless `expected`."""
    payload = {"task_id": task_id, "title": title, "due_at_local": due_at_local}
    if expected is not None:
        payload["expected"] = expected
    return items.run_idempotent(user_id, key, "edit_task", payload,
                                lambda conn: edit_in_transaction(
                                    conn, user_id, task_id, title, due_at_local,
                                    timezone_name, expected))


def update(user_id: int, task_id: int, title: str | None, due_at_local: str | None,
           timezone_name: str, key: str) -> dict:
    """The model's update_task: a new title, a new deadline or both (None keeps it)."""
    payload = {"task_id": task_id, "due_at_local": due_at_local}
    if title is not None:  # left out otherwise, so older deadline retries still match
        payload["title"] = title
    return items.run_idempotent(user_id, key, "update_task", payload,
                                lambda conn: edit_in_transaction(
                                    conn, user_id, task_id, title, due_at_local, timezone_name))


def complete(user_id: int, task_id: int, key: str) -> dict:
    def execute(conn) -> dict:
        updated = conn.execute("UPDATE tasks SET completed = 1 WHERE id = ? AND user_id = ?",
                               (task_id, user_id)).rowcount
        items.drop_reply_changes(conn, user_id, "task", task_id)
        if updated:
            conn.execute("""UPDATE task_reminders SET status = 'cancelled', lease_owner = NULL,
                                   lease_until = 0
                             WHERE task_id = ? AND status IN ('pending', 'sending')""", (task_id,))
        return {"success": updated > 0}

    return items.run_idempotent(user_id, key, "complete_task", {"task_id": task_id}, execute)


def reopen(user_id: int, task_id: int, key: str) -> dict:
    """Mark a done task open again; a reminder still ahead is queued again, one
    already sent stays sent, and a passed deadline is stored as expired."""
    def execute(conn) -> dict:
        task = conn.execute("SELECT due_at_utc FROM tasks WHERE id = ? AND user_id = ?",
                            (task_id, user_id)).fetchone()
        if task is None:
            return {"success": False}
        conn.execute("UPDATE tasks SET completed = 0 WHERE id = ? AND user_id = ?",
                     (task_id, user_id))
        items.drop_reply_changes(conn, user_id, "task", task_id)
        reminder = conn.execute("SELECT status FROM task_reminders WHERE task_id = ?",
                                (task_id,)).fetchone()
        if task["due_at_utc"] is not None and (reminder is None
                                               or reminder["status"] == "cancelled"):
            conn.execute("DELETE FROM task_reminders WHERE task_id = ?", (task_id,))
            _schedule_task_reminder(conn, task_id, user_id, task["due_at_utc"])
        return {"success": True}

    return items.run_idempotent(user_id, key, "reopen_task", {"task_id": task_id}, execute)


def delete_in_transaction(conn, user_id: int, task_id: int) -> dict:
    conn.execute("DELETE FROM task_reminders WHERE task_id = ? AND user_id = ?",
                 (task_id, user_id))
    deleted = conn.execute("DELETE FROM tasks WHERE id = ? AND user_id = ?",
                           (task_id, user_id)).rowcount
    items.forget_stored_text(conn, user_id, TASK_WRITES, task_id)
    items.drop_reply_changes(conn, user_id, "task", task_id)
    return {"success": deleted > 0}


def delete(user_id: int, task_id: int, key: str) -> dict:
    return items.run_idempotent(user_id, key, "delete_task", {"task_id": task_id},
                                lambda conn: delete_in_transaction(conn, user_id, task_id))


def clear(user_id: int, key: str) -> dict:
    def execute(conn) -> dict:
        conn.execute("DELETE FROM task_reminders WHERE user_id = ?", (user_id,))
        deleted = conn.execute("DELETE FROM tasks WHERE user_id = ?", (user_id,)).rowcount
        items.forget_stored_text(conn, user_id, TASK_WRITES)
        items.drop_reply_changes(conn, user_id, "task")
        return {"deleted_count": deleted}

    return items.run_idempotent(user_id, key, "clear_tasks", {}, execute)


def get(user_id: int, task_id: int) -> dict | None:
    row = store.read(lambda conn: _row(conn, user_id, task_id))
    return None if row is None else _task_from_row(row)


def list_all(user_id: int) -> list[dict]:
    """Every task: open ones first, then by id."""
    rows = store.read(lambda conn: conn.execute(
        """SELECT * FROM tasks WHERE user_id = ? ORDER BY completed ASC, id ASC""",
        (user_id,)).fetchall())
    return [_task_from_row(row) for row in rows]
