"""Task reminders sent by the orchestrator (plan 3): the only process that
reaches Web Push.

Each pass claims due reminders from records (``ClaimDueReminders``, leased, with
the user's subscriptions), pushes each to every subscription before its
deadline, and reports back (``AckReminder``): sent, or failed with a short
reason (records schedules the retry), plus the subscriptions that answered 404 or
410, which records deletes. A reminder that fell due while this process was down
is claimed on the next pass and sent once.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Callable
from zoneinfo import ZoneInfo

from backend.generated import records_pb2
from backend.orchestrator.grpc_session import internal_metadata

logger = logging.getLogger(__name__)

_RPC_TIMEOUT_SECONDS = 30


class PushGone(Exception):
    """The push service no longer knows this subscription (HTTP 404 or 410)."""


def web_push(private_key: str, subject: str) -> Callable[[dict, str, int], None]:
    """A push function over pywebpush, raising PushGone for 404 and 410."""
    from pywebpush import WebPushException, webpush

    def push(subscription: dict, payload: str, ttl: int) -> None:
        try:
            webpush(
                subscription_info={"endpoint": subscription["endpoint"],
                                   "keys": {"p256dh": subscription["p256dh"],
                                            "auth": subscription["auth"]}},
                data=payload, vapid_private_key=private_key, vapid_claims={"sub": subject},
                ttl=ttl, timeout=10)
        except WebPushException as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in (404, 410):
                raise PushGone() from None
            raise

    return push


def _now() -> int:
    return int(datetime.now(timezone.utc).timestamp())


class ReminderWorker:
    def __init__(self, *, records_stub, push: Callable[[dict, str, int], None],
                 batch_size: int = 20, poll_interval: float = 5) -> None:
        self._records = records_stub
        self._push = push
        self._batch_size = batch_size
        self._poll_interval = poll_interval
        self._lease_owner = uuid.uuid4().hex
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_success = 0  # unix time of the last pass that did not fail

    @classmethod
    def from_env(cls, records_stub) -> "ReminderWorker | None":
        private_key, subject = os.getenv("VAPID_PRIVATE_KEY"), os.getenv("VAPID_SUBJECT")
        if not private_key or not subject:
            logger.warning("Task reminders are off; set VAPID_PRIVATE_KEY and VAPID_SUBJECT.")
            return None
        return cls(records_stub=records_stub, push=web_push(private_key, subject))

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="task-reminder-worker",
                                            daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                busy = self.run_once()
                self.last_success = int(time.time())
            except Exception as exc:
                logger.warning("Reminder pass failed: %s", type(exc).__name__)
                busy = False
            if not busy:
                self._stop_event.wait(self._poll_interval)

    def run_once(self) -> bool:
        """One pass; True if any reminder was claimed."""
        reminders = self._records.ClaimDueReminders(
            records_pb2.ClaimDueRemindersRequest(limit=self._batch_size,
                                              lease_owner=self._lease_owner),
            metadata=internal_metadata(), timeout=_RPC_TIMEOUT_SECONDS).reminders
        for reminder in reminders:
            if self._stop_event.is_set():
                break
            self._deliver(reminder)
        return bool(reminders)

    def _ack(self, reminder, sent: bool, error: str = "", gone: list[str] = ()) -> None:
        self._records.AckReminder(
            records_pb2.AckReminderRequest(task_id=reminder.task_id, user_id=reminder.user_id,
                                        lease_owner=self._lease_owner, sent=sent, error=error,
                                        gone_endpoints=list(gone)),
            metadata=internal_metadata(), timeout=_RPC_TIMEOUT_SECONDS)

    def _deliver(self, reminder) -> None:
        deadline = reminder.due_at_utc
        if deadline <= _now():
            self._ack(reminder, False, "Task deadline has passed.")
            return
        if not reminder.sendable:
            return
        if not reminder.subscriptions:
            self._ack(reminder, False, "No active push subscriptions.")
            return
        zone = ZoneInfo(reminder.timezone or "UTC")
        due_local = datetime.fromtimestamp(deadline, timezone.utc).astimezone(zone)
        payload = json.dumps({
            "title": "Task reminder",
            "body": f"Complete {reminder.title[:500]} before "
                    f"{due_local.strftime('%I:%M %p').lstrip('0')}.",
            "taskId": reminder.task_id,
        }, ensure_ascii=False)
        delivered, gone, errors = False, [], []
        for subscription in reminder.subscriptions:
            remaining = deadline - _now()
            if remaining <= 0:
                break
            try:
                self._push({"endpoint": subscription.endpoint, "p256dh": subscription.p256dh,
                            "auth": subscription.auth}, payload, remaining)
                delivered = True
            except PushGone:
                gone.append(subscription.endpoint)
            except Exception as exc:
                errors.append(type(exc).__name__)
                logger.warning("Web Push failed for task %s: %s", reminder.task_id,
                               type(exc).__name__)
        self._ack(reminder, delivered,
                  "" if delivered else "; ".join(errors) or "No push subscription accepted it.",
                  gone)
