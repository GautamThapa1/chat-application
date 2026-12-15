"""Task reminders sent by the orchestrator through records' claim RPCs (plan 2b, task 5)."""

import os
from datetime import datetime, timedelta

from backend.generated import records_pb2
from backend.orchestrator.reminders_worker import PushGone, ReminderWorker
from backend.records import tasks

ENDPOINT = "https://fcm.googleapis.com/push/token-1"
USER, OTHER = 7, 8


def _due_task(user_id=USER, minutes=10):
    due = (datetime.utcnow() + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M")
    task = tasks.create(user_id, "Submit the project", due, "UTC", f"due-{minutes}")
    tasks.save_push_subscription(user_id, ENDPOINT, "key", "auth")
    return task["id"]


def test_reminder_due_during_downtime_is_sent_once(records_runtime):
    task_id = _due_task()
    sent = []
    worker = ReminderWorker(records_stub=records_runtime,
                            push=lambda subscription, payload, ttl: sent.append(
                                (subscription["endpoint"], payload, ttl)))
    worker.run_once()  # the orchestrator came back after the reminder fell due
    worker.run_once()
    assert len(sent) == 1
    endpoint, payload, ttl = sent[0]
    assert endpoint == ENDPOINT and 0 < ttl <= 10 * 60
    assert "Submit the project" in payload and f'"taskId": {task_id}' in payload


def test_gone_subscription_is_removed(records_runtime):
    _due_task()

    def gone(subscription, payload, ttl):
        raise PushGone()

    ReminderWorker(records_stub=records_runtime, push=gone).run_once()
    assert tasks.get_push_subscriptions(USER) == []


def test_a_failed_push_is_retried_later_not_at_once(records_runtime):
    _due_task()
    calls = []

    def broken(subscription, payload, ttl):
        calls.append(1)
        raise ConnectionError("down")

    worker = ReminderWorker(records_stub=records_runtime, push=broken)
    worker.run_once()
    worker.run_once()
    assert len(calls) == 1
    assert len(tasks.get_push_subscriptions(USER)) == 1


def test_ack_deletes_subscriptions_only_of_the_tasks_owner(records_runtime):
    task_id = _due_task()
    tasks.save_push_subscription(OTHER, ENDPOINT + "-other", "key", "auth")
    records_runtime.AckReminder(records_pb2.AckReminderRequest(
        task_id=task_id, user_id=OTHER, lease_owner="w", sent=False, error="x",
        gone_endpoints=[ENDPOINT, ENDPOINT + "-other"]),
        metadata=(("x-internal-token", os.environ["INTERNAL_SERVICE_TOKEN"]),))
    assert len(tasks.get_push_subscriptions(OTHER)) == 1  # not the task owner's
    assert tasks.get_push_subscriptions(USER) == []
