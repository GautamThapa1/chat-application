"""Task reminders sent by the orchestrator through chat's claim RPCs (plan 3, task 4)."""

from datetime import datetime, timedelta

from backend.chat import db
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.orchestrator.reminders_worker import PushGone, ReminderWorker

ENDPOINT = "https://fcm.googleapis.com/push/token-1"


def _due_task(user_id, minutes=10):
    due = (datetime.utcnow() + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M")
    task_id = db.create_task(user_id, "Submit the project", due)
    db.save_push_subscription(user_id, ENDPOINT, "key", "auth")
    return task_id


def test_reminder_due_during_downtime_is_sent_once(grpc_runtime):
    user_id, _, _, _, start_server = grpc_runtime
    stub = start_server(_Client())
    task_id = _due_task(user_id)
    sent = []
    worker = ReminderWorker(chat_stub=stub,
                            push=lambda subscription, payload, ttl: sent.append(
                                (subscription["endpoint"], payload, ttl)))
    worker.run_once()  # the orchestrator came back after the reminder fell due
    worker.run_once()
    assert len(sent) == 1
    endpoint, payload, ttl = sent[0]
    assert endpoint == ENDPOINT and 0 < ttl <= 10 * 60
    assert "Submit the project" in payload and f'"taskId": {task_id}' in payload


def test_gone_subscription_is_removed(grpc_runtime):
    user_id, _, _, _, start_server = grpc_runtime
    stub = start_server(_Client())
    _due_task(user_id)

    def gone(subscription, payload, ttl):
        raise PushGone()

    ReminderWorker(chat_stub=stub, push=gone).run_once()
    assert db.get_push_subscriptions(user_id) == []


def test_a_failed_push_is_retried_later_not_at_once(grpc_runtime):
    user_id, _, _, _, start_server = grpc_runtime
    stub = start_server(_Client())
    _due_task(user_id)
    calls = []

    def broken(subscription, payload, ttl):
        calls.append(1)
        raise ConnectionError("down")

    worker = ReminderWorker(chat_stub=stub, push=broken)
    worker.run_once()
    worker.run_once()
    assert len(calls) == 1
    assert len(db.get_push_subscriptions(user_id)) == 1


def test_ack_deletes_subscriptions_only_of_the_tasks_owner(grpc_runtime):
    import os

    from backend.chat.grpc_test_support import make_user
    from backend.generated import chat_pb2

    user_id, _, _, _, start_server = grpc_runtime
    stub = start_server(_Client())
    task_id = _due_task(user_id)
    other = make_user("someone_else", "x")
    db.save_push_subscription(other, ENDPOINT, "key", "auth")
    stub.AckReminder(chat_pb2.AckReminderRequest(
        task_id=task_id, user_id=other, lease_owner="w", sent=False, error="x",
        gone_endpoints=[ENDPOINT]),
        metadata=(("x-internal-token", os.environ["INTERNAL_SERVICE_TOKEN"]),))
    assert len(db.get_push_subscriptions(other)) == 1  # not the task owner's
    assert db.get_push_subscriptions(user_id) == []
