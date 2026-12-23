"""Tasks, reminders and push subscriptions in records (plan 2b, task 2)."""

import json
import time
from datetime import datetime, timedelta, timezone

import grpc
import pytest

from backend.generated import records_pb2
from backend.records import store, tasks
from tests.records.conftest import code_of

USER, OTHER = 7, 8
ZONE = "Asia/Kathmandu"
ENDPOINT = "https://fcm.googleapis.com/push/token-1"


def _local_in(minutes: int, zone: str = ZONE) -> str:
    from zoneinfo import ZoneInfo

    return (datetime.now(ZoneInfo(zone)) + timedelta(minutes=minutes)).strftime(
        "%Y-%m-%dT%H:%M")


def _reminder(task_id: int):
    return store.read(lambda conn: conn.execute(
        "SELECT * FROM task_reminders WHERE task_id = ?", (task_id,)).fetchone())


def test_task_deadline_in_user_timezone_and_reminder_queued(records_db):
    task = tasks.create(USER, "Pay rent", "2030-01-15", ZONE, "c1")
    # A date alone means 9:00 AM in the user's zone (UTC+05:45).
    assert task["due_at_utc"] == "2030-01-15T03:15:00Z" and task["timezone"] == ZONE
    reminder = _reminder(task["id"])
    due = int(datetime(2030, 1, 15, 3, 15, tzinfo=timezone.utc).timestamp())
    assert reminder["status"] == "pending" and reminder["scheduled_at"] == due - 15 * 60
    assert tasks.get(OTHER, task["id"]) is None


def test_reopen_requeues_only_a_future_reminder(records_db):
    ahead = tasks.create(USER, "Ahead", _local_in(60), ZONE, "a")
    tasks.complete(USER, ahead["id"], "done-a")
    assert _reminder(ahead["id"])["status"] == "cancelled"
    tasks.reopen(USER, ahead["id"], "open-a")
    assert _reminder(ahead["id"])["status"] == "pending"

    passed = tasks.create(USER, "Passed", _local_in(-60), ZONE, "p")
    tasks.complete(USER, passed["id"], "done-p")
    tasks.reopen(USER, passed["id"], "open-p")
    assert _reminder(passed["id"])["status"] != "pending"


def test_update_task_stale_expected_or_done_is_refused(records_db):
    task = tasks.create(USER, "Call", "2030-01-15", ZONE, "c")
    after = {"title": "Call", "due_at_utc": task["due_at_utc"], "legacy_due_date": ""}
    tasks.edit(USER, task["id"], "Call mum", None, ZONE, "user-edit")
    with pytest.raises(store.StaleVersion):
        tasks.edit(USER, task["id"], "Call", None, ZONE, "undo-1", expected=after)
    other = tasks.create(USER, "Shop", "", ZONE, "s")
    tasks.complete(USER, other["id"], "done")
    with pytest.raises(store.StaleVersion):
        tasks.edit(USER, other["id"], "Shop", None, ZONE, "undo-2", expected={
            "title": "Shop", "due_at_utc": "", "legacy_due_date": ""})


def test_update_deadline_keeps_title_and_returns_before(records_db):
    task = tasks.create(USER, "Call", "2030-01-15", ZONE, "c")
    changed = tasks.update(USER, task["id"], None, "2030-01-16", ZONE, "u")
    assert changed["found"] and changed["title"] == "Call"
    assert changed["before"]["due_at_utc"] == "2030-01-15T03:15:00Z"
    assert tasks.update(USER, 9999, None, "2030-01-16", ZONE, "u2") == {"found": False}


def test_model_update_renames_and_keeps_deadline_and_reminder(records_db):
    task = tasks.create(USER, "Gym", _local_in(60), ZONE, "c")
    queued = dict(_reminder(task["id"]))
    changed = tasks.update(USER, task["id"], " Swimming ", None, ZONE, "u")
    assert changed["title"] == "Swimming" and changed["due_at_utc"] == task["due_at_utc"]
    assert changed["before"]["title"] == "Gym"
    assert dict(_reminder(task["id"])) == queued
    assert len(tasks.list_all(USER)) == 1
    # A retry gets the first answer.
    assert tasks.update(USER, task["id"], " Swimming ", None, ZONE, "u") == changed


def test_model_update_changes_both_at_once(records_db):
    task = tasks.create(USER, "Gym", "2030-01-15", ZONE, "c")
    changed = tasks.update(USER, task["id"], "Swimming", "2030-01-16", ZONE, "u")
    assert (changed["title"], changed["due_at_utc"]) == ("Swimming", "2030-01-16T03:15:00Z")


def test_renamed_task_is_reminded_by_its_new_name(records_db):
    task = tasks.create(USER, "Gym", _local_in(10), ZONE, "c")
    tasks.update(USER, task["id"], "Swimming", None, ZONE, "u")
    assert [r["title"] for r in tasks.claim_due_task_reminders(5, "w")] == ["Swimming"]


def test_undo_of_a_rename_is_refused_after_a_user_edit(records_db):
    task = tasks.create(USER, "Gym", "", ZONE, "c")
    tasks.update(USER, task["id"], "Swimming", None, ZONE, "u")
    after = {"title": "Swimming", "due_at_utc": "", "legacy_due_date": ""}
    tasks.edit(USER, task["id"], "Swim club", None, ZONE, "user-edit")
    with pytest.raises(store.StaleVersion):
        tasks.edit(USER, task["id"], "Gym", None, ZONE, "undo", expected=after)


@pytest.mark.parametrize("title", ["  ", "x" * 201])
def test_model_update_refuses_a_bad_title(records_db, title):
    task = tasks.create(USER, "Gym", "", ZONE, "c")
    with pytest.raises(store.InvalidInput):
        tasks.update(USER, task["id"], title, None, ZONE, "u")
    assert tasks.get(USER, task["id"])["title"] == "Gym"


def test_update_rpc_from_the_model_renames(run_records):
    async def scenario(stub, meta):
        made = json.loads((await stub.CreateTask(records_pb2.CreateTaskRequest(
            title="Gym", due_at_local="2030-01-15", key="k1"),
            metadata=meta(USER, ZONE))).task_json)
        changed = json.loads((await stub.UpdateTask(records_pb2.UpdateTaskRequest(
            id=made["id"], title="Swimming", keep_deadline=True, deadline_only=True, key="k2"),
            metadata=meta(USER, ZONE))).task_json)
        assert (changed["title"], changed["due_at_utc"]) == ("Swimming", made["due_at_utc"])

    run_records(scenario)


def test_clear_and_delete_drop_reminders_and_blank_answers(records_db):
    from backend.records import items

    first = tasks.create(USER, "Secret plan", "2030-01-15", ZONE, "c1")
    tasks.create(USER, "Other", "", ZONE, "c2")
    tasks.create(OTHER, "Theirs", "", ZONE, "c3")
    assert tasks.delete(USER, first["id"], "d") == {"success": True}
    assert _reminder(first["id"]) is None
    assert "Secret plan" not in json.dumps(items.stored_answer(USER, "c1"))
    assert tasks.clear(USER, "clear") == {"deleted_count": 1}
    assert tasks.list_all(USER) == [] and len(tasks.list_all(OTHER)) == 1


def test_claim_ack_and_gone_subscription(records_db):
    task = tasks.create(USER, "Submit", _local_in(10), ZONE, "c")
    tasks.save_push_subscription(USER, ENDPOINT, "key", "auth")
    claimed = tasks.claim_due_task_reminders(10, lease_owner="w1")
    assert [j["task_id"] for j in claimed] == [task["id"]]
    assert tasks.claim_due_task_reminders(10, lease_owner="w2") == []  # leased
    tasks.delete_push_subscription_by_endpoint(USER, ENDPOINT)
    assert tasks.get_push_subscriptions(USER) == []
    assert tasks.mark_task_reminder_sent(task["id"], "w1")
    assert _reminder(task["id"])["status"] == "sent"


def test_task_rpcs_use_the_identity_timezone(run_records):
    async def scenario(stub, meta):
        made = await stub.CreateTask(records_pb2.CreateTaskRequest(
            title="Pay rent", due_at_local="2030-01-15", key="k1"),
            metadata=meta(USER, ZONE))
        task = json.loads(made.task_json)
        assert task["due_at_utc"] == "2030-01-15T03:15:00Z"
        listed = await stub.ListTasks(records_pb2.Empty(), metadata=meta(USER, ZONE))
        assert [t["id"] for t in json.loads(listed.tasks_json)] == [task["id"]]
        assert await code_of(stub.GetTask(records_pb2.TaskRef(id=task["id"]),
                                          metadata=meta(OTHER))) == grpc.StatusCode.NOT_FOUND
        assert await code_of(stub.CreateTask(records_pb2.CreateTaskRequest(
            title=" ", key="k2"), metadata=meta(USER))) == grpc.StatusCode.INVALID_ARGUMENT
        done = await stub.CompleteTask(records_pb2.TaskWrite(id=task["id"], key="k3"),
                                       metadata=meta(USER))
        assert done.success
        assert await code_of(stub.UpdateTask(records_pb2.UpdateTaskRequest(
            id=task["id"], title="Pay rent", keep_deadline=True, key="k4",
            expected_json=json.dumps({"title": "Pay rent", "due_at_utc": task["due_at_utc"],
                                      "legacy_due_date": ""})),
            metadata=meta(USER))) == grpc.StatusCode.FAILED_PRECONDITION
        await stub.SavePushSubscription(records_pb2.PushSubscriptionRequest(
            endpoint=ENDPOINT, p256dh="key", auth="auth"), metadata=meta(USER))
        claimed = await stub.ClaimDueReminders(records_pb2.ClaimDueRemindersRequest(
            limit=5, lease_owner="w"), metadata=meta(None))
        assert list(claimed.reminders) == []  # its task is done

    run_records(scenario)


@pytest.mark.parametrize("words, utc", [
    ("2030-01-15 at 6pm", "2030-01-15T12:15:00Z"),
    ("2030-01-15 at 5 PM", "2030-01-15T11:15:00Z"),
    ("2030-01-15 at 6:30 pm", "2030-01-15T12:45:00Z"),
    ("2030-01-15 at 18:00", "2030-01-15T12:15:00Z"),
    ("2030-01-15 18:00", "2030-01-15T12:15:00Z"),
    ("2030-01-15", "2030-01-15T03:15:00Z"),
])
def test_a_date_with_a_worded_time_is_read(records_db, words, utc):
    # Seen live: the model sends "2027-01-22 at 6pm", was refused and asked again.
    assert tasks.create(USER, "Gym", words, ZONE, "c")["due_at_utc"] == utc


@pytest.mark.parametrize("words", ["2030-02-30 at 6pm", "2030-01-15 at 13pm", "2030-01-15 at noonish"])
def test_a_date_or_time_that_does_not_exist_is_refused(records_db, words):
    with pytest.raises(store.InvalidInput):
        tasks.create(USER, "Gym", words, ZONE, "c")
