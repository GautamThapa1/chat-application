"""Database tests for user-owned data and legacy-data migration."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from backend.chat.grpc_test_support import make_user
from backend.llm.embeddings import note_content_hash
import backend.chat.db as db
from backend.chat import memory_store


@pytest.fixture
def owners_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    db.init_db()
    user_a = make_user("alice", "correct-horse")
    user_b = make_user("bob", "another-horse")
    return user_a, user_b


def test_edit_message_updates_and_deletes_later_messages(owners_db):
    user_a, user_b = owners_db
    conversation = db.create_conversation(user_a, "Edit test")
    db.save_conversation(user_a, conversation["id"], "First", "First answer")
    db.save_conversation(user_a, conversation["id"], "Second", "Second answer")

    messages = db.get_conversation_messages(user_a, conversation["id"])
    first_user = next(row for row in messages if row["role"] == "user")

    success, content = db.edit_conversation_message(
        user_a,
        conversation["id"],
        first_user["id"],
        "Edited first",
    )
    assert success
    assert content == "Edited first"
    remaining = db.get_conversation_messages(user_a, conversation["id"])
    assert [row["content"] for row in remaining] == ["Edited first"]

    assert not db.edit_conversation_message(
        user_b,
        conversation["id"],
        first_user["id"],
        "Private edit",
    )[0]


def test_saving_after_an_edit_does_not_duplicate_the_user_message(owners_db):
    user_a, _ = owners_db
    conversation = db.create_conversation(user_a, "Edit save")
    db.save_conversation(user_a, conversation["id"], "Hi", "Hello", "r1")
    first_user = db.get_conversation_messages(user_a, conversation["id"])[0]

    # The websocket does exactly this: edit first, then save the new answer.
    db.edit_conversation_message(user_a, conversation["id"], first_user["id"], "Hi there")
    db.save_conversation(user_a, conversation["id"], "Hi there", "New answer", "r2")

    rows = db.get_conversation_messages(user_a, conversation["id"])
    assert [(row["role"], row["content"]) for row in rows] == [
        ("user", "Hi there"),
        ("assistant", "New answer"),
    ]


def test_saving_the_same_text_after_an_answered_turn_still_adds_a_pair(owners_db):
    user_a, _ = owners_db
    conversation = db.create_conversation(user_a, "Repeat")
    db.save_conversation(user_a, conversation["id"], "Hi", "Hello", "r1")
    db.save_conversation(user_a, conversation["id"], "Hi", "Hello again", "r2")

    rows = db.get_conversation_messages(user_a, conversation["id"])
    assert [row["role"] for row in rows] == [
        "user", "assistant", "user", "assistant",
    ]


def test_regenerate_context_and_assistant_replacement(owners_db):
    user_a, _ = owners_db
    conversation = db.create_conversation(user_a, "Regenerate test")
    db.save_conversation(user_a, conversation["id"], "Question", "Old answer")
    db.save_conversation(user_a, conversation["id"], "Later", "Later answer")

    messages = db.get_conversation_messages(user_a, conversation["id"])
    first_assistant = next(row for row in messages if row["role"] == "assistant")

    success, user_content, history = db.get_regeneration_context(
        user_a,
        conversation["id"],
        first_assistant["id"],
    )
    assert success
    assert user_content == "Question"
    assert history == []

    assert db.replace_assistant_response(
        user_a,
        conversation["id"],
        first_assistant["id"],
        "New answer",
        "regenerate-request",
    )
    remaining = db.get_conversation_messages(user_a, conversation["id"])
    assert [row["content"] for row in remaining] == ["Question", "New answer"]

    # The same request ID does not create or replace the response twice.
    assert db.replace_assistant_response(
        user_a,
        conversation["id"],
        first_assistant["id"],
        "Should not replace",
        "regenerate-request",
    )
    remaining = db.get_conversation_messages(user_a, conversation["id"])
    assert remaining[-1]["content"] == "New answer"


def test_first_user_message_sets_a_short_relevant_conversation_title(owners_db):
    user_a, _ = owners_db
    conversation = db.create_conversation(user_a)

    db.save_conversation(
        user_a,
        conversation["id"],
        "Could you help me plan a weekend trip to Pokhara? Include hiking.",
        "Sure, let's plan it.",
    )
    db.save_conversation(
        user_a,
        conversation["id"],
        "Also suggest restaurants.",
        "Here are some options.",
    )

    rows, _ = db.list_conversations(user_a)
    assert rows[0]["title"] == "Plan a weekend trip to Pokhara"


def test_notes_are_isolated_by_owner(owners_db):
    user_a, user_b = owners_db
    note_id = db.save_note(user_a, "Grocery", "milk, eggs, bread")

    assert note_id > 0
    assert db.search_notes(user_a, "milk")[0]["title"] == "Grocery"
    assert db.search_notes(user_b, "milk") == []


def test_memories_use_separate_owner_scoped_storage(owners_db):
    user_a, user_b = owners_db
    note_id = db.save_note(user_a, "Preference", "Prefers concise answers")
    memory_id = memory_store.save_memory(
        user_a, "Answer style", "Prefers concise answers"
    )

    note_rows = db.search_notes(user_a, "concise")
    assert [(row["id"], row["title"]) for row in note_rows] == [
        (note_id, "Preference")
    ]
    assert [row["id"] for row in memory_store.search_memories(user_a, "concise")] == [
        memory_id
    ]
    assert memory_store.search_memories(user_b, "concise") == []
    memories, total_count = memory_store.list_memories(user_a)
    assert total_count == 1
    assert [row["id"] for row in memories] == [memory_id]


def test_memory_embeddings_are_separate_and_deleted_with_the_memory(
    owners_db, monkeypatch,
):
    user_a, user_b = owners_db
    memory_id = memory_store.save_memory(
        user_a, "Project", "A stable project context"
    )
    content_hash = note_content_hash("Project", "A stable project context")
    assert memory_store.upsert_memory_embedding(
        user_a, memory_id, [1.0, 0.0], "test-model", content_hash
    )

    assert memory_store.update_memory(
        user_a, memory_id, "Project", "An updated project context"
    )
    assert not memory_store.upsert_memory_embedding(
        user_a, memory_id, [1.0, 0.0], "test-model", content_hash
    )
    updated_hash = note_content_hash("Project", "An updated project context")
    assert memory_store.upsert_memory_embedding(
        user_a, memory_id, [0.0, 1.0], "test-model", updated_hash
    )
    assert not memory_store.delete_memory(user_b, memory_id)
    assert memory_store.delete_memory(user_a, memory_id)
    assert not memory_store.upsert_memory_embedding(
        user_a, memory_id, [0.0, 1.0], "test-model", updated_hash
    )
    assert memory_store.search_memories(user_a, "stable project") == []



def test_mutation_idempotency_retries_and_payload_conflicts(owners_db):
    user_a, user_b = owners_db

    first = db.save_note_idempotent(
        user_a, "Retry note", "same payload", "save-key"
    )
    repeated = db.save_note_idempotent(
        user_a, "Retry note", "same payload", "save-key"
    )
    assert repeated == first
    assert db.search_notes(user_a, "Retry note")[0]["id"] == first["id"]
    assert len(db.search_notes(user_a, "Retry note")) == 1

    with pytest.raises(db.IdempotencyConflict):
        db.save_note_idempotent(
            user_a, "Different", "payload", "save-key"
        )
    # Key scope includes user_id, so the same key is independent for another owner.
    other_owner = db.save_note_idempotent(
        user_b, "Retry note", "same payload", "save-key"
    )
    assert other_owner["id"] != first["id"]

    clear_first = db.clear_notes_idempotent(user_a, "clear-key")
    clear_repeated = db.clear_notes_idempotent(user_a, "clear-key")
    assert clear_repeated == clear_first
    assert clear_repeated["deleted_count"] == 1


def test_mutation_idempotency_handles_concurrent_creates(owners_db):
    user_a, _ = owners_db

    # BEGIN IMMEDIATE serializes the key claim, so exactly one worker executes
    # the insert and both callers receive the same original note response.
    def create():
        return db.save_note_idempotent(
            user_a, "Concurrent", "one note", "concurrent-key"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: create(), range(2)))

    assert results[0] == results[1]
    assert len(db.search_notes(user_a, "Concurrent")) == 1


def test_stale_embedding_upsert_cannot_replace_updated_note(owners_db):
    user_a, _ = owners_db
    note_id = db.save_note(user_a, "Old", "first content")
    old_hash = note_content_hash("Old", "first content")

    assert db.update_note(user_a, note_id, "New", "second content")
    assert not db.upsert_note_embedding(
        user_a,
        note_id,
        [1.0, 0.0],
        "test-model",
        old_hash,
    )

    new_hash = note_content_hash("New", "second content")
    assert db.upsert_note_embedding(
        user_a,
        note_id,
        [0.0, 1.0],
        "test-model",
        new_hash,
    )


def test_missing_note_embeddings_are_backfilled_idempotently(owners_db):
    user_a, _ = owners_db
    note_id = db.save_note(user_a, "Research", "renewable energy")
    conn = db.get_connection()
    try:
        conn.execute(
            "DELETE FROM item_embedding_jobs WHERE item_id = ?",
            (note_id,),
        )
    finally:
        conn.close()

    db.init_db()
    db.init_db()

    jobs = db.get_pending_note_embeddings()
    assert [job["id"] for job in jobs] == [note_id]


def test_embedding_upsert_is_idempotent_and_requires_current_note_content(owners_db):
    user_a, _ = owners_db
    note_id = db.save_note(user_a, "Research", "renewable energy")
    content_hash = note_content_hash("Research", "renewable energy")

    assert db.upsert_note_embedding(
        user_a, note_id, [1.0, 0.0], "test-model", content_hash
    )
    assert db.upsert_note_embedding(
        user_a, note_id, [0.8, 0.2], "test-model", content_hash
    )

    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM item_vectors WHERE item_id = ?",
            (note_id,),
        ).fetchone()[0] == 1
        assert "embedding" not in {
            row[1] for row in conn.execute("PRAGMA table_info(item_vectors)")
        }
        assert conn.execute(
            "SELECT COUNT(*) FROM item_embedding_jobs WHERE item_id = ?",
            (note_id,),
        ).fetchone()[0] == 0
    finally:
        conn.close()

    assert not db.upsert_note_embedding(
        user_a, note_id, [1.0, 0.0], "test-model", "stale-content"
    )


def test_note_updates_requeue_embeddings_and_clear_cascades_index(owners_db):
    user_a, _ = owners_db
    note_id = db.save_note(user_a, "Draft", "old content")
    assert db.upsert_note_embedding(
        user_a,
        note_id,
        [1.0, 0.0],
        "test-model",
        note_content_hash("Draft", "old content"),
    )

    assert not db.update_note(user_a + 1, note_id, "Private", "not owned")
    assert [
        row["id"]
        for row in db.search_notes_hybrid(user_a, "", [1.0, 0.0], "test-model")
    ] == [note_id]

    assert db.update_note(user_a, note_id, "Final", "new content")
    jobs = db.get_pending_note_embeddings()
    assert [(job["id"], job["title"], job["content"]) for job in jobs] == [
        (note_id, "Final", "new content")
    ]

    assert db.upsert_note_embedding(
        user_a,
        note_id,
        [0.0, 1.0],
        "test-model",
        note_content_hash("Final", "new content"),
    )
    assert db.clear_notes(user_a) == 1
    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM item_vectors WHERE item_id = ?",
            (note_id,),
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM item_embedding_jobs WHERE item_id = ?",
            (note_id,),
        ).fetchone()[0] == 0
    finally:
        conn.close()
    assert db.search_notes_hybrid(user_a, "", [0.0, 1.0], "test-model") == []


def test_hybrid_search_ranks_semantically_and_isolates_users(owners_db):
    user_a, user_b = owners_db
    relevant_id = db.save_note(user_a, "Garden", "How to grow tomatoes")
    unrelated_id = db.save_note(user_a, "Travel", "Packing for a trip")
    private_id = db.save_note(user_b, "Private garden", "tomato plan")
    for user_id, note_id, title, content, vector in [
        (user_a, relevant_id, "Garden", "How to grow tomatoes", [1.0, 0.0]),
        (user_a, unrelated_id, "Travel", "Packing for a trip", [0.0, 1.0]),
        (user_b, private_id, "Private garden", "tomato plan", [1.0, 0.0]),
    ]:
        assert db.upsert_note_embedding(
            user_id,
            note_id,
            vector,
            "test-model",
            note_content_hash(title, content),
        )

    results = db.search_notes_hybrid(
        user_a, "", [1.0, 0.0], "test-model"
    )
    assert [note["id"] for note in results] == [relevant_id, unrelated_id]
    assert private_id not in {note["id"] for note in results}


def test_embedding_failures_are_scheduled_for_retry_without_losing_note(owners_db):
    user_a, _ = owners_db
    note_id = db.save_note(user_a, "Persistent", "saved before embedding")

    db.record_note_embedding_failure(note_id, "temporary API failure")

    conn = db.get_connection()
    try:
        job = conn.execute(
            "SELECT attempts, next_attempt_at, last_error "
            "FROM item_embedding_jobs WHERE item_id = ?",
            (note_id,),
        ).fetchone()
        assert job["attempts"] == 1
        assert job["next_attempt_at"] > 0
        assert job["last_error"] == "temporary API failure"
    finally:
        conn.close()
    assert db.search_notes(user_a, "saved before embedding")[0]["id"] == note_id
    assert db.get_pending_note_embeddings() == []
    conn = db.get_connection()
    try:
        with conn:
            conn.execute(
                "UPDATE item_embedding_jobs SET next_attempt_at = 0 WHERE item_id = ?",
                (note_id,),
            )
    finally:
        conn.close()
    assert [job["id"] for job in db.get_pending_note_embeddings()] == [note_id]


def test_search_notes_is_case_insensitive_and_owner_scoped(owners_db):
    user_a, user_b = owners_db
    db.save_note(user_a, "Meeting", "discuss Q4 roadmap")
    db.save_note(user_a, "Shopping", "buy a new laptop")
    db.save_note(user_b, "Roadmap", "private plan")

    hits = db.search_notes(user_a, "roadmap")
    assert len(hits) == 1 and hits[0]["title"] == "Meeting"
    assert db.search_notes(user_a, "LAPTOP")[0]["title"] == "Shopping"
    assert db.search_notes(user_b, "roadmap")[0]["title"] == "Roadmap"


def test_clear_notes_deletes_only_the_owners_notes(owners_db):
    user_a, user_b = owners_db
    db.save_note(user_a, "First", "first note")
    db.save_note(user_a, "Second", "second note")
    db.save_note(user_b, "Private", "another user's note")

    assert db.clear_notes(user_a) == 2
    assert db.search_notes(user_a, "") == []
    assert [note["title"] for note in db.search_notes(user_b, "")] == ["Private"]
    assert db.clear_notes(user_a) == 0


def test_delete_note_is_owner_scoped_and_cleans_up_its_vector(owners_db, monkeypatch):
    user_a, user_b = owners_db
    note_id = db.save_note(user_a, "Project", "A stable project context")
    other_note_id = db.save_note(user_b, "Private", "Another user's memory")
    content_hash = note_content_hash("Project", "A stable project context")
    assert db.upsert_note_embedding(
        user_a, note_id, [1.0, 0.0], "test-model", content_hash
    )

    assert not db.delete_note(user_b, note_id)
    assert db.delete_note(user_a, note_id)
    assert not db.delete_note(user_a, note_id)
    assert db.search_notes(user_a, "stable project") == []
    assert [note["id"] for note in db.search_notes(user_b, "memory")] == [
        other_note_id
    ]
    assert not db.upsert_note_embedding(
        user_a, note_id, [1.0, 0.0], "test-model", content_hash
    )

    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM item_vectors WHERE item_id = ?",
            (note_id,),
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM item_embedding_jobs WHERE item_id = ?",
            (note_id,),
        ).fetchone()[0] == 0
    finally:
        conn.close()


def test_tasks_are_isolated_and_updates_check_owner(owners_db):
    user_a, user_b = owners_db
    assert db.set_user_timezone(user_a, "America/Los_Angeles")
    task_a = db.create_task(
        user_a, "Write report", due_at_local="2099-12-01"
    )
    task_b = db.create_task(user_b, "Private task")

    assert task_a > 0 and task_b > 0
    task = db.get_tasks(user_a)[0]
    assert task["title"] == "Write report"
    assert task["due_at_utc"] == "2099-12-01T17:00:00Z"
    assert task["timezone"] == "America/Los_Angeles"
    conn = db.get_connection()
    try:
        reminder = conn.execute(
            "SELECT scheduled_at, status FROM task_reminders WHERE task_id = ?",
            (task_a,),
        ).fetchone()
        deadline = int(
            datetime(2099, 12, 1, 17, tzinfo=timezone.utc).timestamp()
        )
        assert reminder["scheduled_at"] == deadline - 15 * 60
        assert reminder["status"] == "pending"
    finally:
        conn.close()
    assert [task["title"] for task in db.get_tasks(user_b)] == ["Private task"]
    assert db.complete_task(user_b, task_a) is False
    assert db.get_tasks(user_a)[0]["completed"] is False
    assert db.complete_task(user_a, task_a) is True
    assert db.get_tasks(user_a)[0]["completed"] is True
    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT status FROM task_reminders WHERE task_id = ?",
            (task_a,),
        ).fetchone()["status"] == "cancelled"
    finally:
        conn.close()


def test_task_deadline_update_reuses_pending_reminder(owners_db):
    user_id, _ = owners_db
    assert db.set_user_timezone(user_id, "America/Los_Angeles")
    task_id = db.create_task(
        user_id, "Submit project", due_at_local="2099-12-01"
    )

    updated = db.update_task_deadline_idempotent(
        user_id,
        task_id,
        "2099-12-02T10:30",
        "reschedule-project",
    )

    assert updated["found"] is True
    assert updated["due_at_utc"] == "2099-12-02T18:30:00Z"
    conn = db.get_connection()
    try:
        rows = conn.execute(
            "SELECT scheduled_at, status FROM task_reminders WHERE task_id = ?",
            (task_id,),
        ).fetchall()
        assert len(rows) == 1
        deadline = int(
            datetime(2099, 12, 2, 18, 30, tzinfo=timezone.utc).timestamp()
        )
        assert rows[0]["scheduled_at"] == deadline - 15 * 60
        assert rows[0]["status"] == "pending"
        with conn:
            conn.execute(
                "UPDATE task_reminders SET status = 'sent' WHERE task_id = ?",
                (task_id,),
            )
    finally:
        conn.close()
    db.update_task_deadline(
        user_id,
        task_id,
        "2099-12-02T10:30",
    )
    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT status FROM task_reminders WHERE task_id = ?",
            (task_id,),
        ).fetchone()["status"] == "sent"
    finally:
        conn.close()


def test_relative_deadlines_preserve_explicit_local_times(owners_db):
    from zoneinfo import ZoneInfo

    user_id, _ = owners_db
    assert db.set_user_timezone(user_id, "Asia/Kathmandu")
    zone = ZoneInfo("Asia/Kathmandu")
    today = datetime.now(zone).date()
    examples = [
        ("tomorrow at 3 PM", 1, "3:00 PM"),
        ("tomorrow at 3:00 PM", 1, "3:00 PM"),
        ("today at 9 AM", 0, "9:00 AM"),
        ("today at 09:30 AM", 0, "9:30 AM"),
        ("tomorrow at 15:00", 1, "3:00 PM"),
        ("tomorrow", 1, "9:00 AM"),
        ("tomorrow at 3:30 PM", 1, "3:30 PM"),
    ]

    for expression, day_offset, expected_time in examples:
        task_id = db.create_task(
            user_id,
            "Afternoon meeting",
            due_at_local=expression,
        )
        task = next(
            task
            for task in db.get_tasks(user_id)
            if task["id"] == task_id
        )
        expected = datetime.combine(
            today + timedelta(days=day_offset),
            datetime.strptime(expected_time, "%I:%M %p").time(),
            tzinfo=zone,
        ).astimezone(timezone.utc)
        assert task["due_at_utc"] == (
            expected.isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        ), expression


def test_timezone_change_migrates_legacy_date_only_tasks(owners_db):
    user_id, _ = owners_db
    conn = db.get_connection()
    try:
        with conn:
            cursor = conn.execute(
                """INSERT INTO tasks (user_id, title, due_date)
                   VALUES (?, ?, ?)""",
                (user_id, "Legacy task", "2099-12-01"),
            )
            task_id = cursor.lastrowid
    finally:
        conn.close()

    assert db.set_user_timezone(user_id, "America/Los_Angeles")
    task = next(task for task in db.get_tasks(user_id) if task["id"] == task_id)
    assert task["due_at_utc"] == "2099-12-01T17:00:00Z"
    assert task["legacy_due_date"] == ""


def test_nonexistent_local_deadline_is_rejected(owners_db):
    user_id, _ = owners_db
    assert db.set_user_timezone(user_id, "America/Los_Angeles")

    with pytest.raises(ValueError, match="nonexistent local time"):
        db.create_task(
            user_id,
            "Spring transition",
            due_at_local="2026-03-08T02:30",
        )


def test_push_subscriptions_reject_non_push_endpoints(owners_db):
    user_id, _ = owners_db

    with pytest.raises(ValueError, match="supported HTTPS push service"):
        db.save_push_subscription(
            user_id,
            "http://127.0.0.1:8080/internal",
            "p256dh",
            "auth",
        )


def test_due_reminder_is_claimed_once_and_cancelled_on_completion(owners_db):
    user_id, _ = owners_db
    deadline = (
        datetime.now(timezone.utc).replace(microsecond=0)
        + timedelta(minutes=5)
    )
    task_id = db.create_task(
        user_id,
        "Soon",
        due_at_local=deadline.isoformat(),
    )

    reminders = db.claim_due_task_reminders(
        lease_owner="worker-one"
    )

    assert [item["task_id"] for item in reminders] == [task_id]
    assert db.task_reminder_is_sendable(task_id, "worker-one")
    assert db.claim_due_task_reminders(lease_owner="worker-two") == []
    assert db.complete_task(user_id, task_id)
    assert not db.task_reminder_is_sendable(task_id, "worker-one")



def _reminder(task_id):
    conn = db.get_connection()
    try:
        return conn.execute(
            "SELECT scheduled_at, status FROM task_reminders WHERE task_id = ?",
            (task_id,),
        ).fetchone()
    finally:
        conn.close()


def test_reopen_task_is_owner_scoped_and_restores_its_reminder(owners_db):
    user_a, user_b = owners_db
    task_id = db.create_task(user_a, "Call mum", due_at_local="2099-12-01T17:00")
    assert db.complete_task(user_a, task_id)
    assert _reminder(task_id)["status"] == "cancelled"

    assert db.reopen_task_idempotent(user_b, task_id, "")["success"] is False
    assert db.get_tasks(user_a)[0]["completed"] is True

    assert db.reopen_task_idempotent(user_a, task_id, "reopen-1") == {"success": True}
    assert db.get_tasks(user_a)[0]["completed"] is False
    assert _reminder(task_id)["status"] == "pending"
    # The same key is a retry, not a second change.
    assert db.reopen_task_idempotent(user_a, task_id, "reopen-1") == {"success": True}
    assert db.reopen_task_idempotent(user_a, 999_999, "")["success"] is False


def test_reopen_task_does_not_resend_or_revive_past_reminders(owners_db):
    user_id, _ = owners_db
    sent = db.create_task(user_id, "Sent already", due_at_local="2099-12-01T17:00")
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("UPDATE task_reminders SET status = 'sent' WHERE task_id = ?", (sent,))
    finally:
        conn.close()
    assert db.complete_task(user_id, sent)  # a sent reminder is not cancelled
    assert db.reopen_task_idempotent(user_id, sent, "")["success"]
    assert _reminder(sent)["status"] == "sent"

    past = db.create_task(user_id, "Was due", due_at_local="2000-01-01T09:00")
    assert db.complete_task(user_id, past)
    assert db.reopen_task_idempotent(user_id, past, "")["success"]
    assert _reminder(past)["status"] == "expired"

    undated = db.create_task(user_id, "Some day")
    assert db.complete_task(user_id, undated)
    assert db.reopen_task_idempotent(user_id, undated, "")["success"]
    assert _reminder(undated) is None
    assert {t["id"]: t["completed"] for t in db.get_tasks(user_id)} == {
        sent: False, past: False, undated: False}


def test_edit_task_changes_title_and_keeps_or_changes_the_deadline(owners_db):
    user_a, user_b = owners_db
    assert db.set_user_timezone(user_a, "Asia/Kathmandu")
    task_id = db.create_task(user_a, "Call mum", due_at_local="2099-12-01T17:00")
    before = _reminder(task_id)

    assert db.edit_task_idempotent(user_b, task_id, "Mine now", None, "") == {"found": False}

    renamed = db.edit_task_idempotent(user_a, task_id, "  Call mum and dad ", None, "edit-1")
    assert renamed["found"] is True
    assert renamed["title"] == "Call mum and dad"
    assert renamed["due_at_utc"] == "2099-12-01T11:15:00Z"
    assert tuple(_reminder(task_id)) == tuple(before)

    moved = db.edit_task_idempotent(user_a, task_id, None, "2099-12-02T09:00", "")
    assert (moved["title"], moved["due_at_utc"]) == ("Call mum and dad", "2099-12-02T03:15:00Z")
    assert _reminder(task_id)["status"] == "pending"

    cleared = db.edit_task_idempotent(user_a, task_id, None, "", "")
    assert cleared["due_at_utc"] == ""
    assert _reminder(task_id) is None
    assert db.get_tasks(user_b) == []


def test_edit_task_refuses_blank_titles_and_unreadable_deadlines(owners_db):
    user_id, _ = owners_db
    task_id = db.create_task(user_id, "Call mum")
    with pytest.raises(db.InvalidInput):
        db.edit_task_idempotent(user_id, task_id, "   ", None, "")
    with pytest.raises(db.InvalidInput):
        db.edit_task_idempotent(user_id, task_id, "x" * 201, None, "")
    with pytest.raises(db.InvalidInput):
        db.edit_task_idempotent(user_id, task_id, "New", "not a date", "")
    assert db.get_tasks(user_id)[0]["title"] == "Call mum", "nothing changed"


def test_edit_task_keeps_a_done_task_quiet(owners_db):
    user_id, _ = owners_db
    task_id = db.create_task(user_id, "Done one", due_at_local="2099-12-01T17:00")
    assert db.complete_task(user_id, task_id)
    db.edit_task_idempotent(user_id, task_id, None, "2099-12-03T17:00", "")
    assert _reminder(task_id) is None
    assert db.reopen_task_idempotent(user_id, task_id, "")["success"]
    assert _reminder(task_id)["status"] == "pending"


def test_delete_task_and_clear_tasks_are_owner_scoped(owners_db):
    user_a, user_b = owners_db
    first = db.create_task(user_a, "First")
    db.create_task(user_a, "Second")
    private = db.create_task(user_b, "Private task")

    assert db.delete_task(user_b, first) is False  # not B's task
    assert len(db.get_tasks(user_a)) == 2
    assert db.delete_task(user_a, first) is True
    assert db.delete_task(user_a, first) is False  # already gone
    assert [task["title"] for task in db.get_tasks(user_a)] == ["Second"]

    assert db.clear_tasks(user_a) == 1
    assert db.get_tasks(user_a) == []
    assert db.clear_tasks(user_a) == 0
    assert [task["id"] for task in db.get_tasks(user_b)] == [private]


def test_delete_and_clear_tasks_are_idempotent_with_a_key(owners_db):
    user_a, _ = owners_db
    task = db.create_task(user_a, "Once")
    db.create_task(user_a, "Twice")

    first = db.delete_task_idempotent(user_a, task, "delete-key")
    repeat = db.delete_task_idempotent(user_a, task, "delete-key")
    assert first == repeat == {"success": True}  # a retry repeats the original answer

    cleared = db.clear_tasks_idempotent(user_a, "clear-tasks-key")
    retried = db.clear_tasks_idempotent(user_a, "clear-tasks-key")
    assert cleared == retried == {"deleted_count": 1}


def test_conversations_messages_and_deletion_are_owner_scoped(owners_db):
    user_a, user_b = owners_db

    conversation_a = db.create_conversation(user_a)
    conversation_a2 = db.create_conversation(user_a)
    conversation_a3 = db.create_conversation(user_a)
    conversation_b = db.create_conversation(user_b)

    db.save_conversation(user_a, conversation_a["id"], "hello A", "reply A")
    db.save_conversation(user_a, conversation_a2["id"], "hello A2", "reply A2")
    db.save_conversation(user_a, conversation_a3["id"], "hello A3", "reply A3")
    db.save_conversation(user_b, conversation_b["id"], "hello B", "reply B")

    # First page: newest 2 conversations
    page_1, total_a = db.list_conversations(
        user_a, limit=2, offset=0
    )

    assert [row["id"] for row in page_1] == [
        conversation_a3["id"],
        conversation_a2["id"],
    ]
    assert total_a == 3

    # Second page: remaining conversation
    page_2, total_a = db.list_conversations(
        user_a, limit=2, offset=2
    )

    assert [row["id"] for row in page_2] == [
        conversation_a["id"]
    ]
    assert total_a == 3

    # User B must only see their own conversations
    page_b, total_b = db.list_conversations(
        user_b, limit=20, offset=0
    )

    assert [row["id"] for row in page_b] == [
        conversation_b["id"]
    ]
    assert total_b == 1

    # Offset beyond available records returns an empty page
    empty_page, total = db.list_conversations(
        user_a, limit=2, offset=10
    )

    assert empty_page == []
    assert total == 3

    # Existing ownership checks
    assert db.get_conversation(user_b, conversation_a["id"]) is None
    assert db.get_conversation_messages(user_b, conversation_a["id"]) == []
    assert db.delete_conversation(user_b, conversation_a["id"]) is False

    assert len(db.get_conversation_messages(user_a, conversation_a["id"])) == 2
    assert db.delete_conversation(user_a, conversation_a["id"]) is True
    assert db.get_conversation_messages(user_a, conversation_a["id"]) == []
    assert db.get_conversation(user_b, conversation_b["id"]) is not None


def test_unowned_legacy_records_are_preserved_without_assignment(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    monkeypatch.setattr(db, "DB_PATH", str(path))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE notes (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE tasks (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            due_date TEXT,
            completed INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        INSERT INTO messages (role, content) VALUES ('user', 'old message');
        INSERT INTO notes (title, content) VALUES ('old note', 'old content');
        INSERT INTO tasks (title) VALUES ('old task');
    """)
    conn.close()

    db.init_db()
    db.init_db()

    conn = db.get_connection()
    try:
        assert {
            row[1] for row in conn.execute("PRAGMA table_info(conversations)")
        } >= {"conversation_id", "user_id", "title", "created_at", "updated_at"}
        assert {
            row[1] for row in conn.execute("PRAGMA table_info(messages)")
        } >= {"message_id", "conversation_id", "user_id", "role", "content", "created_at"}
        assert {"user_id", "kind"} <= {
            row[1] for row in conn.execute("PRAGMA table_info(items)")
        }
        assert "user_id" in {
            row[1] for row in conn.execute("PRAGMA table_info(tasks)")
        }
        assert conn.execute("SELECT content FROM legacy_messages").fetchone()[0] == "old message"
        assert conn.execute("SELECT title FROM legacy_notes").fetchone()[0] == "old note"
        assert conn.execute("SELECT title FROM legacy_tasks").fetchone()[0] == "old task"
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    finally:
        conn.close()


def test_migration_refuses_to_overwrite_an_existing_legacy_table(tmp_path, monkeypatch):
    path = tmp_path / "conflict.db"
    monkeypatch.setattr(db, "DB_PATH", str(path))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT);
        CREATE TABLE legacy_messages (id INTEGER PRIMARY KEY, content TEXT);
    """)
    conn.close()

    with pytest.raises(RuntimeError, match="legacy_messages already exists"):
        db.init_db()

    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='messages'"
        ).fetchone()
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='legacy_messages'"
        ).fetchone()
    finally:
        conn.close()


def test_plaintext_database_is_encrypted_and_data_is_preserved(
    tmp_path, monkeypatch,
):
    path = tmp_path / "plaintext.db"
    monkeypatch.setattr(db, "DB_PATH", str(path))
    monkeypatch.setenv("DATABASE_KEY", "test's-database-key")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE private_data (content TEXT)")
    conn.execute("INSERT INTO private_data VALUES ('preserved')")
    conn.commit()
    conn.close()

    conn = db.get_connection()
    try:
        assert conn.execute(
            "SELECT content FROM private_data"
        ).fetchone()["content"] == "preserved"
    finally:
        conn.close()

    with pytest.raises(sqlite3.DatabaseError):
        sqlite3.connect(path).execute("SELECT * FROM sqlite_master").fetchall()


def test_encrypted_database_rejects_a_different_key(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "encrypted.db"))
    monkeypatch.setenv("DATABASE_KEY", "original-database-key")
    db.init_db()
    monkeypatch.setenv("DATABASE_KEY", "different-database-key")

    with pytest.raises(RuntimeError, match="Could not open the database"):
        db.get_connection()


def test_database_requires_a_key(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "missing-key.db"))
    monkeypatch.setattr(db, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv("DATABASE_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Set DATABASE_KEY"):
        db.get_connection()


def test_list_conversations_rejects_invalid_limit(owners_db):
    user_a, _ = owners_db

    with pytest.raises(ValueError):
        db.list_conversations(user_a, limit=0)

    with pytest.raises(ValueError):
        db.list_conversations(user_a, limit=101)


def test_list_conversations_rejects_negative_offset(owners_db):
    user_a, _ = owners_db

    with pytest.raises(ValueError):
        db.list_conversations(user_a, limit=20, offset=-1)


def test_create_task_preserves_explicit_local_datetime(owners_db):
    user_id, _ = owners_db

    assert db.set_user_timezone(
        user_id,
        "Asia/Kathmandu"
    )

    task_id = db.create_task(
        user_id,
        "Exact time",
        due_at_local="2099-12-01T10:30"
    )

    task = next(
        task
        for task in db.get_tasks(user_id)
        if task["id"] == task_id
    )

    assert task["due_at_utc"] == "2099-12-01T04:45:00Z"

def test_relative_task_deadlines_use_user_timezone_and_preserve_time(
    owners_db
):
    user_id, _ = owners_db

    assert db.set_user_timezone(
        user_id,
        "Asia/Kathmandu"
    )

    from zoneinfo import ZoneInfo

    local_today = datetime.now(
        ZoneInfo("Asia/Kathmandu")
    ).date()

    task_id = db.create_task(
        user_id,
        "Today at nine",
        due_at_local="today at 9:00 AM"
    )

    task = next(
        task
        for task in db.get_tasks(user_id)
        if task["id"] == task_id
    )

    expected = datetime.combine(
        local_today,
        datetime.min.time().replace(hour=9),
        tzinfo=ZoneInfo("Asia/Kathmandu")
    ).astimezone(timezone.utc)

    assert task["due_at_utc"] == (
        expected.isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )

def test_relative_date_without_time_defaults_to_nine_am(owners_db):
    user_id, _ = owners_db

    assert db.set_user_timezone(
        user_id,
        "Asia/Kathmandu"
    )

    from zoneinfo import ZoneInfo

    tomorrow = (
        datetime.now(ZoneInfo("Asia/Kathmandu")).date()
        + timedelta(days=1)
    )

    task_id = db.create_task(
        user_id,
        "Tomorrow",
        due_at_local="tomorrow"
    )

    task = next(
        task
        for task in db.get_tasks(user_id)
        if task["id"] == task_id
    )

    expected = datetime.combine(
        tomorrow,
        datetime.min.time().replace(hour=9),
        tzinfo=ZoneInfo("Asia/Kathmandu")
    ).astimezone(timezone.utc)

    assert task["due_at_utc"] == (
        expected.isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def test_failed_idempotent_write_leaves_nothing(owners_db, monkeypatch):
    user_a, _ = owners_db
    real = db._schedule_task_reminder

    def fail(*args):
        raise RuntimeError("injected")

    monkeypatch.setattr(db, "_schedule_task_reminder", fail)
    with pytest.raises(RuntimeError):
        db.create_task_idempotent(user_a, "Once", "", "task-key")
    assert db.get_tasks(user_a) == []

    monkeypatch.setattr(db, "_schedule_task_reminder", real)
    db.create_task_idempotent(user_a, "Once", "", "task-key")
    assert [task["title"] for task in db.get_tasks(user_a)] == ["Once"]


def test_confirmation_is_scoped_single_use_and_expires(owners_db):
    user_a, user_b = owners_db
    cid = db.create_conversation(user_a)["id"]
    db.save_note(user_a, "keep", "body")
    db.create_pending_confirmation(user_a, cid, "clear_notes", "tok")

    with pytest.raises(db.ConfirmationInvalid):
        db.clear_notes_idempotent(user_b, "k0", confirmation=(cid, "tok"))
    with pytest.raises(db.ConfirmationInvalid):
        db.clear_tasks_idempotent(user_a, "k1", confirmation=(cid, "tok"))
    assert db.clear_notes_idempotent(
        user_a, "k2", confirmation=(cid, "tok")
    ) == {"deleted_count": 1}

    db.save_note(user_a, "new", "body")
    with pytest.raises(db.ConfirmationInvalid):
        db.clear_notes_idempotent(user_a, "k3", confirmation=(cid, "tok"))
    db.create_pending_confirmation(
        user_a, cid, "clear_notes", "late", ttl_seconds=-1
    )
    with pytest.raises(db.ConfirmationInvalid):
        db.clear_notes_idempotent(user_a, "k4", confirmation=(cid, "late"))
    assert len(db.search_notes(user_a, "")) == 1


def _due_day(user_id, expression):
    task_id = db.create_task(user_id, "Watch ufc", due_at_local=expression)
    task = next(t for t in db.get_tasks(user_id) if t["id"] == task_id)
    from zoneinfo import ZoneInfo
    local = datetime.fromisoformat(task["due_at_utc"].replace("Z", "+00:00")).astimezone(
        ZoneInfo("Asia/Kathmandu"))
    return local.date(), local.strftime("%-I:%M %p")


@pytest.mark.parametrize("expression, weekday, time", [
    ("sunday", 6, "9:00 AM"),            # seen live: "Watch ufc on sunday" was refused
    ("Sunday", 6, "9:00 AM"),
    ("on sunday", 6, "9:00 AM"),
    ("this Sun", 6, "9:00 AM"),
    ("friday at 6 PM", 4, "6:00 PM"),
    ("next tues at 07:30", 1, "7:30 AM"),
])
def test_a_weekday_deadline_is_the_next_one_coming(owners_db, expression, weekday, time):
    from zoneinfo import ZoneInfo
    user_id, _ = owners_db
    assert db.set_user_timezone(user_id, "Asia/Kathmandu")
    today = datetime.now(ZoneInfo("Asia/Kathmandu")).date()
    day, at = _due_day(user_id, expression)
    ahead = (day - today).days
    assert day.weekday() == weekday and at == time
    if expression.startswith("next"):
        assert 1 <= ahead <= 7          # never today
    else:
        assert 0 <= ahead <= 6          # today counts when it is that day


def test_an_unreadable_deadline_names_the_forms_that_work(owners_db):
    user_id, _ = owners_db
    with pytest.raises(db.InvalidInput) as refused:
        db.create_task(user_id, "x", due_at_local="sometime soon")
    assert "sunday" in str(refused.value) and "tomorrow" in str(refused.value)


def test_old_requests_table_gains_user_message_id(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "old_requests.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    db.init_db()
    user = make_user("old_requests", "correct-horse")
    cid = db.create_conversation(user, "Old")["id"]
    conn = db.get_connection()
    with conn:
        conn.execute("DROP TABLE conversation_response_requests")
        conn.execute("""
            CREATE TABLE conversation_response_requests (
                conversation_id INTEGER NOT NULL,
                user_id         INTEGER NOT NULL,
                request_id      TEXT NOT NULL,
                kind            TEXT NOT NULL DEFAULT 'reply',
                PRIMARY KEY (conversation_id, user_id, request_id),
                FOREIGN KEY (conversation_id, user_id)
                    REFERENCES conversations(conversation_id, user_id)
                    ON DELETE CASCADE
            )""")
        conn.execute(
            """INSERT INTO conversation_response_requests
               (conversation_id, user_id, request_id, kind)
               VALUES (?, ?, 'old', 'stopped')""", (cid, user))
    conn.close()

    db.init_db()

    conn = db.get_connection()
    try:
        row = conn.execute(
            "SELECT kind, user_message_id FROM conversation_response_requests").fetchone()
    finally:
        conn.close()
    assert row["kind"] == "stopped" and row["user_message_id"] is None


def test_old_turn_seeds_table_gains_create_anchor(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "old_seeds.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    db.init_db()
    user = make_user("old_seeds", "correct-horse")
    cid = db.create_conversation(user, "Old")["id"]
    conn = db.get_connection()
    with conn:
        conn.execute("DROP TABLE turn_seeds")
        conn.execute("""
            CREATE TABLE turn_seeds (
                user_id         INTEGER NOT NULL,
                conversation_id INTEGER NOT NULL,
                anchor          INTEGER NOT NULL,
                seed            TEXT NOT NULL,
                PRIMARY KEY (user_id, conversation_id, anchor),
                FOREIGN KEY (conversation_id, user_id)
                    REFERENCES conversations(conversation_id, user_id)
                    ON DELETE CASCADE
            )""")
        conn.execute(
            "INSERT INTO turn_seeds VALUES (?, ?, 3, 'old-seed')", (user, cid))
    conn.close()

    db.init_db()

    assert db.turn_keys(user, cid, 3, "x", [], "regenerate") == ("old-seed", 3)
