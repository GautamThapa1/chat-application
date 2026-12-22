"""Embedding documents and keeping Qdrant in step with rag.db."""

import logging
import uuid
from datetime import datetime, timezone

import pytest
from google.genai import errors
from qdrant_client import QdrantClient

from backend.rag import documents, store
from backend.rag.vector_index import VectorIndex
from backend.rag.worker import EMBED_INTERVAL, EMBEDS_PER_PASS, RETRY_SECONDS, IndexWorker

pytestmark = pytest.mark.usefixtures("rag_db")


class Clock:
    def __init__(self, now=1_790_000_000):
        self.now = now

    def __call__(self):
        return self.now


class Embedder:
    def __init__(self):
        self.texts, self.failure = [], None

    def __call__(self, text):
        self.texts.append(text)
        if self.failure:
            raise self.failure
        return [1.0, float(len(self.texts))] + [0.0] * 766


class Flaky(VectorIndex):
    down = False

    def _check(self):
        if self.down:
            raise ConnectionError("no Qdrant")

    def upsert(self, points):
        self._check()
        super().upsert(points)

    def point_ids(self):
        self._check()
        return super().point_ids()


class Setup:
    def __init__(self, model="m1"):
        self.clock, self.embed = Clock(), Embedder()
        self.index = Flaky(QdrantClient(":memory:"))
        self.worker = self.new_worker(model)

    def new_worker(self, model="m1"):
        self.worker = IndexWorker(self.index, self.embed, model, clock=self.clock)
        return self.worker

    def passes(self, n=1, step=EMBED_INTERVAL):
        for _ in range(n):
            self.worker.run_once()
            self.clock.now += step


@pytest.fixture
def env():
    return Setup()


def add(user=1, chunks=1, name="a.txt", salt=""):
    # Each chunk of 1,500 characters repeats the last 200 of the one before.
    text = salt + "word " * (260 * chunks)
    doc = documents.add(user, name, text.encode())
    assert doc["chunks"] == pytest.approx(chunks, abs=1)
    return doc


def get(user, doc):
    return next(d for d in documents.list_documents(user)[0] if d["id"] == doc["id"])


def bad_request():
    return errors.ClientError(400, {"error": {"message": "x", "status": "INVALID_ARGUMENT"}})


def busy():
    return errors.ClientError(429, {"error": {"message": "x", "status": "RESOURCE_EXHAUSTED"}})


def test_a_document_uploaded_before_the_worker_ran_becomes_ready_step_by_step(env):
    doc = add(chunks=30)
    total = doc["chunks"]
    env.passes()
    now = get(1, doc)
    assert (now["status"], now["chunks_done"]) == ("indexing", EMBEDS_PER_PASS)
    env.passes(2)
    now = get(1, doc)
    assert (now["status"], now["chunks_done"]) == ("ready", total)
    assert len(env.embed.texts) == total == len(env.index.point_ids())
    assert env.embed.texts[0].startswith("a.txt\n\nword")
    env.passes(3)
    assert len(env.embed.texts) == total  # nothing is embedded again


def test_embedding_keeps_its_pace(env):
    add(chunks=40)
    env.passes(3, step=1)
    assert len(env.embed.texts) == EMBEDS_PER_PASS


def test_qdrant_failing_costs_no_embedding_twice(env):
    doc = add()
    env.worker.run_once()  # reconcile done, nothing broken yet
    second = add(name="b.txt", salt="b ")
    env.index.down = True
    env.passes(3, step=RETRY_SECONDS)
    assert get(1, second)["status"] == "indexing"
    env.index.down = False
    env.passes(2, step=RETRY_SECONDS)
    assert get(1, doc)["status"] == get(1, second)["status"] == "ready"
    assert len(env.embed.texts) == 2


def test_a_wiped_collection_is_refilled_without_gemini(env):
    doc = add(chunks=3)
    env.passes()
    env.index = Flaky(QdrantClient(":memory:"))
    env.new_worker()
    calls = len(env.embed.texts)
    env.passes()
    assert len(env.index.point_ids()) == doc["chunks"]
    assert len(env.embed.texts) == calls
    assert get(1, doc)["status"] == "ready"


def test_points_of_another_database_are_deleted(env):
    env.index.ensure()
    env.index.upsert([{"point_id": str(uuid.uuid4()), "user_id": 1, "document_key": "old",
                       "chunk_no": 0, "vector": [1.0] + [0.0] * 767}])
    env.passes()
    assert env.index.point_ids() == set()


def test_a_document_deleted_while_it_is_written_leaves_no_point(env):
    env.passes()
    doc = add()
    real = env.index.upsert

    def upsert(points):
        documents.delete(1, doc["id"])
        real(points)

    env.index.upsert = upsert
    env.worker.run_once()
    assert len(env.index.point_ids()) == 1
    env.index.upsert = real
    env.passes(2)
    assert env.index.point_ids() == set()


def test_a_document_deleted_while_it_is_embedded_is_dropped(env):
    doc = add()
    real = env.embed.__call__

    def embed(text):
        documents.delete(1, doc["id"])
        return real(text)

    env.worker = IndexWorker(env.index, embed, "m1", clock=env.clock)
    env.passes(2)
    assert env.index.point_ids() == set()


@pytest.mark.parametrize("failure", [busy(), ConnectionError("x"),
                                     errors.ServerError(503, {"error": {}})])
def test_a_passing_failure_waits_and_never_marks_failed(env, failure):
    doc = add()
    env.embed.failure = failure
    env.worker.run_once()
    env.clock.now += EMBED_INTERVAL
    env.worker.run_once()
    assert len(env.embed.texts) == 1  # waits longer than the usual pace
    env.passes(10, step=RETRY_SECONDS)
    assert get(1, doc)["status"] == "uploaded"
    env.embed.failure = None
    env.passes(2, step=RETRY_SECONDS)
    assert get(1, doc)["status"] == "ready"


def test_a_text_gemini_refuses_fails_after_five_tries_and_retry_recovers_it(env):
    doc = add()
    env.embed.failure = bad_request()
    env.passes(4, step=RETRY_SECONDS)
    assert get(1, doc)["status"] == "uploaded"
    env.passes(6, step=RETRY_SECONDS)
    assert get(1, doc)["status"] == "failed"
    assert len(env.embed.texts) == 5
    env.embed.failure = None
    documents.retry(1, doc["id"])
    env.passes()
    assert get(1, doc)["status"] == "ready"


def test_a_long_document_does_not_hold_up_another_user(env):
    add(user=1, chunks=290)
    second = add(user=2, chunks=2)
    env.passes()
    assert get(2, second)["status"] == "ready"


def test_the_daily_limits_hold_also_after_a_restart(env, monkeypatch):
    monkeypatch.setenv("DOCUMENT_USER_EMBEDS_PER_DAY", "20")
    monkeypatch.setenv("DOCUMENT_MAX_EMBEDS_PER_DAY", "30")
    add(user=1, chunks=50)
    env.passes(3)
    env.new_worker()
    env.passes(3)
    assert len(env.embed.texts) == 20
    add(user=2, chunks=50)
    env.passes(5)
    assert len(env.embed.texts) == 30
    env.clock.now += 86_400
    env.passes(5)
    assert len(env.embed.texts) == 60


def test_the_day_turns_at_midnight_pacific():
    midnight = datetime(2026, 9, 21, 7, tzinfo=timezone.utc).timestamp()  # 00:00 PDT
    assert documents.quota_day(midnight) == "2026-09-21"
    assert documents.quota_day(midnight - 1) == "2026-09-20"


def test_a_new_model_embeds_again_while_the_document_stays_ready(env):
    doc = add(chunks=2)
    env.passes()
    old = env.index.search(1, [1.0] + [0.0] * 767, 10)
    env.new_worker("m2")
    env.embed.failure = busy()
    env.passes()
    assert get(1, doc)["status"] == "ready"
    assert old and env.index.point_ids() == set()  # never compared with the new model's
    env.embed.failure = None
    env.passes(2, step=RETRY_SECONDS)
    assert get(1, doc)["status"] == "ready"
    assert len(env.index.point_ids()) == doc["chunks"]


def test_another_vector_size_stops_indexing_and_deletes_nothing(caplog):
    from qdrant_client import models

    env = Setup()
    env.index.client.create_collection("document_chunks", vectors_config=models.VectorParams(
        size=8, distance=models.Distance.COSINE))
    add()
    env.passes(3)
    assert env.embed.texts == []
    assert env.index.client.collection_exists("document_chunks")
    assert sum("another vector size" in r.message for r in caplog.records) == 1


def test_titles_and_text_are_never_logged(env, caplog):
    caplog.set_level(logging.DEBUG)
    add(name="MARKERNAME.txt", salt="MARKERTEXT ")
    env.embed.failure = bad_request()
    env.passes(6, step=RETRY_SECONDS)
    env.embed.failure = busy()
    add(name="MARKER2.txt", salt="MARKERB ")
    env.passes(2, step=RETRY_SECONDS)
    env.index.down = True
    env.worker.request_reconcile()
    env.passes(2, step=RETRY_SECONDS)
    assert "MARKER" not in caplog.text


def test_the_last_success_does_not_move_while_something_fails(env):
    add()
    env.embed.failure = busy()
    env.passes(30, step=2)
    assert env.worker.last_success == 0
    env.embed.failure = None
    env.passes(2, step=RETRY_SECONDS)
    good = env.worker.last_success
    assert good > 0
    env.index.down = True
    env.worker.request_reconcile()
    env.passes(30, step=5)
    assert env.worker.last_success == good


def test_start_and_stop():
    env = Setup()
    doc = add()
    env.worker = IndexWorker(env.index, env.embed, "m1", poll_interval=0.01)
    env.worker.start()
    for _ in range(300):
        if get(1, doc)["status"] == "ready":
            break
        env.worker._stop_event.wait(0.01)
    env.worker.stop()
    assert get(1, doc)["status"] == "ready"
    assert not env.worker._thread.is_alive()


def test_an_old_database_gains_the_usage_table():
    store.write(lambda conn: conn.execute("DROP TABLE embed_usage"))
    store.init_db()
    assert store.read(lambda c: c.execute("SELECT COUNT(*) FROM embed_usage").fetchone())[0] == 0


# ---------- Counting the calls ----------
def usage(env, days=1):
    return documents.usage(documents.quota_day(env.clock.now), days)


def test_each_document_counts_its_embedding_calls(env):
    first, second = add(chunks=3), add(chunks=2, name="b.txt", salt="other ")
    env.embed.failure = bad_request()
    env.passes()  # every passage is refused once
    env.embed.failure = None
    env.passes(step=RETRY_SECONDS)
    env.passes(2)
    for doc in (first, second):
        assert get(1, doc)["status"] == "ready"
        assert get(1, doc)["embed_calls"] == 2 * doc["chunks"]
    [user] = usage(env)["users"]
    assert user["index_embeds"] == 2 * (first["chunks"] + second["chunks"])


def test_a_quota_error_is_not_counted(env):
    doc = add(chunks=2)
    env.embed.failure = busy()
    env.passes()
    assert get(1, doc)["embed_calls"] == 0
    assert usage(env)["embeds_today"] == 0


def test_a_document_deleted_while_it_is_embedded_still_counts_for_its_user(env):
    add(chunks=1)
    [job] = documents.next_to_embed("m1", 1, "2026-01-01", int(env.clock.now))
    documents.delete(1, job["document_id"])
    day = documents.quota_day(env.clock.now)
    assert documents.save_vector(job["id"], 1, [1.0] * 768, "m1", day) is False
    [user] = usage(env)["users"]
    assert (user["documents"], user["index_embeds"]) == (0, 1)


def test_an_old_database_gains_the_counts(env):
    doc = add(chunks=3)
    env.passes()

    def older(conn):
        conn.execute("ALTER TABLE documents DROP COLUMN embed_calls")
        conn.execute("ALTER TABLE embed_usage DROP COLUMN questions")
        conn.execute("UPDATE document_chunks SET vector = NULL, attempts = 2 WHERE chunk_no = 0")
    store.write(older)
    store.init_db()
    expected = doc["chunks"] - 1 + 2  # one call per vector, and the two refusals
    assert get(1, doc)["embed_calls"] == expected
    store.init_db()
    assert get(1, doc)["embed_calls"] == expected
    assert usage(env)["questions_today"] == 0


def test_usage_covers_the_period():
    for day, user in (("2026-12-15", 1), ("2026-12-16", 1), ("2026-12-22", 1), ("2026-12-22", 2)):
        documents.count_question(user, day)
    week = documents.usage("2026-12-22", 7)
    assert [(u["user_id"], u["documents"], u["question_embeds"]) for u in week["users"]] \
        == [(1, 0, 2), (2, 0, 1)]
    assert week["questions_today"] == 2
    assert documents.usage("2026-12-22", 1)["users"][0]["question_embeds"] == 1
