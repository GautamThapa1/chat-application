"""Turns are sent to Langfuse from one background thread, and nobody waits for it."""

import json
import logging
import re
import time

import pytest

from backend.orchestrator import tracing
from shared_common.common import spans
from tests.langfuse_stand_in import Langfuse

KEY = "sk-lf-zebra-umbrella"
SETTINGS = {"TRACING_ENABLED": "1", "LANGFUSE_HOST": "https://cloud.langfuse.com",
            "LANGFUSE_SECRET_KEY": KEY, "LANGFUSE_PROJECT_ID": "project-1"}


@pytest.fixture
def langfuse():
    server = Langfuse()
    yield server
    server.close()


@pytest.fixture
def tracer(langfuse):
    made = tracing.Tracer(langfuse.host, KEY, "project-1", interval=0.05)
    made.start()
    yield made
    made.stop(timeout=1)


def eventually(check, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.01)
    return False


def test_a_turn_arrives_with_its_parents_and_headers(langfuse, tracer):
    with tracer.turn(12345) as rec:
        rec.spans[0].set(mode="message", outcome="completed", log_trace="abc123")
        with spans.step("notes", "agent"):
            call = spans.begin("model_call", "generation", model="gemini-x", agent="notes")
            call.set(tokens_in=30, tokens_out=5, first_ms=250)
            call.finish()
        with spans.step("list_notes", "tool") as tool:
            tool.finish(ok=False)
    tracer.stop()
    [request] = langfuse.sent("/api/public/otel/v1/traces")
    assert request["headers"]["authorization"] == f"Bearer {KEY}"
    assert request["headers"]["langfuse-project-id"] == "project-1"
    assert request["headers"]["x-langfuse-ingestion-version"] == "4"
    assert request["headers"]["content-type"] == "application/json"
    root, agent, model, tool = found = langfuse.spans()
    assert {s["traceId"] for s in found} == {root["traceId"]}
    assert re.fullmatch("[0-9a-f]{32}", root["traceId"])
    assert len({s["spanId"] for s in found}) == 4
    assert all(re.fullmatch("[0-9a-f]{16}", s["spanId"]) for s in found)
    assert "parentSpanId" not in root
    assert [agent["parentSpanId"], model["parentSpanId"], tool["parentSpanId"]] == [
        root["spanId"], agent["spanId"], root["spanId"]]
    for span in found:
        have = span["attributes"]
        assert have["langfuse.session.id"].startswith("c_")
        assert have["langfuse.trace.name"] == "chat_turn"
        assert have["langfuse.trace.metadata.mode"] == "message"
        assert have["langfuse.trace.metadata.outcome"] == "completed"
        assert have["langfuse.trace.metadata.log_trace"] == "abc123"
        assert int(span["startTimeUnixNano"]) <= int(span["endTimeUnixNano"])
        assert abs(int(span["startTimeUnixNano"]) / 1e9 - time.time()) < 60
    assert [s["attributes"]["langfuse.observation.type"] for s in found] == [
        "span", "agent", "generation", "tool"]
    have = model["attributes"]
    assert have["langfuse.observation.model.name"] == "gemini-x"
    assert json.loads(have["langfuse.observation.usage_details"]) == {"input": 30, "output": 5}
    assert have["langfuse.observation.metadata.agent"] == "notes"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+Z",
                        have["langfuse.observation.completion_start_time"])
    assert tool["status"] == {"code": 2} and model["status"].get("code") != 2


def test_the_session_is_stable_and_hides_the_id(langfuse):
    sessions = []
    for conversation in (12345, 12345, 12346):
        made = tracing.Tracer(langfuse.host, KEY, "p", interval=0.05)
        made.start()
        with made.turn(conversation):
            pass
        made.stop()
        sessions.append(langfuse.spans()[-1]["attributes"]["langfuse.session.id"])
    assert sessions[0] == sessions[1] != sessions[2]
    assert re.fullmatch("c_[0-9a-f]{16}", sessions[0])
    traces = [span["traceId"] for span in langfuse.spans()]
    assert len(set(traces)) == 3
    assert not any("12345" in value for value in sessions)


def test_scores_have_types_and_stable_ids(langfuse, tracer):
    with tracer.turn(1):
        spans.score("reply_not_empty", True)
        spans.score("tool_errors", 2)
        spans.score("memory_check", "rewritten")
    tracer.stop()
    trace = langfuse.spans()[0]["traceId"]
    assert langfuse.scores() == [
        {"id": f"{trace}-reply_not_empty", "traceId": trace, "name": "reply_not_empty",
         "value": 1, "dataType": "BOOLEAN"},
        {"id": f"{trace}-tool_errors", "traceId": trace, "name": "tool_errors",
         "value": 2, "dataType": "NUMERIC"},
        {"id": f"{trace}-memory_check", "traceId": trace, "name": "memory_check",
         "value": "rewritten", "dataType": "CATEGORICAL"}]


def test_a_turn_with_no_scores_sends_no_score_request(langfuse, tracer):
    with tracer.turn(1):
        pass
    tracer.stop()
    assert langfuse.spans() and langfuse.sent("/api/public/scores") == []


def test_repeated_calls_become_one_span(langfuse, tracer):
    with tracer.turn(1):
        for _ in range(5):
            with spans.step("chat.PutCheckpointWrites", "rpc"):
                pass
        for _ in range(2):
            with spans.step("chat.CallData", "rpc"):
                pass
        for ok in (True, True, True, False):
            with spans.step("records.ListNotes", "rpc") as call:
                call.finish(ok)
    tracer.stop()
    found = langfuse.spans()
    names = [s["name"] for s in found]
    assert [names.count(n) for n in ("chat.PutCheckpointWrites", "chat.CallData",
                                     "records.ListNotes")] == [1, 2, 2]
    joined = found[names.index("chat.PutCheckpointWrites")]["attributes"]
    assert joined["langfuse.observation.metadata.count"] == "5"


def test_a_turn_that_raises_is_sent_as_failed(langfuse, tracer):
    with pytest.raises(RuntimeError):
        with tracer.turn(1):
            raise RuntimeError("private words")
    tracer.stop()
    assert langfuse.spans()[0]["status"] == {"code": 2}
    assert b"private words" not in b"".join(r["body"] for r in langfuse.requests)


def test_a_dead_or_slow_server_never_holds_a_turn(langfuse):
    langfuse.delay = 3
    slow = tracing.Tracer(langfuse.host, KEY, "p", interval=0.01)
    slow.start()
    started = time.monotonic()
    for number in range(300):
        with slow.turn(number):
            with spans.step("notes", "agent"):
                pass
        assert slow.waiting <= 200
    assert time.monotonic() - started < 1
    assert slow.dropped >= 80
    slow.stop(timeout=0.1)


def test_an_unreachable_server_is_one_warning_a_batch(caplog):
    lost = tracing.Tracer("http://127.0.0.1:1", KEY, "p", interval=0.05)
    lost.start()
    with lost.turn(1):
        pass
    lost.stop()
    [line] = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert "ConnectionRefusedError" in line and lost.dropped == 1


def test_a_429_waits_and_drops(langfuse, tracer, monkeypatch, caplog):
    waits = []
    monkeypatch.setattr(tracer, "_pause", waits.append)
    langfuse.answers = [(429, {"Retry-After": "7"})]
    with tracer.turn(1):
        pass
    assert eventually(lambda: waits)
    assert tracer.dropped == 1
    with tracer.turn(2):
        pass
    tracer.stop()
    assert waits == [7]
    assert len(langfuse.sent("/api/public/otel/v1/traces")) == 2  # not sent again
    [line] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "429" in line


@pytest.mark.parametrize("header, seconds", [
    ("7", 7), ("0", 1), ("900", 60), ("soon", 30), (None, 30)])
def test_the_wait_is_bounded(header, seconds):
    assert tracing.retry_after(header) == seconds


def test_stop_does_not_wait_out_a_pause(langfuse, tracer):
    langfuse.answers = [(429, {"Retry-After": "60"})]
    with tracer.turn(1):
        pass
    assert eventually(lambda: tracer.dropped == 1)
    started = time.monotonic()
    tracer.stop(timeout=5)
    assert time.monotonic() - started < 2


def test_a_large_batch_goes_in_halves(langfuse, tracer, monkeypatch):
    monkeypatch.setattr(tracing, "MAX_BODY_BYTES", 6000)
    for number in range(8):
        with tracer.turn(number):
            with spans.step("notes", "agent"):
                pass
    tracer.stop()
    assert len(langfuse.spans()) == 16 and tracer.dropped == 0
    assert all(len(r["body"]) <= 6000 for r in langfuse.requests)


def test_the_key_never_reaches_a_log_line(langfuse, tracer, caplog):
    caplog.set_level(logging.DEBUG)
    langfuse.answers = [(401, {})]
    with tracer.turn(1):
        pass
    tracer.stop()
    assert "401" in caplog.text and KEY not in caplog.text


def test_an_error_in_sending_does_not_end_the_thread(langfuse, tracer, monkeypatch, caplog):
    real, failures = tracing.otlp, [ValueError("private words")]

    def broken(turns):
        if failures:
            raise failures.pop()
        return real(turns)

    monkeypatch.setattr(tracing, "otlp", broken)
    with tracer.turn(1):
        pass
    assert eventually(lambda: tracer.dropped == 1)
    with tracer.turn(2):
        pass
    tracer.stop()
    assert len(langfuse.spans()) == 1
    assert "ValueError" in caplog.text and "private words" not in caplog.text


# ---- settings ----------------------------------------------------------------
def configure(monkeypatch, **changes):
    for name, value in {**SETTINGS, **changes}.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


@pytest.mark.parametrize("value", ["0", None, ""])
def test_off_by_default(monkeypatch, caplog, value):
    configure(monkeypatch, TRACING_ENABLED=value)
    assert tracing.from_env() is None and caplog.records == []


@pytest.mark.parametrize("name", ["LANGFUSE_HOST", "LANGFUSE_SECRET_KEY", "LANGFUSE_PROJECT_ID"])
def test_off_unless_everything_is_set(monkeypatch, caplog, name):
    configure(monkeypatch, **{name: None})
    assert tracing.from_env() is None
    [line] = [r.getMessage() for r in caplog.records]
    assert name in line and KEY not in line


@pytest.mark.parametrize("host, allowed", [
    ("https://cloud.langfuse.com", True), ("https://cloud.langfuse.com/", True),
    ("http://localhost:3000", True), ("http://127.0.0.1:3000", True),
    ("http://192.168.1.5:3000", True), ("http://cloud.langfuse.com", False),
    ("http://8.8.8.8", False), ("ftp://localhost", False), ("cloud.langfuse.com", False),
    ("https://", False), ("https://user:pass@cloud.langfuse.com", False)])
def test_https_only(monkeypatch, caplog, host, allowed):
    configure(monkeypatch, LANGFUSE_HOST=host)
    assert (tracing.from_env() is not None) is allowed
    assert ("LANGFUSE_HOST" in caplog.text) is not allowed


def test_quick_steps_inside_a_service_are_left_out(langfuse, tracer):
    """The call they belong to shows; a unit each is too much for a few ms."""
    steps = '[["SaveTurn",null,0,40,true],["open_db",0,1,3,true],["save_turn",0,5,30,true],' \
            '["check",0,36,2,false]]'
    quick = '[["GetCheckpoint",null,0,4,true],["open_db",0,1,2,true]]'
    with tracer.turn(1):
        for name, answer in (("chat.SaveTurn", steps), ("chat.GetCheckpoint", quick)):
            call = spans.begin(name, "rpc")
            call.finish()
            spans.attach(call, answer)
        with spans.step("list_notes", "tool"):
            pass  # not from a service: always sent
    tracer.stop()
    found = langfuse.spans()
    above = {s["spanId"]: s["name"] for s in found}
    assert [(s["name"], above.get(s.get("parentSpanId"))) for s in found] == [
        ("chat_turn", None), ("chat.SaveTurn", "chat_turn"), ("SaveTurn", "chat.SaveTurn"),
        ("save_turn", "SaveTurn"), ("check", "SaveTurn"),  # a failed one is kept
        ("chat.GetCheckpoint", "chat_turn"), ("list_notes", "chat_turn")]


def test_each_token_is_in_one_group():
    """Langfuse prices each group on its own, so none may hold another's tokens."""
    with spans.recording("turn") as rec:
        call = spans.begin("model_call", "generation")
        call.set(tokens_in=5000, tokens_cached=4096, tokens_out=40, tokens_thinking=30)
        call.finish()
    [_, sent] = tracing.otlp([("a" * 32, "c_1", rec)])["resourceSpans"][0]["scopeSpans"][0]["spans"]
    have = {a["key"]: a["value"] for a in sent["attributes"]}
    assert json.loads(have["langfuse.observation.usage_details"]["stringValue"]) == {
        "input": 904, "input_cached_tokens": 4096, "output": 10, "output_reasoning_tokens": 30}
    assert not [key for key in have if "gen_ai" in key or "tokens_" in key]
