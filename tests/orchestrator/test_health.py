"""One line a minute on how the server is doing: numbers only."""

import asyncio
import json
import logging
from types import SimpleNamespace

import grpc
import pytest

from backend.generated import rag_pb2
from backend.orchestrator import attachments, health
from shared_common.common import log

LINE = ("Health rss_mb=web:101,chat:70,records:28,rag:61,auth:24 active_turns=2 "
        "uploads_waiting=0 index_queue=14")


@pytest.fixture
def proc(tmp_path):
    """A /proc of the five programs, a reader of a PDF, a shell and one that is gone."""
    def add(pid, command, mb):
        folder = tmp_path / str(pid)
        folder.mkdir()
        (folder / "cmdline").write_bytes(command.replace(" ", "\0").encode() + b"\0")
        (folder / "status").write_text(f"Name:\tx\nVmRSS:\t999999 kB\nRssAnon:\t{mb * 1024} kB\n")

    add(1, "bash deploy/start.sh", 3)
    add(7, "python -m backend.chat.main", 70)
    add(8, "python -m backend.auth.main", 24)
    add(9, "python -m backend.records.main", 28)
    add(10, "python -m backend.rag.main", 61)
    add(11, "python /usr/bin/uvicorn backend.orchestrator.main:app --port 8000", 101)
    add(12, "python -m backend.rag.read_pdf", 40)
    (tmp_path / "13").mkdir()  # ended while we looked
    (tmp_path / "meminfo").write_text("x")
    return tmp_path


class Rag:
    def __init__(self, answer):
        self.answer, self.timeouts = answer, []

    async def DocumentUsage(self, request, metadata=(), timeout=None):
        self.timeouts.append(timeout)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def state_with(answer=None):
    return SimpleNamespace(turn_runner=SimpleNamespace(active_turns=2), uploads_waiting=0,
                           rag_stub=Rag(answer or rag_pb2.DocumentUsageResponse(waiting_chunks=14)))


@pytest.fixture
def documents_on(monkeypatch):
    monkeypatch.setenv("DOCUMENTS_ENABLED", "1")


def lines(caplog):
    return [r for r in caplog.records if r.name == "backend.orchestrator.health"]


def look(state, proc, monkeypatch, passes=1):
    """Run the loop for a number of passes."""
    left = [passes]
    monkeypatch.setattr(health, "PROC", proc)

    async def sleep(seconds):
        assert seconds == 60
        left[0] -= 1
        if not left[0]:
            raise asyncio.CancelledError

    monkeypatch.setattr(health, "_sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(health.run(state, 60))


def test_memory_is_told_apart_by_program(proc):
    assert health.process_memory(proc) == {
        "web": 101, "chat": 70, "records": 28, "rag": 61, "auth": 24}


def test_memory_is_empty_where_there_is_no_proc(tmp_path):
    assert health.process_memory(tmp_path / "none") == {}


def test_the_line_and_its_fields(proc, monkeypatch, caplog, documents_on):
    caplog.set_level(logging.INFO)
    state = state_with()
    look(state, proc, monkeypatch)
    [record] = lines(caplog)
    assert record.getMessage() == LINE
    assert state.rag_stub.timeouts == [2]
    assert record.health == {
        "rss_mb": {"web": 101, "chat": 70, "records": 28, "rag": 61, "auth": 24},
        "active_turns": 2, "uploads_waiting": 0, "index_queue": 14}
    assert json.loads(log._JsonFormatter().format(record))["health"] == record.health


def test_no_index_queue_while_documents_are_off(proc, monkeypatch, caplog):
    monkeypatch.setenv("DOCUMENTS_ENABLED", "0")
    caplog.set_level(logging.INFO)
    state = state_with()
    look(state, proc, monkeypatch)
    assert lines(caplog)[0].getMessage().endswith("index_queue=-")
    assert state.rag_stub.timeouts == []


def test_no_index_queue_when_rag_does_not_answer(proc, monkeypatch, caplog, documents_on):
    caplog.set_level(logging.INFO)
    late = grpc.aio.AioRpcError(grpc.StatusCode.DEADLINE_EXCEEDED, grpc.aio.Metadata(),
                                grpc.aio.Metadata(), details="private words")
    look(state_with(late), proc, monkeypatch)
    assert lines(caplog)[0].getMessage().endswith("index_queue=-")
    assert "private words" not in caplog.text


def test_a_failing_pass_does_not_end_the_line(proc, monkeypatch, caplog, documents_on):
    caplog.set_level(logging.INFO)
    failures = [ValueError("private words")]
    real = health.process_memory

    def sometimes(proc):
        if failures:
            raise failures.pop()
        return real(proc)

    monkeypatch.setattr(health, "process_memory", sometimes)
    look(state_with(), proc, monkeypatch, passes=2)
    first, second = lines(caplog)
    assert first.levelno == logging.WARNING and "ValueError" in first.getMessage()
    assert second.getMessage() == LINE and "private words" not in caplog.text


@pytest.mark.parametrize("value, seconds", [
    (None, 0), ("", 0), ("0", 0), ("60", 60), ("-5", 0), ("often", 0), ("1", 10)])
def test_the_setting(monkeypatch, value, seconds):
    if value is None:
        monkeypatch.delenv("HEALTH_LOG_SECONDS", raising=False)
    else:
        monkeypatch.setenv("HEALTH_LOG_SECONDS", value)
    assert health.interval() == seconds


def test_who_waits_to_upload_is_counted():
    async def scenario():
        state, seen = SimpleNamespace(), []

        async def one():
            async with attachments.upload_turn(state):
                seen.append(state.uploads_waiting)
                await asyncio.sleep(0.01)

        await asyncio.gather(one(), one(), one())
        return seen, state.uploads_waiting

    assert asyncio.run(scenario()) == ([0, 1, 0], 0)  # the first waits for nobody


def test_an_upload_that_gave_up_is_not_counted(monkeypatch):
    monkeypatch.setattr(attachments, "TURN_WAIT_SECONDS", 0.01)

    async def scenario():
        state = SimpleNamespace()
        async with attachments.upload_turn(state):
            with pytest.raises(attachments.HTTPException):
                async with attachments.upload_turn(state):
                    pass
        return state.uploads_waiting

    assert asyncio.run(scenario()) == 0
