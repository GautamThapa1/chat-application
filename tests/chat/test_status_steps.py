"""The steps a turn reports while the user waits, and that the browser has words
for each: only step names and counts, never what the user or the model wrote."""

import re
from pathlib import Path

import pytest
from google.genai import types

from backend.llm.graph import memory_check, supervisor
from tests.chat.test_supervisor import Models, call, response, text, turn, user  # noqa: F401

WORDS = Path(__file__).resolve().parents[2] / "frontend/src/waitingText.js"


def steps(events):
    return [(e[1], e[2]) for e in events if e[0] == "status"]


def test_a_note_reports_its_specialist_then_its_tool(user):  # noqa: F811
    models = Models(
        streams=[[response(call("transfer_to_notes", instruction="save SECRET-MARKER"))],
                 [response(call("save_note", title="SECRET-MARKER", content="x"))]],
        replies=[response(text("Saved."))])
    _, events = turn(user, models, "note SECRET-MARKER")
    assert steps(events) == [("notes", 0), ("save_note", 0)]
    kinds = [e[0] for e in events]
    assert kinds.index("tool_result") > kinds.index("status")
    assert "SECRET-MARKER" not in str(steps(events))


def test_a_direct_answer_reports_no_step(user):  # noqa: F811
    _, events = turn(user, Models(streams=[[response(text("Hi!"))]]), "hello")
    assert steps(events) == []


def test_each_part_of_a_mixed_request_reports_its_own_step(user):  # noqa: F811
    models = Models(streams=[
        [response(call("transfer_to_notes", instruction="a"),
                  call("transfer_to_task_list", instruction="b", show="all"))],
        [response(text("Done."))]])
    _, events = turn(user, models, "notes and tasks")
    assert [step for step, _ in steps(events)] == ["notes", "task_list"]


def test_a_change_blocked_while_regenerating_reports_no_step(user):  # noqa: F811
    models = Models(
        streams=[[response(call("transfer_to_notes", instruction="a"))],
                 [response(call("clear_notes"))]],
        replies=[response(text("Nothing changed."))])
    _, events = turn(user, models, "delete all my notes", allow_writes=False)
    assert steps(events) == [("notes", 0)]


def test_the_memory_check_reports_its_step(user, monkeypatch):  # noqa: F811
    async def saved(user_id):
        return [{"id": 1, "title": "Allergy", "content": "Allergic to peanuts"}], 1

    async def fine(*_):
        return ""

    monkeypatch.setattr(supervisor, "memories_soon", saved)
    monkeypatch.setattr(memory_check, "judge", fine)
    _, events = turn(user, Models(streams=[[response(text("Try dal."))]]),
                     "what should I cook tonight?")
    assert steps(events) == [("checking_memories", 0)]


def test_the_browser_has_words_for_every_step():
    """A new tool or specialist needs a line in waitingText.js, or the user
    would read "Thinking…"."""
    known = set(re.findall(r"^  (\w+):", WORDS.read_text(encoding="utf-8"), re.MULTILINE))
    tools = {name for _, names in supervisor.AGENTS.values() for name in names}
    agents = set(supervisor.ROUTABLE) - {supervisor.WEB}  # web reports its own steps
    others = {"searching", "reading", "writing", "checking", "checking_memories",
              "reading_entries"}
    assert (tools | agents | others) - known == set()
