"""The agent evaluation script, run with a fake Gemini."""

import sys
import subprocess
import json
import os
from types import SimpleNamespace

import pytest
from google.genai import types

from scripts import evaluate_agents as ev


def response(*parts):
    return SimpleNamespace(
        candidates=[SimpleNamespace(
            content=types.Content(role="model", parts=list(parts)), finish_reason=None)],
        text="".join(part.text or "" for part in parts),
    )


def call(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def text(value):
    return types.Part(text=value)


class Script:
    """Answers model calls in order: the router, then the specialist's calls."""

    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def count_tokens(self, **_):
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, *, model, contents, config):
        self.calls += 1
        yield self.answers.pop(0)


NOTE_CASE = {
    "id": "note-save", "message": "Save a note called Wifi: password is hunter2",
    "expect": {"tools": ["save_note"], "no_tools": ["save_memory"], "notes": 1,
               "reply_has": ["saved"]},
}


def test_cases_need_unique_ids_and_known_checks(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([NOTE_CASE, NOTE_CASE]))
    with pytest.raises(ValueError, match="unique"):
        ev.load_cases(path)
    path.write_text(json.dumps([{**NOTE_CASE, "expect": {"vibes": 1}}]))
    with pytest.raises(ValueError, match="vibes"):
        ev.load_cases(path)
    path.write_text(json.dumps([{**NOTE_CASE, "expect": {"tools": ["no_such_tool"]}}]))
    with pytest.raises(ValueError, match="no_such_tool"):
        ev.load_cases(path)


def test_the_shipped_cases_are_valid():
    cases = ev.load_cases()
    assert len(cases) >= 15
    agents = {c.get("agent") for c in cases}
    assert {"notes", "tasks", "search", "journal", "trackers"} <= agents


def test_checks_report_each_failure_by_name():
    record = {"tools": ["save_note", "save_memory"], "reply": "Done.", "error": "",
              "after": {"notes": 2, "tasks": 0, "memories": 0, "journal_drafts": 0,
                        "tracker_drafts": [["food", [["npr", 450.0]]]]}}
    expect = {"tools": ["save_note"], "no_tools": ["save_memory"], "notes": 1,
              "reply_has": ["saved"], "reply_lacks": ["done"],
              "tracker_drafts": [["food", [["npr", 450]]]], "asks": True}
    failed = ev.failed_checks(expect, record)
    assert failed == ["no_tools:save_memory", "notes", "reply_has:saved",
                      "reply_lacks:done", "asks"]
    assert ev.failed_checks({"no_writes": True}, record) == ["no_writes:save_note,save_memory"]
    assert ev.failed_checks({}, {**record, "error": "Boom"}) == ["error"]


def test_book_drafts_are_checked_by_action_title_and_rating():
    record = {"tools": [], "reply": "", "error": "",
              "after": {"book_drafts": [["edit", "Circe", 4]]}}
    assert ev.failed_checks({"book_drafts": [["edit", "Circe", 4]]}, record) == []
    assert ev.failed_checks({"book_drafts": [["delete", "Circe", 4]]}, record) == ["book_drafts"]


def test_a_run_seeds_data_scores_and_keeps_history(tmp_path):
    case = {**NOTE_CASE, "setup": {"notes": [["Old", "kept"]]},
            "expect": {**NOTE_CASE["expect"], "notes": 2}}
    script = Script([
        response(call("transfer_to_notes", instruction="Save note Wifi")),
        response(call("save_note", title="Wifi", content="password is hunter2")),
        response(text("📝 Note saved: Wifi.")),
    ])
    run_dir = ev.run([case], SimpleNamespace(models=script), "m",
                     results_dir=tmp_path, repeats=1, delay=0)

    [record] = ev.read_records(run_dir)
    assert record["tools"] == ["save_note"] and record["failed"] == []
    assert record["calls"] == 3 and record["after"]["notes"] == 2
    totals = json.loads((run_dir / "scores.json").read_text())["totals"]
    assert totals["exact"] == "1/1" and totals["avg_calls"] == 3.0
    assert (tmp_path / "history.csv").read_text().count("\n") == 2


def test_a_failing_turn_is_recorded_not_raised(tmp_path):
    script = Script([])  # no answer at all: the turn fails
    run_dir = ev.run([NOTE_CASE], SimpleNamespace(models=script), "m",
                     results_dir=tmp_path, repeats=1, delay=0)
    [record] = ev.read_records(run_dir)
    assert record["error"] and record["failed"] == ["error"]


def test_a_quota_error_stops_the_run_and_is_not_scored(tmp_path):
    from google.genai import errors

    class Quota(Script):
        def generate_content_stream(self, **_):
            self.calls += 1
            raise errors.ClientError(429, {"error": {"message": "quota",
                                                     "status": "RESOURCE_EXHAUSTED"}})

    script = Quota([])
    run_dir = ev.run([NOTE_CASE, {**NOTE_CASE, "id": "second"}], SimpleNamespace(models=script),
                     "m", results_dir=tmp_path, repeats=2, delay=0)
    assert ev.read_records(run_dir) == []
    assert json.loads((run_dir / "meta.json").read_text())["stopped"] == "quota"
    assert script.calls <= 2  # one turn, at most one retry, then nothing else


def test_the_call_budget_stops_the_run(tmp_path):
    answers = [response(text("Hi!")) for _ in range(5)]
    case = {"id": "hi", "message": "hello", "expect": {}}
    run_dir = ev.run([case], SimpleNamespace(models=Script(answers)), "m",
                     results_dir=tmp_path, repeats=5, delay=0, max_calls=2)
    assert len(ev.read_records(run_dir)) == 2
    assert json.loads((run_dir / "meta.json").read_text())["stopped"] == "budget"


def test_the_shipped_core_set_is_small_and_covers_every_specialist():
    core = [c for c in ev.load_cases() if c.get("core")]
    assert 8 <= len(core) <= 17  # each costs about two calls of a small daily quota
    assert {"notes", "tasks", "search", "journal", "trackers"} <= {c.get("agent") for c in core}


def test_news_cases_seed_shared_articles_and_turn_news_on(tmp_path, monkeypatch):
    monkeypatch.delenv("NEWS_FEEDS", raising=False)
    url = "https://github.com/fastapi/fastapi/releases/tag/9.9.9"
    case = {"id": "news-seeded", "agent": "news", "message": "what changed in caching?",
            "setup": {"news": [{"url": url, "title": "Release notes from fastapi: 9.9.9",
                                "text": "Fixes dependency caching."}]},
            "expect": {"tools": ["search_news"], "no_writes": True,
                       "reply_has": [url]}}
    script = Script([
        response(call("transfer_to_news", instruction="What changed in caching?")),
        response(call("search_news", query="caching")),
        response(text("Caching was fixed [1].")),
    ])
    try:
        run_dir = ev.run([case], SimpleNamespace(models=script), "m",
                         results_dir=tmp_path, repeats=1, delay=0)
        assert os.environ["NEWS_FEEDS"].split() == [
            "https://github.com/fastapi/fastapi/releases.atom", "https://dev.to/feed"]
    finally:
        os.environ.pop("NEWS_FEEDS", None)
    [record] = ev.read_records(run_dir)
    assert record["error"] == "" and record["tools"] == ["search_news"]
    assert url in record["reply"] and record["failed"] == []


def test_the_first_turn_of_a_run_can_keep_its_cards():
    # The saver was registered by the first chat-data call, so the first case a
    # process ran lost its draft card. A new process: here it is registered already.
    code = ("from scripts import evaluate_agents; from backend.llm import ports; "
            "assert ports.default_checkpoints(1, 2)[0] is not None")
    done = subprocess.run([sys.executable, "-c", code], cwd=ev.ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-500:]


def test_a_turn_reads_the_data_its_case_saved_when_run_as_a_script():
    """As `python scripts/evaluate_agents.py` the file is loaded twice (as
    __main__ and as scripts.evaluate_agents): the notes were saved in one records
    database and the turn read another, so every case ran on an empty account."""
    code = """
import runpy, sys, tempfile
from types import SimpleNamespace
main = runpy.run_path("scripts/evaluate_agents.py", run_name="as_a_script")
from backend.llm import ports
from tests.test_evaluate_agents import Script, call, response, text
seen = []
class Looks(Script):
    def generate_content_stream(self, **kwargs):
        seen.append(kwargs["contents"][-1].parts[0])
        return super().generate_content_stream(**kwargs)
script = Looks([response(call("transfer_to_notes", instruction="list")),
                response(call("list_notes")), response(text("One note."))])
case = {"id": "x", "agent": "notes", "message": "my notes",
        "setup": {"notes": [["Garden plan", "tomatoes"]]}, "expect": {"notes": 1}}
main["run"]([case], SimpleNamespace(models=script), "m", results_dir=tempfile.mkdtemp(), repeats=1, delay=0)
[note] = seen[-1].function_response.response["notes"]
assert note["title"] == "Garden plan"
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=ev.ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-1500:]
