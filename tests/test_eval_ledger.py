"""Every evaluation leaves a record in evals/, which is committed."""

import json
from pathlib import Path

import pytest

from scripts import eval_ledger as ledger

SCRIPTS = Path(ledger.__file__).parent


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "LEDGER", tmp_path / "evals" / "ledger.jsonl")
    monkeypatch.setattr(ledger, "TABLE", tmp_path / "evals" / "README.md")
    return tmp_path


def saved_run(root, suite="routing", name="20261224-100000-1-try", scores=True, **meta):
    folder = root / "results" / suite / name if suite != "web" else root / "results" / name
    folder.mkdir(parents=True)
    meta = {"label": "try", "model": "m", "commit": "abc1234", "code": "f00"} | meta
    (folder / "meta.json").write_text(json.dumps(meta))
    (folder / "records.jsonl").write_text('{"id": "a", "reply": "SECRET-TEXT"}\n')
    if scores:
        (folder / "scores.json").write_text(json.dumps({
            "totals": meta | {"run": name, "cases": 2, "exact": "3/4", "avg_seconds": 1.5},
            "cases": {"a": {"ok": 2, "runs": 2}, "b": {"ok": 1, "runs": 2}}}))
    return folder


def test_a_saved_run_is_recorded_once_with_its_misses_and_no_text(book):
    saved_run(book)
    ledger.sync(book / "results")
    ledger.sync(book / "results")
    [entry] = ledger.entries()
    assert entry["suite"] == "routing" and entry["commit"] == "abc1234"
    assert entry["scores"]["exact"] == "3/4" and entry["missed"] == ["b"]
    assert len(entry["raw_sha256"]) == 64
    assert "SECRET-TEXT" not in ledger.LEDGER.read_text() + ledger.TABLE.read_text()
    assert "3/4" in ledger.TABLE.read_text()


def test_a_run_that_crashed_is_recorded_as_unfinished(book):
    saved_run(book, scores=False)
    ledger.sync(book / "results")
    [entry] = ledger.entries()
    assert entry["outcome"] == "unfinished" and entry["scores"] == {}


def test_a_run_stopped_by_the_quota_says_so(book):
    saved_run(book, stopped="quota")
    ledger.sync(book / "results")
    assert ledger.entries()[0]["outcome"] == "stopped: quota"


def test_a_record_outlives_its_local_folder_and_a_new_grade_updates_it(book):
    saved_run(book, suite="web", name="20261224-1-web")
    ledger.sync(book / "results")
    folder = book / "results" / "20261224-1-web"
    assert "not graded" in ledger.TABLE.read_text()
    (folder / "grading.csv").write_text("id,kind,grade\nq1,answer,yes\nq2,answer,no\n")
    ledger.sync(book / "results")
    assert ledger.entries()[0]["missed"] == ["b", "q2"]
    ledger.sync(book / "elsewhere")
    assert len(ledger.entries()) == 1


def test_a_replay_and_a_hand_run_check_are_recorded(book, monkeypatch):
    monkeypatch.setattr(ledger, "source", lambda: {"commit": "abc", "uncommitted": False})
    ledger.add_replay({"routing": {"passed": "1/2", "stale": 1}}, ["routing/b"])
    ledger.add_replay({"routing": {"passed": "2/2", "stale": 0}}, [])  # same code: replaces it
    ledger.add_manual("titles", "naming", "6 of 6 named", "gemini-x")
    replay, manual = sorted(ledger.entries(), key=lambda e: e["suite"] != "offline")
    assert replay["scores"] == {"routing": {"passed": "2/2", "stale": 0}}
    assert manual["by_hand"] is True and manual["scores"] == {"result": "6 of 6 named"}


def test_every_evaluation_script_records_its_runs():
    names = [p for p in SCRIPTS.glob("evaluate_*.py")] + [SCRIPTS / "offline_evals.py"]
    assert len(names) >= 5
    for path in names:
        text = path.read_text()
        assert "eval_ledger.sync(" in text or "eval_ledger.add_replay(" in text, path.name


def test_the_committed_table_matches_the_records():
    assert ledger.TABLE.read_text() == ledger.table(ledger.entries())
