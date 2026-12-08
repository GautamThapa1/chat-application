"""Keeping live evaluations inside the Gemini free-tier quota."""

import json

from scripts import eval_budget


def test_a_quota_error_is_recognised():
    assert eval_budget.is_quota_error("ClientError: 429 Too Many Requests. {...}")
    assert eval_budget.is_quota_error("ClientError: RESOURCE_EXHAUSTED")
    assert not eval_budget.is_quota_error("")
    assert not eval_budget.is_quota_error("ValueError: 4290 is not a date")


def test_core_keeps_only_marked_cases():
    cases = [{"id": "a", "core": True}, {"id": "b"}, {"id": "c", "core": False}]
    assert [c["id"] for c in eval_budget.pick(cases, core=True)] == ["a"]
    assert eval_budget.pick(cases) == cases
    assert [c["id"] for c in eval_budget.pick(cases, only="b,c")] == ["b", "c"]


def test_the_budget_stops_before_the_next_run():
    budget = eval_budget.Budget(max_calls=5)
    assert budget.allows()
    budget.spend(3)
    assert budget.allows()
    budget.spend(2)
    assert not budget.allows()
    assert eval_budget.Budget(max_calls=None).allows()


def _scores(path, cases):
    path.mkdir()
    (path / "scores.json").write_text(json.dumps({"cases": cases}))
    return path


def test_compare_lists_only_cases_in_both_runs(tmp_path):
    before = _scores(tmp_path / "before", {"a": {"ok": 1, "runs": 3}, "b": {"ok": 2, "runs": 2},
                                           "gone": {"ok": 0, "runs": 1}})
    after = _scores(tmp_path / "after", {"a": {"ok": 2, "runs": 2}, "b": {"ok": 1, "runs": 2}})
    rows = eval_budget.compare(before, after)
    assert rows == [
        {"id": "a", "before": "1/3", "after": "2/2", "change": "better"},
        {"id": "b", "before": "2/2", "after": "1/2", "change": "worse"},
    ]
