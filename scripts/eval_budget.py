"""Keep live evaluations inside the Gemini free-tier quota.

Shared by evaluate_routing.py and evaluate_agents.py:
- `pick` chooses cases: `--core` keeps the small set marked `"core": true`.
- `Budget` stops a run once `--max-calls` model calls are spent.
- `is_quota_error` spots a 429: the run stops there, because every later call
  would fail too, and the failed case is not scored as a miss.
- `compare` lines up two runs case by case, so a small "after" run can be read
  against a bigger "before" run.
"""

import json
import os
import re
from pathlib import Path

_QUOTA = re.compile(r"\b429\b|RESOURCE_EXHAUSTED")


def is_quota_error(error: str) -> bool:
    return bool(error) and bool(_QUOTA.search(error))


def pick(cases: list[dict], *, core: bool = False, only: str | None = None) -> list[dict]:
    if core:
        cases = [c for c in cases if c.get("core")]
    if only:
        prefixes = only.split(",")
        cases = [c for c in cases if any(c["id"].startswith(p) for p in prefixes)]
    return cases


class Budget:
    """Counts model calls; `allows()` is False once the cap is reached."""

    def __init__(self, max_calls: int | None):
        self.max_calls, self.used = max_calls, 0

    def spend(self, calls: int) -> None:
        self.used += calls

    def allows(self) -> bool:
        return self.max_calls is None or self.used < self.max_calls


def _ratio(entry: dict) -> float:
    return entry["ok"] / entry["runs"] if entry["runs"] else 0.0


def compare(before_dir: Path, after_dir: Path) -> list[dict]:
    """Per-case pass counts of two runs, for the cases both ran."""
    before = json.loads((Path(before_dir) / "scores.json").read_text())["cases"]
    after = json.loads((Path(after_dir) / "scores.json").read_text())["cases"]
    rows = []
    for case_id, now in after.items():
        if case_id not in before:
            continue
        was = before[case_id]
        change = ("better" if _ratio(now) > _ratio(was)
                  else "worse" if _ratio(now) < _ratio(was) else "same")
        rows.append({"id": case_id, "before": f"{was['ok']}/{was['runs']}",
                     "after": f"{now['ok']}/{now['runs']}", "change": change})
    return rows


def print_compare(before_dir: Path, after_dir: Path) -> None:
    rows = compare(before_dir, after_dir)
    for row in rows:
        mark = {"better": "+", "worse": "-", "same": " "}[row["change"]]
        print(f"{mark} {row['id']:28} {row['before']:>6} -> {row['after']}")
    worse = sum(r["change"] == "worse" for r in rows)
    better = sum(r["change"] == "better" for r in rows)
    print(f"\n{len(rows)} cases in both runs: {better} better, {worse} worse.")


# The feeds the news evaluation cases are written for: their questions name fastapi
# (a releases feed) or ask about programming articles (a general feed).
NEWS_EVAL_FEED = "https://github.com/fastapi/fastapi/releases.atom https://dev.to/feed"


def _wants_news(case: dict) -> bool:
    expect = case.get("expect")
    return ((isinstance(expect, list) and "news" in expect)
            or "news" in case.get("setup", {}) or case.get("agent") == "news")


def news_on_for(cases) -> None:
    """Turn the news hand-off on for a run that has news cases: the router only
    offers it while NEWS_FEEDS is set. An existing setting is kept."""
    os.environ.setdefault("WEATHER_ENABLED", "1")  # on wherever the app is deployed
    if any(_wants_news(case) for case in cases):
        os.environ.setdefault("NEWS_FEEDS", NEWS_EVAL_FEED)
