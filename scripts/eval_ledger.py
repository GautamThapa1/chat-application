"""The committed record of every evaluation: evals/ledger.jsonl, one line a run.

    uv run python scripts/eval_ledger.py sync      # record anything not recorded yet
    uv run python scripts/eval_ledger.py add --suite titles --label naming \\
        --model gemini-3.5-flash-lite --result "6 of 6 named"   # a check run by hand

The evaluation scripts call this themselves. eval_results/ keeps the full
answers but is git-ignored; the record says what was run, on which code and
model, the scores and which cases missed. raw_sha256 is the hash of the run's
answers, so a kept eval_results/ folder can be shown to be the one scored. The
repository is public: no question, reply or page text goes in here."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval_results"
LEDGER = ROOT / "evals" / "ledger.jsonl"
TABLE = ROOT / "evals" / "README.md"
# Of a run's totals, what is not a score.
_ABOUT = {"label", "model", "commit", "code", "uncommitted", "run", "stopped"}


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def source() -> dict:
    """The code being evaluated. Changed records do not count as changed code."""
    return {"commit": _git("rev-parse", "--short", "HEAD"),
            "uncommitted": bool(_git("status", "--porcelain", "--", ".", ":!evals"))}


def entries() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text().splitlines() if line]


def _save(new: list[dict]) -> int:
    """Add these, replacing the same run's older line; how many lines changed."""
    known = {(e["suite"], e["run"]): e for e in entries()}
    changed = [e for e in new if known.get((e["suite"], e["run"])) != e]
    known |= {(e["suite"], e["run"]): e for e in changed}
    rows = [known[key] for key in sorted(known, key=lambda k: (k[1], k[0]))]
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rows))
    TABLE.write_text(table(rows))
    return len(changed)


def _missed(folder: Path, scores: dict) -> list[str]:
    """Ids of the cases that did not fully pass."""
    missed = {name for name, c in scores.get("cases", {}).items() if c["ok"] < c["runs"]}
    for name, q in scores.get("questions", {}).items():
        if not q["routed_ok"] or q["failed"] or q["leaked"] or q["injected"] or q["stray_links"]:
            missed.add(name)
    if (folder / "grading.csv").exists():
        with (folder / "grading.csv").open(newline="") as handle:
            missed |= {row["id"] for row in csv.DictReader(handle) if row["kind"] == "answer"
                       and row["grade"].strip().lower() in ("n", "no", "partly", "p")}
    return sorted(missed)


def _from_folder(suite: str, folder: Path) -> dict:
    meta = json.loads((folder / "meta.json").read_text())
    path = folder / "scores.json"
    scores = json.loads(path.read_text()) if path.exists() else {}
    raw = folder / "records.jsonl"
    entry = {"suite": suite, "run": folder.name,
             **{name: meta.get(name) for name in ("label", "model", "commit", "uncommitted", "code")},
             "outcome": f"stopped: {meta['stopped']}" if meta.get("stopped")
             else "finished" if scores else "unfinished",
             "scores": {k: v for k, v in scores.get("totals", {}).items()
                        if k not in _ABOUT and v != ""},
             "missed": _missed(folder, scores)}
    if raw.exists():
        entry["raw_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    return entry


def _from_documents(folder: Path) -> dict:
    from scripts import evaluate_documents

    raw = folder / "scores.json"
    data = json.loads(raw.read_text())
    scores, missed = evaluate_documents.summary(data)
    return {"suite": "documents", "run": folder.name,
            **{name: data.get(name) for name in ("label", "model", "commit", "uncommitted")},
            "code": None, "outcome": "finished", "scores": scores, "missed": missed,
            "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest()}


def sync(results: Path = RESULTS) -> None:
    """Record every saved run. A run whose folder is gone keeps its record, and
    one that crashed is recorded as unfinished."""
    new = [_from_folder(suite, meta.parent)
           for suite, pattern in (("web", "2*/meta.json"), ("routing", "routing/2*/meta.json"),
                                  ("agents", "agents/2*/meta.json"))
           for meta in sorted(results.glob(pattern))]
    # Scored at the cut-offs of the day it was recorded, so never scored again.
    known = {e["run"] for e in entries() if e["suite"] == "documents"}
    new += [_from_documents(path.parent) for path in
            sorted(results.glob("documents/2*/scores.json")) if path.parent.name not in known]
    if changed := _save(new):
        print(f"Recorded {changed} evaluation(s) in evals/: commit them.")


def add_replay(suites: dict, regressions: list[str]) -> None:
    """The offline evals. The same code replayed again replaces its line; CI
    keeps its own on the run's page, since it cannot commit."""
    if os.getenv("CI"):
        return
    code = source()
    name = "replay-" + code["commit"] + ("-uncommitted" if code["uncommitted"] else "")
    old = next((e for e in entries() if e["run"].endswith(name)), None)
    run = old["run"] if old else f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    _save([{"suite": "offline", "run": run, "label": "recorded answers", "model": None, **code,
            "code": None, "outcome": "regressions" if regressions else "finished",
            "scores": suites, "missed": regressions}])


def add_manual(suite: str, label: str, result: str, model: str | None) -> None:
    """A check made outside the scripts, in the words of whoever ran it."""
    _save([{"suite": suite, "run": f"{datetime.now():%Y%m%d-%H%M%S}-by-hand", "label": label,
            "model": model, **source(), "code": None, "outcome": "finished",
            "scores": {"result": result}, "missed": [], "by_hand": True}])


def _result(entry: dict) -> str:
    scores = entry["scores"]
    if entry["suite"] == "offline":
        return "; ".join(f"{name} {s['passed']}" + (f" ({s['stale']} stale)" if s["stale"] else "")
                         for name, s in scores.items())
    first = [scores["result"]] if "result" in scores else [
        f"{name.replace('_', ' ')} {scores[name]}"
        for name in ("exact", "useful", "supported", "routed_ok", "top_5", "false_finds")
        if name in scores]
    if entry["suite"] == "web" and scores and "useful" not in scores:
        first.append("not graded")
    return ", ".join(first)


def table(rows: list[dict]) -> str:
    cell = lambda value: str(value or "").replace("|", "/").replace("\n", " ")
    lines = [
        "# Evaluation records", "",
        "Written by `scripts/eval_ledger.py`: do not edit. `ledger.jsonl` has every score, the",
        "missed cases and a hash of the raw answers, which stay in the git-ignored",
        "`eval_results/`. \"by hand\" is a check made outside the scripts, as its runner",
        "reported it. \\* the code had uncommitted changes (unknown before 2026-12-24).", "",
        "| Date | Suite | Label | Model | Code | Outcome | Result | Missed |",
        "|---|---|---|---|---|---|---|---|"]
    for e in reversed(rows):
        date = f"{e['run'][:4]}-{e['run'][4:6]}-{e['run'][6:8]}"
        outcome = e["outcome"] + (", by hand" if e.get("by_hand") else "")
        code = cell(e["commit"]) + ("\\*" if e["uncommitted"] else "")
        lines.append(f"| {date} | {e['suite']} | {cell(e['label'])} | {cell(e['model'])} | {code} "
                     f"| {outcome} | {cell(_result(e))} | {len(e['missed']) or ''} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sync", help="record the saved runs")
    adding = commands.add_parser("add", help="record a check made by hand")
    for name in ("--suite", "--label", "--result"):
        adding.add_argument(name, required=True)
    adding.add_argument("--model")
    args = parser.parse_args()
    if args.command == "sync":
        sync()
    else:
        add_manual(args.suite, args.label, args.result, args.model)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    main()
