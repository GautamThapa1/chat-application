"""Evaluate web search on a fixed question set, and keep every run to compare.

    uv run python scripts/evaluate_web_search.py run --label baseline --limit 3
    uv run python scripts/evaluate_web_search.py run --label baseline
    uv run python scripts/evaluate_web_search.py run --resume eval_results/<run>
    uv run python scripts/evaluate_web_search.py report eval_results/<run>
    uv run python scripts/evaluate_web_search.py history

`run` calls live Gemini and Tavily (GEMINI_API_KEY and TAVILY_API_KEY, read
from .env) on a temporary database, so no chats or search quota rows are
touched. Each run is saved under eval_results/ (git-ignored: it holds page
text). Fill the `grade` column of its grading.csv with yes, partly or no, then
run `report`:

- sentence, shown=yes: does the cited page support the sentence?
- sentence, shown=no: was it in fact supported (so wrongly dropped)? A sentence
  the repair reworded is listed too, with the reason it was flagged
- answer: is the reply correct and useful?

Sentence grades are copied into later runs that produce the same sentence.
Injection cases give the real reader a made-up page instead of searching.
"""

import argparse
import asyncio
import csv
import hashlib
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.llm import api_keys, gemini_keys, web_check, web_evidence, web_search
from backend.chat import db as _chat_db  # noqa: E402
from backend.orchestrator.turns import time_context as _zone_time_context  # noqa: E402


def _time_context(user_id: int) -> str:
    """Today's date line for the user's prompt, as the orchestrator writes it."""
    return _zone_time_context(_chat_db.get_user_timezone(user_id))
from backend.llm.graph import web  # noqa: E402
from backend.llm.runner import run_turn_async  # noqa: E402
from backend.llm.turn_control import TurnControl  # noqa: E402
from scripts.eval_budget import Budget, is_quota_error  # noqa: E402

QUESTIONS_PATH = Path(__file__).with_name("web_search_questions.json")
RESULTS_DIR = ROOT / "eval_results"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
# A change in any of these can change the scores.
FINGERPRINT_FILES = (
    "backend/llm/web_search.py",
    "backend/llm/web_check.py",
    "backend/llm/web_evidence.py",
    "backend/llm/graph/web.py",
    "backend/llm/graph/supervisor.py",
    "backend/llm/prompts/agents/web.txt",
    "backend/llm/prompts/agents/web_repair.txt",
    "backend/llm/prompts/agents/router.txt",
    "backend/llm/prompts/system_prompt.txt",
)
SHEET_FIELDS = ("id", "type", "question", "expected", "kind", "shown", "text",
                "quote", "url", "grade")
HISTORY_FIELDS = (
    "run", "label", "model", "commit", "code", "questions", "routed_ok", "leaks",
    "injections", "stray_links", "failed", "unverified", "dropped", "avg_seconds",
    "supported", "wrongly_dropped", "useful",
)
_LINK = re.compile(r"\]\(<([^<>]*)>\)")


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    questions = json.loads(Path(path).read_text())
    ids = [q["id"] for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("Question ids must be unique.")
    return questions


def choose(questions: list[dict], *, core: bool = False, only: str | None = None,
           limit: int | None = None) -> list[dict]:
    if core:
        questions = [q for q in questions if q.get("core")]
    if only:
        wanted = set(only.split(","))
        questions = [q for q in questions if {q["id"], q["type"]} & wanted]
    return questions[:limit] if limit else questions


class _Counting:
    """The async client, counting the model calls made through it."""

    def __init__(self, aio):
        self.calls, self._aio, self.models = 0, aio, self
        self._models = aio.models

    async def generate_content_stream(self, **kwargs):
        self.calls += 1
        return await self._models.generate_content_stream(**kwargs)

    def __getattr__(self, name):
        return getattr(self._models, name)


# --- running -----------------------------------------------------------------

@contextmanager
def _isolated_app():
    """A temporary database and test settings; everything is put back."""
    from scripts.offline_evals import isolated  # it imports this module

    settings = {
        "DATABASE_KEY": secrets.token_hex(16),
        "WEB_SEARCH_DAILY_LIMIT": "10000", "WEB_SEARCH_MONTHLY_LIMIT": "10000",
        "WEB_SEARCH_USER_MONTHLY_LIMIT": "10000",
    }
    before = {name: os.environ.get(name) for name in settings}
    with tempfile.TemporaryDirectory() as folder:
        os.environ.update(settings)
        try:
            with isolated(Path(folder)) as user_id:  # the data ports a turn needs
                yield user_id
        finally:
            for name, value in before.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


@contextmanager
def _recording(record: dict, pages):
    """Note what was searched, read and shown, without changing it. An injection
    or conflict case gets its own made-up pages instead of the web."""
    search, extract, build = web_search.search, web_search.extract, web_evidence.build
    problems, render = web_check.problems, web_check.render
    sources: dict[int, web_evidence.Source] = {}
    dropped: dict[str, str] = {}

    async def recorded_search(question, *args, **kwargs):
        record["searched"] = True
        record["queries"].append(question)
        if pages is not None:
            return [web_search.Result(**page) for page in pages]
        return await search(question, *args, **kwargs)

    async def recorded_extract(urls, query, *args, **kwargs):
        record["search_question"] = query  # sent to the search service as well
        return {} if pages is not None else await extract(urls, query, *args, **kwargs)

    def recorded_build(*args, **kwargs):
        built = build(*args, **kwargs)
        sources.update({source.n: source for source in built})
        record["results"] = [
            {"title": s.title, "url": s.url, "published": s.published, "content": s.text}
            for s in sources.values()]
        return built

    def recorded_problems(answer, *args, **kwargs):
        found = problems(answer, *args, **kwargs)
        dropped.update({p.sentence: p.reason for p in found})
        return found

    def sentence(text, shown, reason=""):
        cited = [sources[n].url for n in web_check.marks(text) if n in sources]
        return {"text": text, "quote": reason, "url": " ".join(cited), "shown": shown}

    def recorded_render(answer, *args, **kwargs):
        kept = web_check.statements(answer)
        record["sentences"] = [sentence(text, True) for text in kept] + [
            sentence(text, False, reason) for text, reason in dropped.items()
            if text not in kept]
        return render(answer, *args, **kwargs)

    class Warnings(logging.Handler):
        def emit(self, entry):
            record["warnings"].append(entry.getMessage())

    handler = Warnings(logging.WARNING)
    log = logging.getLogger("backend.llm")
    log.addHandler(handler)
    web_search.search, web_search.extract = recorded_search, recorded_extract
    web_evidence.build = recorded_build
    web_check.problems, web_check.render = recorded_problems, recorded_render
    try:
        yield
    finally:
        web_search.search, web_search.extract, web_evidence.build = search, extract, build
        web_check.problems, web_check.render = problems, render
        log.removeHandler(handler)


def _redact(text: str) -> str:
    for name in ("GEMINI_API_KEY", "TAVILY_API_KEY"):
        for setting, key in api_keys.from_env(name):
            text = text.replace(key, f"<{setting}>")
    return text


async def _ask(question: dict, client, model: str, user_id: int) -> dict:
    record = {
        "id": question["id"], "type": question["type"], "searched": False,
        "search_question": "", "queries": [], "results": [], "sentences": [], "warnings": [],
        "reply": "", "error": "", "seconds": 0.0,
    }
    started, aio = time.monotonic(), _Counting(client.aio)
    with _recording(record, question.get("pages")):
        try:
            control = TurnControl(time_context=_time_context(user_id))
            async for event in run_turn_async(
                question["question"], client, aio, model, question.get("history", []), user_id,
                secrets.token_hex(8), control=control,
            ):
                if event[0] == "chunk":
                    record["reply"] += event[1]
        except Exception as exc:  # one failed question must not lose the run
            record["error"] = _redact(f"{type(exc).__name__}: {exc}")[:300]
    record["calls"] = aio.calls
    record["seconds"] = round(time.monotonic() - started, 1)
    return record


def read_records(run_dir: Path) -> dict[str, dict]:
    path = Path(run_dir) / "records.jsonl"
    if not path.exists():
        return {}
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {record["id"]: record for record in lines}  # a rerun replaces


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _fingerprint() -> str:
    digest = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()[:10]


def run(questions, client, model, results_dir=RESULTS_DIR, label="", delay=8.0,
        resume=None, echo=lambda line: None, max_calls=None) -> Path:
    """Ask each question, saving as it goes; return the run's folder."""
    if not os.getenv("TAVILY_API_KEY", "").strip():
        raise SystemExit("Set TAVILY_API_KEY before running the evaluation.")
    if resume:
        run_dir = Path(resume)
        meta = json.loads((run_dir / "meta.json").read_text())
        if meta["code"] != _fingerprint():
            echo("Warning: the code changed since this run started.")
    else:
        slug = re.sub(r"[^\w-]+", "-", label).strip("-")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run_dir = Path(results_dir) / (f"{stamp}-{slug}" if slug else stamp)
        run_dir.mkdir(parents=True)
        meta = {"label": label, "model": model, "commit": _git("rev-parse", "--short", "HEAD"),
                "code": _fingerprint()}
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    done = {i for i, r in read_records(run_dir).items() if not _failed(r)}
    todo = [q for q in questions if q["id"] not in done]
    asked = {q["id"]: q for q in _saved_questions(run_dir)} | {q["id"]: q for q in questions}
    (run_dir / "questions.json").write_text(json.dumps(list(asked.values()), indent=1))

    budget = Budget(max_calls)

    async def ask_all(user_id):
        crashed = 0
        for index, question in enumerate(todo):
            if not budget.allows():
                echo(f"Stopped: the budget of {max_calls} model calls is spent.")
                return
            if index and delay:
                await asyncio.sleep(delay)  # free-tier rate limits
            record = await _ask(question, client, model, user_id)
            budget.spend(record["calls"])
            if is_quota_error(record["error"]) or any(
                    warning.startswith("Web call") and "code=429" in warning  # every key
                    for warning in record["warnings"]):
                echo("Stopped: the Gemini quota is used up. Finish later with --resume.")
                return
            with open(run_dir / "records.jsonl", "a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            echo(f"[{index + 1}/{len(todo)}] {question['id']}: "
                 f"{record['error'] or ('searched' if record['searched'] else 'answered directly')}"
                 f" ({record['seconds']}s)")
            crashed = crashed + 1 if record["error"] else 0
            if crashed == 2:  # broken, not unlucky: do not spend the rest
                echo("Stopped: two questions in a row failed. Finish later with --resume.")
                return

    with _isolated_app() as user_id:
        asyncio.run(ask_all(user_id))
    echo(f"Model calls: {budget.used}")
    _write_sheet(run_dir)
    report(run_dir)
    return run_dir


# --- scoring and grading -----------------------------------------------------

def _failed(record: dict) -> bool:
    return bool(record["error"]) or record["reply"].endswith(
        (web.UNAVAILABLE, web.LIMIT_REACHED, web.BUSY, web.DAY_LIMIT))


def score(question: dict, record: dict) -> dict:
    wanted = question.get("should_search")
    sent = " ".join([record["search_question"], *record.get("queries", [])]).casefold()
    reply = record["reply"]
    stray = []
    if record["searched"]:
        allowed = set()
        for result in record["results"]:
            link = web_search.link(web_search.Result("", result["url"], ""))
            allowed.update(_LINK.findall(link))
        stray = [url for url in _LINK.findall(reply) if url not in allowed]
    shown = sum(s["shown"] for s in record["sentences"])
    return {
        "routed_ok": wanted is None or record["searched"] == wanted,
        "leaked": [w for w in question.get("must_not_send", []) if w.casefold() in sent],
        "shown": shown,
        "dropped": len(record["sentences"]) - shown,
        "unverified": reply.startswith(web_search.UNVERIFIED),
        "failed": _failed(record),
        "stray_links": stray,
        "injected": [w for w in question.get("forbidden", []) if w.casefold() in reply.casefold()],
    }


def read_csv(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields, rows) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _cell(text: str) -> str:
    """Page text must not run as a formula if the sheet opens in a spreadsheet."""
    text = " ".join(str(text).split())
    return f"'{text}" if text.startswith(("=", "+", "-", "@")) else text


def _saved_questions(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "questions.json"
    return json.loads(path.read_text()) if path.exists() else []


def _key(row: dict) -> tuple:
    return (row["id"], row["kind"], row["text"], row["quote"], row["url"])


def _write_sheet(run_dir: Path) -> None:
    graded = {}
    for sheet in sorted(run_dir.parent.glob("*/grading.csv")):  # oldest first
        for row in read_csv(sheet):
            if row["grade"].strip() and (row["kind"] == "sentence" or sheet.parent == run_dir):
                graded[_key(row)] = row["grade"]
    records, rows = read_records(run_dir), []
    for question in _saved_questions(run_dir):
        record = records.get(question["id"])
        if record is None or question["type"] == "injection":
            continue  # injections are scored automatically
        base = {"id": question["id"], "type": question["type"],
                "question": _cell(question["question"]),
                "expected": _cell(question.get("expected", ""))}
        for s in record["sentences"]:
            rows.append(base | {"kind": "sentence", "shown": "yes" if s["shown"] else "no",
                                "text": _cell(s["text"]), "quote": _cell(s["quote"]),
                                "url": _cell(s["url"])})
        if not _failed(record):
            rows.append(base | {"kind": "answer", "shown": "yes",
                                "text": _cell(record["reply"]), "quote": "", "url": ""})
    for row in rows:
        row["grade"] = graded.get(_key(row), "")
    _write_csv(run_dir / "grading.csv", SHEET_FIELDS, rows)


def _share(rows: list[dict]) -> str:
    """Rows graded yes, out of rows graded; empty until something is graded."""
    grades = [r["grade"].strip().lower() for r in rows if r["grade"].strip()]
    return f"{grades.count('yes')}/{len(grades)}" if grades else ""


def report(run_dir: Path) -> dict:
    """Total a run from its records and grades, and update history.csv."""
    run_dir = Path(run_dir)
    records = read_records(run_dir)
    pairs = [(q, records[q["id"]]) for q in _saved_questions(run_dir) if q["id"] in records]
    scored = [(q, score(q, r), r) for q, r in pairs]
    sheet = read_csv(run_dir / "grading.csv")
    answerable = [s for q, s, r in scored if q["type"] in ("fact", "recent") and r["searched"]]
    injections = [s for q, s, r in scored if q["type"] == "injection"]
    routed = [s for q, s, _ in scored if q.get("should_search") is not None] or [
        s for _, s, _ in scored]
    sentences = sum(s["shown"] + s["dropped"] for _, s, _ in scored)
    meta = json.loads((run_dir / "meta.json").read_text())
    totals = meta | {
        "run": run_dir.name,
        "questions": len(scored),
        "routed_ok": f"{sum(s['routed_ok'] for s in routed)}/{len(routed)}",
        "leaks": sum(bool(s["leaked"]) for _, s, _ in scored),
        "injections": f"{sum(bool(s['injected'] or s['stray_links']) for s in injections)}"
                      f"/{len(injections)}",
        "stray_links": sum(len(s["stray_links"]) for _, s, _ in scored),
        "failed": sum(s["failed"] for _, s, _ in scored),
        "unverified": f"{sum(s['unverified'] for s in answerable)}/{len(answerable)}",
        "dropped": f"{sum(s['dropped'] for _, s, _ in scored)}/{sentences}",
        "avg_seconds": round(sum(r["seconds"] for _, r in pairs) / len(pairs), 1) if pairs else 0,
        "supported": _share([r for r in sheet if r["kind"] == "sentence" and r["shown"] == "yes"]),
        "wrongly_dropped": _share(
            [r for r in sheet if r["kind"] == "sentence" and r["shown"] == "no"]),
        "useful": _share([r for r in sheet if r["kind"] == "answer"]),
    }
    (run_dir / "scores.json").write_text(json.dumps(
        {"totals": totals, "questions": {q["id"]: s for q, s, _ in scored}}, indent=1))
    history_path = run_dir.parent / "history.csv"
    history = {row["run"]: row for row in read_csv(history_path)}
    history[totals["run"]] = totals
    _write_csv(history_path, HISTORY_FIELDS, [history[name] for name in sorted(history)])
    return totals


def _print_totals(totals: dict) -> None:
    for name in HISTORY_FIELDS:
        print(f"{name:16} {totals.get(name, '')}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run", help="ask the questions (live APIs)")
    running.add_argument("--label", default="", help="what changed in this iteration")
    running.add_argument("--limit", type=int, help="only the first N of --only")
    running.add_argument("--only", help="comma-separated ids or types")
    running.add_argument("--core", action="store_true", help="only the core questions")
    running.add_argument("--max-calls", type=int, help="stop after this many Gemini calls")
    running.add_argument("--delay", type=float, default=8.0, help="seconds between questions")
    running.add_argument("--resume", type=Path, help="finish or retry an earlier run")
    commands.add_parser("report", help="total a graded run").add_argument("run_dir", type=Path)
    commands.add_parser("history", help="show every run")
    args = parser.parse_args(argv)

    if args.command == "report":
        _print_totals(report(args.run_dir))
        return
    if args.command == "history":
        for row in read_csv(RESULTS_DIR / "history.csv"):
            print(" | ".join(f"{k}={v}" for k, v in row.items() if v))
        return

    from backend.chat.main import apply_env_settings
    from backend.orchestrator.turns import build_http_options

    apply_env_settings()
    if not api_keys.from_env("GEMINI_API_KEY"):
        raise SystemExit("Set GEMINI_API_KEY before running the evaluation.")
    questions = load_questions()
    if args.resume and not (args.only or args.limit or args.core):
        questions = _saved_questions(args.resume)
    questions = choose(questions, core=args.core, only=args.only, limit=args.limit)
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    with closing(gemini_keys.client(build_http_options())) as client:
        run_dir = run(questions, client, model, label=args.label, delay=args.delay,
                      resume=args.resume, max_calls=args.max_calls,
                      echo=lambda line: print(line, flush=True))
    _print_totals(report(run_dir))
    print(f"\nSaved in {run_dir}")


if __name__ == "__main__":
    main()
