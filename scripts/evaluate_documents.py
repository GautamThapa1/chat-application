"""Measure how well document search finds the right passage, and choose its cut-offs.

    uv run python scripts/evaluate_documents.py run --label baseline
    uv run python scripts/evaluate_documents.py report eval_results/documents/<run>

`run` uses the RAG service's own code on a temporary rag.db and an in-memory
Qdrant; only the embeddings are live (GEMINI_API_KEY, read from .env): one per
passage and question, about 75. `--max-calls` caps them and a 429 stops the
run. Every score is saved, so `report` tries other cut-offs without any call.

Each page of a case document is one passage, shorter than most real ones, so
read the numbers as a comparison, not a promise.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.llm.embeddings import (  # noqa: E402
    DOCUMENT_TASK_TYPE, QUERY_TASK_TYPE, embedding_model,
)
from backend.rag import document_text, documents, search, store  # noqa: E402
from backend.rag.vector_index import VectorIndex  # noqa: E402
from backend.rag.worker import EMBED_INTERVAL, IndexWorker  # noqa: E402
from backend.text_match import keyword_score  # noqa: E402
from scripts.eval_budget import Budget, is_quota_error  # noqa: E402

CASES_PATH = Path(__file__).with_name("document_cases.json")
RESULTS_DIR = ROOT / "eval_results" / "documents"
SCORE_CUTS = (0.0, 0.5, 0.55, 0.58, 0.6, 0.62, 0.64, 0.66, 0.68, 0.7)
KEYWORD_CUTS = (0.0, 0.34, 0.5, 0.6, 0.75, 1.0)


def load_cases(path: Path = CASES_PATH) -> dict:
    return json.loads(path.read_text())


def hit_rate(ranked: list[list[str]], expected: list[str], k: int = 5) -> float:
    """Share of questions whose passage is among the first k."""
    if not expected:
        return 0.0
    return sum(want in found[:k] for found, want in zip(ranked, expected)) / len(expected)


def false_find_rate(ranked: list[list[str]]) -> float:
    """Share of unanswerable questions that returned anything."""
    return sum(bool(found) for found in ranked) / len(ranked) if ranked else 0.0


def ranked(row: dict, side: str, min_score: float, min_keyword: float) -> list[str]:
    """What search would return for one saved question under these cut-offs."""
    vector = [p for p, s in row["vector"] if s >= min_score][:search.CANDIDATES]
    keyword = [p for p, s in row["keyword"] if s >= min_keyword][:search.CANDIDATES]
    return {"vector": vector, "keyword": keyword, "both": search.merge(vector, keyword)}[side]


def embedder(client, budget: Budget, delay: float = 0.7):
    """embed(text, task type) with live Gemini. SystemExit when the budget or
    the quota is used up: the indexing worker retries any ordinary error."""
    from backend.llm.embeddings import embed_text

    def embed(text: str, task_type: str) -> list[float]:
        if not budget.allows():
            raise SystemExit("Stopped: --max-calls is spent.")
        budget.spend(1)
        try:
            return embed_text(client, text, task_type=task_type)
        except Exception as exc:
            if is_quota_error(str(exc)):
                raise SystemExit("Stopped: Gemini's quota is used up (429).") from None
            raise
        finally:
            time.sleep(delay)  # under 100 requests a minute

    return embed


@contextmanager
def _indexed(cases: dict, embed):
    """The case documents in a temporary rag.db and an in-memory Qdrant:
    (index, passages, {point id: "title#page"})."""
    from qdrant_client import QdrantClient

    extract, path = document_text.extract, store.DB_PATH
    index, clock = VectorIndex(QdrantClient(":memory:")), [time.time()]
    try:
        # One passage per page, without building PDF files.
        document_text.extract = lambda name, data: (
            "pdf", len(json.loads(data)), list(enumerate(json.loads(data), 1)))
        with tempfile.TemporaryDirectory() as folder:
            store.DB_PATH = str(Path(folder) / "rag.db")
            store.init_db()
            for doc in cases["documents"]:
                documents.add(1, doc["title"], json.dumps(doc["pages"]).encode())
            worker = IndexWorker(index, lambda text: embed(text, DOCUMENT_TASK_TYPE),
                                 embedding_model(), clock=lambda: clock[0])
            for _ in range(100):
                worker.run_once()
                clock[0] += EMBED_INTERVAL
                if not documents.pending(1):
                    break
            passages = documents.ready_passages(1)
            assert len(passages) == sum(len(d["pages"]) for d in cases["documents"])
            yield index, passages, {p["point_id"]: f"{p['title']}#{p['page']}" for p in passages}
    finally:
        document_text.extract, store.DB_PATH = extract, path


def expected(cases: dict, case: dict) -> str:
    """The "title#page" that answers an answerable case."""
    return next(f"{doc['title']}#{number}" for doc in cases["documents"]
                for number, page in enumerate(doc["pages"], 1) if case["quote"] in page)


def collect(cases: dict, embed) -> dict:
    """Every passage's score for every question, without cut-offs."""
    with _indexed(cases, embed) as (index, passages, names):
        def scores(question: str) -> dict:
            hits = index.search(1, embed(question, QUERY_TASK_TYPE), len(passages))
            words = [(names[p["point_id"]], keyword_score(question, p["title"], p["text"]))
                     for p in passages]
            return {"question": question, "vector": [[names[i], round(s, 4)] for i, s in hits],
                    "keyword": sorted(([n, round(s, 4)] for n, s in words if s > 0),
                                      key=lambda pair: -pair[1])}

        return {
            "answerable": [scores(case["question"]) | {"expect": expected(cases, case)}
                           for case in cases["answerable"]],
            "unanswerable": [scores(question) for question in cases["unanswerable"]],
        }


def found(cases: dict, embed, limit: int = 6) -> dict[str, list[str]]:
    """What the service's own search returns for each question."""
    questions = [case["question"] for case in cases["answerable"]] + cases["unanswerable"]
    with _indexed(cases, embed) as (index, _, names):
        return {question: [names[p["point_id"]] for p in search.search(
            1, question, 0, limit, index, lambda text: embed(text, QUERY_TASK_TYPE))]
            for question in questions}


def run(label: str, max_calls: int | None) -> Path:
    from dotenv import load_dotenv
    from google import genai

    load_dotenv(ROOT / ".env")
    budget = Budget(max_calls)
    embed = embedder(genai.Client(api_key=os.environ["GEMINI_API_KEY"]), budget)
    data = {"label": label, "model": embedding_model()} | collect(load_cases(), embed)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{re.sub(r'[^A-Za-z0-9_-]+', '-', label)}"
    out.mkdir(parents=True)
    (out / "scores.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"{budget.used} embeddings. Saved to {out.relative_to(ROOT)}\n")
    return out


def report(folder: Path) -> None:
    data = json.loads((folder / "scores.json").read_text())
    yes, no = data["answerable"], data["unanswerable"]
    expected = [row["expect"] for row in yes]
    print(f"{len(yes)} answerable, {len(no)} unanswerable questions; {data['model']}\n")
    for side in ("keyword", "vector", "both"):
        found = [ranked(row, side, 0, 0) for row in yes]
        print(f"{side:8} top 1: {hit_rate(found, expected, 1):4.0%}   "
              f"top 5: {hit_rate(found, expected):4.0%}")
    right = sorted(dict(row["vector"])[row["expect"]] for row in yes)
    wrong = sorted((row["vector"][0][1] for row in no), reverse=True)
    print(f"\nright passages, lowest scores: {right[:6]}")
    print(f"unanswerable, highest scores:  {wrong[:6]}")
    print("\nboth sides: right passage in the top 5 / unanswerable that found something")
    print("score \\ keyword " + "".join(f"{cut:>12}" for cut in KEYWORD_CUTS))
    for score in SCORE_CUTS:
        cells = []
        for keyword in KEYWORD_CUTS:
            hits = hit_rate([ranked(r, "both", score, keyword) for r in yes], expected)
            false = false_find_rate([ranked(r, "both", score, keyword) for r in no])
            cells.append(f"{hits:4.0%} /{false:4.0%}")
        print(f"{score:15} " + "".join(f"{cell:>12}" for cell in cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    runs = commands.add_parser("run")
    runs.add_argument("--label", required=True)
    runs.add_argument("--max-calls", type=int, default=100)
    commands.add_parser("report").add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        os.environ.setdefault("DATABASE_KEY", "evaluation")
        report(run(args.label, args.max_calls))
    else:
        report(args.run)


if __name__ == "__main__":
    main()
