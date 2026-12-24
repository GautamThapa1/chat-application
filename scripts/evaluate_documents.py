"""Measure how well document search finds the right passage, and choose its cut-offs.

    uv run python scripts/evaluate_documents.py run --label baseline
    uv run python scripts/evaluate_documents.py report eval_results/documents/<run>

`run` uses the RAG service's own code on a temporary rag.db and an in-memory
Qdrant; only the embeddings are live (GEMINI_API_KEY, read from .env): one per
passage, question and other wording (`also` in the cases), about 215, or 175 with
`--reuse` on an earlier run of the same documents. `--max-calls` caps them and a 429 stops the
run. Every score is saved, so `report` tries other cut-offs without any call.

    uv run python scripts/evaluate_documents.py tables [--live]

`tables` asks about cells and sentences of the PDFs in tests/rag/files (tables,
page columns), read with and without DOCUMENT_LAYOUT. Without `--live` it makes
no call: does a passage hold each value in its row and under its column name?
(Plain text has no cells, so without layout only the sentences can count.) With
it, about 95 embeddings: are the words of the answer in the top 5, among the
other case documents?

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
from backend.rag import document_text, documents, limits, search, store  # noqa: E402
from backend.rag.blocks import Text  # noqa: E402
from backend.rag.vector_index import VectorIndex  # noqa: E402
from backend.rag.worker import EMBED_INTERVAL, IndexWorker  # noqa: E402
from backend.text_match import keyword_score  # noqa: E402
from scripts.eval_budget import Budget, is_quota_error  # noqa: E402

CASES_PATH = Path(__file__).with_name("document_cases.json")
TABLE_CASES_PATH = Path(__file__).with_name("document_table_cases.json")
TABLE_FILES = ROOT / "tests" / "rag" / "files"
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


def expanded(row: dict, min_score: float, min_keyword: float) -> list[str]:
    """What search would return with the question's other wordings too: every
    wording's two rankings merged, the question's own counted twice."""
    def sides(scores: dict) -> list[list[str]]:
        return [ranked(scores, side, min_score, min_keyword) for side in ("vector", "keyword")]

    return search.merge(*sides(row) * 2, *(r for also in row.get("also", []) for r in sides(also)))


def all_found_rate(ranked: list[list[str]], expected: list[list[str]], k: int = 5) -> float:
    """Share of questions with every passage they need among the first k."""
    pairs = list(zip(ranked, expected))
    return sum(set(want) <= set(found[:k]) for found, want in pairs) / len(pairs) if pairs else 0.0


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
            "pdf", len(json.loads(data)),
            [(number, [Text(page)]) for number, page in enumerate(json.loads(data), 1)])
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


def expected(cases: dict, quote: str) -> str:
    """The "title#page" that holds a quote."""
    return next(f"{doc['title']}#{number}" for doc in cases["documents"]
                for number, page in enumerate(doc["pages"], 1) if quote in page)


def collect(cases: dict, embed, saved: dict | None = None) -> dict:
    """Every passage's score for every question and its other wordings, without
    cut-offs. A question scored in `saved` (an earlier run) is not embedded again."""
    known = {row["question"]: {k: row[k] for k in ("question", "vector", "keyword")}
             for rows in ("answerable", "unanswerable") for row in (saved or {}).get(rows, [])}
    with _indexed(cases, embed) as (index, passages, names):
        def scores(question: str) -> dict:
            hits = index.search(1, embed(question, QUERY_TASK_TYPE), len(passages))
            words = [(names[p["point_id"]], keyword_score(question, p["title"], p["text"]))
                     for p in passages]
            return {"question": question, "vector": [[names[i], round(s, 4)] for i, s in hits],
                    "keyword": sorted(([n, round(s, 4)] for n, s in words if s > 0),
                                      key=lambda pair: -pair[1])}

        def asked(question: str, also: list[str]) -> dict:
            return (known.get(question) or scores(question)) | {"also": [scores(w) for w in also]}

        other = cases.get("unanswerable_also", {})
        return {
            "answerable": [asked(case["question"], case.get("also", []))
                           | {"expect": expected(cases, case["quote"])}
                           for case in cases["answerable"]],
            "hard": [asked(case["question"], case["also"])
                     | {"kind": case["kind"], "expect": [expected(cases, q) for q in case["quotes"]]}
                     for case in cases.get("hard", [])],
            "unanswerable": [asked(q, other.get(q, [])) for q in cases["unanswerable"]],
        }


def found(cases: dict, embed, limit: int = 6) -> dict[str, list[str]]:
    """What the service's own search returns for each question."""
    questions = [case["question"] for case in cases["answerable"]] + cases["unanswerable"]
    with _indexed(cases, embed) as (index, _, names):
        return {question: [names[p["point_id"]] for p in search.search(
            1, question, 0, limit, index, lambda text: embed(text, QUERY_TASK_TYPE))]
            for question in questions}


def run(label: str, max_calls: int | None, reuse: Path | None = None) -> Path:
    from dotenv import load_dotenv
    from google import genai

    load_dotenv(ROOT / ".env")
    budget = Budget(max_calls)
    embed = embedder(genai.Client(api_key=os.environ["GEMINI_API_KEY"]), budget)
    saved = json.loads((reuse / "scores.json").read_text()) if reuse else None
    if saved and saved["model"] != embedding_model():
        raise SystemExit("--reuse needs a run with the same embedding model.")
    data = {"label": label, "model": embedding_model()} | collect(load_cases(), embed, saved)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{re.sub(r'[^A-Za-z0-9_-]+', '-', label)}"
    out.mkdir(parents=True)
    (out / "scores.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"{budget.used} embeddings. Saved to {out.relative_to(ROOT)}\n")
    return out


def report_expansion(data: dict) -> None:
    """The question alone against the question with its other wordings, at the
    service's own cut-offs."""
    cuts = (limits.min_score(), limits.min_keyword())
    ways = {"question alone": lambda row: ranked(row, "both", *cuts),
            "with other wordings": lambda row: expanded(row, *cuts)}
    kinds = list(dict.fromkeys(row["kind"] for row in data["hard"]))
    groups = {"easy": [{**row, "expect": [row["expect"]]} for row in data["answerable"]],
              "hard": data["hard"],
              **{f"  {kind}": [r for r in data["hard"] if r["kind"] == kind] for kind in kinds}}
    print(f"\nother wordings, at the cut-offs {cuts[0]} / {cuts[1]}")
    for name, rows in groups.items():
        cells = []
        for way in ways.values():
            found = [way(row) for row in rows]
            first = sum(bool(f) and f[0] in row["expect"] for f, row in zip(found, rows)) / len(rows)
            cells.append(f"top 1 {first:4.0%}, all in top 5 "
                         f"{all_found_rate(found, [r['expect'] for r in rows]):4.0%}")
        print(f"{name:10} ({len(rows):2})  " + "   |   ".join(cells))
    print("unanswerable that found something: " + ", ".join(
        f"{false_find_rate([way(row) for row in data['unanswerable']]):.0%} {name}"
        for name, way in ways.items()))
    for row in data["hard"]:
        alone, more = ([want in way(row)[:5] for want in row["expect"]] for way in ways.values())
        if not all(alone) or not all(more):
            print(f"  {row['kind']:7} alone {sum(alone)}/{len(alone)}, "
                  f"with others {sum(more)}/{len(more)}: {row['question']}")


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
    if data.get("hard"):
        report_expansion(data)


def _row_cells(line: str) -> list[str]:
    """The cells of one line of a table passage (backend/rag/passages.py)."""
    if not (line.startswith("| ") and line.endswith(" |")):
        return []
    cells = re.findall(r"((?:\\[\\|]|[^\\|])*)\|", line[1:])
    return [re.sub(r"\\([\\|])", r"\1", cell).strip() for cell in cells]


def cell_found(passages: list[str], row: str, column: str, value: str) -> bool:
    """Whether one passage has the value in its row and under its column's name."""
    for passage in passages:
        names: list[str] = []
        before: list[str] = []
        for cells in map(_row_cells, passage.split("\n")):
            if cells and set(cells) == {"---"}:
                names = before
            elif (names and len(cells) == len(names) and cells[0] == row
                  and column in names and cells[names.index(column)] == value):
                return True
            before = cells
    return False


def answered(case: dict, passages: list[str]) -> bool:
    """Whether one of the passages holds a table case's answer."""
    if "quote" in case:
        return any(case["quote"] in " ".join(passage.split()) for passage in passages)
    return cell_found(passages, case["row"], case["column"], case["value"])


def mentions(case: dict, passage: str) -> bool:
    """Whether the passage has the words of the answer, wherever they stand:
    plain text has no cells, so this is what compares it fairly with tables."""
    text = " ".join(passage.split())
    return (case["quote"] in text if "quote" in case
            else case["row"] in text and case["value"] in text)


def table_passages(layout: bool) -> list[tuple[str, int, str]]:
    """(file, page, passage) of the table files, as an upload stores them."""
    before = os.environ.get("DOCUMENT_LAYOUT")
    os.environ["DOCUMENT_LAYOUT"] = str(int(layout))
    try:
        return [(name, page, text) for name in load_cases(TABLE_CASES_PATH)["files"]
                for page, text in documents._read_file(name, (TABLE_FILES / name).read_bytes())[2]]
    finally:
        if before is None:
            del os.environ["DOCUMENT_LAYOUT"]
        else:
            os.environ["DOCUMENT_LAYOUT"] = before


def _top(question: str, vector: list[float], stored: list[tuple[str, str, list[float]]],
         k: int = 5) -> list[str]:
    """The best k passages at the service's own cut-offs."""
    import numpy as np

    def cosine(other: list[float]) -> float:
        return float(np.dot(vector, other) / (np.linalg.norm(vector) * np.linalg.norm(other)))

    def best(scores: list[float], least: float) -> list[str]:
        order = sorted(range(len(stored)), key=lambda n: -scores[n])
        return [str(n) for n in order if scores[n] > 0 and scores[n] >= least][:search.CANDIDATES]

    merged = search.merge(
        best([cosine(v) for _, _, v in stored], limits.min_score()),
        best([keyword_score(question, title, text) for title, text, _ in stored],
             limits.min_keyword()))
    return [stored[int(n)][1] for n in merged[:k]]


def tables(max_calls: int | None, live: bool) -> None:
    cases = load_cases(TABLE_CASES_PATH)["cases"]
    read = {layout: table_passages(layout) for layout in (False, True)}
    missed = {}
    for layout, passages in read.items():
        texts = [text for _, _, text in passages]
        missed[layout] = [case for case in cases if not answered(case, texts)]
        print(f"layout {'on ' if layout else 'off'}: {len(cases) - len(missed[layout])} of "
              f"{len(cases)} answers are whole in a passage ({len(passages)} passages)")
    for case in missed[True]:
        print(f"  missing: {case['question']}")
    if not live:
        return
    from dotenv import load_dotenv
    from google import genai
    from backend.llm.embeddings import note_embedding_text

    load_dotenv(ROOT / ".env")
    budget, vectors = Budget(max_calls), {}
    embed = embedder(genai.Client(api_key=os.environ["GEMINI_API_KEY"]), budget)

    def vector(text: str, task: str) -> list[float]:
        if (text, task) not in vectors:
            vectors[text, task] = embed(text, task)
        return vectors[text, task]

    others = [(doc["title"], page) for doc in load_cases()["documents"] for page in doc["pages"]]
    for layout, passages in read.items():
        stored = [(title, text, vector(note_embedding_text(title, text), DOCUMENT_TASK_TYPE))
                  for title, text in others + [(name, text) for name, _, text in passages]]
        lost = [case for case in cases if not any(mentions(case, text) for text in _top(
            case["question"], vector(case["question"], QUERY_TASK_TYPE), stored))]
        print(f"layout {'on ' if layout else 'off'}: {len(cases) - len(lost)} of {len(cases)} "
              "questions find the words of their answer in the top 5")
        for case in lost if layout else []:
            print(f"  not in the top 5: {case['question']}")
    print(f"{budget.used} embeddings.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    runs = commands.add_parser("run")
    runs.add_argument("--label", required=True)
    runs.add_argument("--max-calls", type=int, default=100)
    runs.add_argument("--reuse", type=Path, help="an earlier run whose question scores to keep")
    table = commands.add_parser("tables")
    table.add_argument("--live", action="store_true")
    table.add_argument("--max-calls", type=int, default=120)
    commands.add_parser("report").add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        os.environ.setdefault("DATABASE_KEY", "evaluation")
        report(run(args.label, args.max_calls, args.reuse))
    elif args.command == "tables":
        tables(args.max_calls, args.live)
    else:
        report(args.run)


if __name__ == "__main__":
    main()
