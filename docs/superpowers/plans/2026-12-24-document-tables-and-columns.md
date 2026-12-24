# Document Tables and Columns Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Uploaded PDFs and Markdown files with tables or side-by-side columns give passages that keep each value with its row and column names.

**Architecture:** A child process (`read_pdf.py`) reads a PDF with pypdfium2 and turns each page into blocks (`Text`, `Table`) using pure geometry rules (`layout.py`). `passages.py` turns blocks into passages; a table becomes a Markdown pipe table in the existing `text` column. Storage, contract, embedding and search do not change.

**Tech Stack:** Python 3.12, pypdfium2 (new), pypdf (plain fallback), React.

**Spec:** `docs/superpowers/specs/2026-12-24-document-tables-and-columns-design.md`

## Global Constraints

- One new dependency: `pypdfium2>=5.16,<6`. No change to `rag.proto` or the database schema.
- `CHUNK_CHARS` 1500 and `CHUNK_OVERLAP` 200 stay. A page of only `Text` must give exactly the passages `split_text` gives today.
- Limits stay: 4 MB, 50 pages, 300 passages. An upload stops at 120 s in the web app, so reading ends within 100 s.
- No character of a page may be lost: if the blocks' non-space characters differ from the page's (as a multiset), that page falls back to plain text.
- Never log file text, titles or cell values: only counts, seconds and error types.
- Document text in the browser is text nodes only: never HTML or Markdown.
- Tests first. Commit to `main`, one logical change each; **ask before pushing** (a push deploys). Ask before live Gemini runs (shared daily quota).

## Review Focus

1. A PDF that hangs or crashes the parser: the upload is refused with "This PDF could not be read." and the service keeps running. (Task 2)
2. A rotated page (`/Rotate 90`, common for wide tables): rows are still rows. (Task 3)
3. Prose with accidental gaps, a contents page, a numbered list or a signature block: not mangled, no text lost. (Task 3)
4. A cell holding `|`, a line break or `<b>`: stays one cell, shown as typed. (Tasks 1, 5)
5. A 30-column table: every passage within 1500 characters, each value still under its column name. (Task 1)

## Files

| File | Responsibility |
|---|---|
| `backend/rag/blocks.py` (new) | `Text`, `Table`, their JSON form |
| `backend/rag/passages.py` (new) | blocks to passages; Markdown text to blocks |
| `backend/rag/layout.py` (new) | words and lines of one page to blocks; pure, no PDF library |
| `backend/rag/read_pdf.py` (new) | the child process: pypdfium2, limits, fallback |
| `backend/rag/document_text.py` | file type, starting the child, refusals |
| `tests/rag/files/*.pdf` (new) | realistic made-up PDFs |
| `scripts/evaluate_documents.py`, `scripts/document_table_cases.json` (new) | before and after |
| `frontend/src/components/PassageDialog.jsx`, `frontend/src/passageTable.js` (new) | the grid |

---

### Task 1: Table passages, and Markdown tables

**Files:** Create `backend/rag/blocks.py`, `backend/rag/passages.py`, `tests/rag/test_passages.py`. Modify `backend/rag/document_text.py`, `backend/rag/documents.py` (`_read_file`), `scripts/evaluate_documents.py` (`_indexed`), `tests/rag/test_documents.py` (the `_pdf_pages` stand-in).

**Interfaces (produces):**
- `blocks.Text(text: str)`; `blocks.Table(header: list[str], rows: list[list[str]], caption: str = "")`; both frozen dataclasses; `Block = Text | Table`. `header` is `[]` when the table has none.
- `passages.table_passages(table: Table, limit: int) -> list[str]`
- `passages.split(pages: list[tuple[int, list[Block]]]) -> list[tuple[int, str]]`
- `passages.markdown_blocks(text: str) -> list[Block]`
- `document_text.extract(filename, data) -> tuple[str, int, list[tuple[int, list[Block]]]]`

Text form of a table: caption line and a blank line if there is a caption, then `| a | b |`, `| --- | --- |`, rows. In a cell, whitespace runs become one space, `\` becomes `\\` and `|` becomes `\|`. An empty cell is `|  |`. No header: a header row of empty cells.

- [ ] **Step 1: Write failing tests**

```python
T = Table(["Plan", "Price", "Seats"], [["Basic", "10", ""], ["Team", "", "25"]], "Plans in 2026")

def test_a_table_keeps_empty_cells_and_its_caption():
    assert table_passages(T, 1500) == [
        "Plans in 2026\n\n| Plan | Price | Seats |\n| --- | --- | --- |\n"
        "| Basic | 10 |  |\n| Team |  | 25 |"]

def test_a_long_table_splits_between_rows_and_repeats_its_names():
    rows = [[f"Item {i}", str(i * 3)] for i in range(300)]
    found = table_passages(Table(["Item", "Price"], rows, "Stock"), 1500)
    assert len(found) > 1 and all(len(p) <= 1500 for p in found)
    assert all(p.startswith("Stock\n\n| Item | Price |\n| --- | --- |\n") for p in found)
    body = [line for p in found for line in p.splitlines()[4:]]
    assert body == [f"| {a} | {b} |" for a, b in rows]  # each row once, in order

def test_a_wide_table_splits_between_cells_and_repeats_the_first():
    names = ["Name"] + [f"Measurement {i:02d}" for i in range(30)]
    rows = [["Ward A"] + [f"value number {i:02d} " + "x" * 60 for i in range(30)]]
    found = table_passages(Table(names, rows), 1500)
    assert all(len(p) <= 1500 for p in found)
    for i in range(30):
        [home] = [p for p in found if f"value number {i:02d}" in p]
        assert f"Measurement {i:02d}" in home and "Ward A" in home

def test_one_huge_cell_is_split_and_nothing_is_lost():
    words = [f"w{i}" for i in range(900)]
    found = table_passages(Table(["Clause", "Text"], [["7", " ".join(words)]]), 1500)
    assert all(len(p) <= 1500 and "| Clause | Text |" in p for p in found)
    assert [w for p in found for w in re.findall(r"w\d+", p)] == words

def test_a_cell_cannot_break_out_of_its_row():
    [p] = table_passages(Table(["a"], [["x | y\nz \\"]]), 1500)
    assert p.splitlines()[-1] == r"| x \| y z \\ |"

def test_text_alone_is_split_as_before():
    text = "One sentence here. " * 300
    assert split([(3, [Text(text)])]) == [(3, c) for c in split_text(text, 1500, 200)]

def test_markdown_tables_become_blocks():
    md = "# Plans\n\nIntro.\n\n| Plan | Seats |\n|:--|--:|\n| Team | 25 |\n| Odd \\| one |\n\nAfter."
    assert markdown_blocks(md) == [
        Text("# Plans\n\nIntro."),
        Table(["Plan", "Seats"], [["Team", "25"], ["Odd | one", ""]], "Intro."), Text("After.")]

def test_a_table_in_a_code_fence_is_text():
    md = "```\n| a | b |\n|---|---|\n| 1 | 2 |\n```"
    assert markdown_blocks(md) == [Text(md)]
```
Add to `test_documents.py`: a 120-row `.md` table through `documents.add` has `| Item | Price | Stock |` in every passage.

- [ ] **Step 2: Run** `DATABASE_KEY=test-key uv run pytest tests/rag/test_passages.py -n 0` — expect import errors.
- [ ] **Step 3: Implement.**
  - A caption is the last non-blank line before the table if it is at most 200 characters, else `""`. The line also stays in its `Text`.
  - If caption + names take more than 500 characters, drop the caption first. If a row with the names is still over the limit, group columns after the first into slices that fit, each with column one. Cut column one to 200 characters in slices. Split a single cell that does not fit with `split_text`; names longer than 200 characters are cut with "…" only in repeats.
  - `split`: joins neighbouring `Text` blocks of a page with a blank line, then `split_text`; a table is always its own passage. `markdown_blocks` is used for `.md` only; short rows are filled with `""`, extra cells join the last one.
  - `extract` wraps `.txt` and PDF text in `[Text(...)]` for now. `_clean` runs on every string of every block. `_indexed` in the evaluation wraps its pages in `[Text(page)]`.
- [ ] **Step 4: Run** `DATABASE_KEY=test-key uv run pytest tests/rag tests/test_evaluate_documents.py tests/test_chunking.py` and `make evals` — all pass, and the documents recording is not stale.
- [ ] **Step 5: Commit** `feat(rag): keep Markdown table rows with their column names`

### Task 2: Read PDFs in a separate, limited process

Behaviour stays as today (plain text), so this can ship alone.

**Files:** Create `backend/rag/read_pdf.py`, `tests/rag/test_read_pdf.py`. Modify `backend/rag/document_text.py`, `backend/rag/limits.py`.

**Interfaces:**
- Consumes: `blocks.Text`, `blocks.Table`.
- Produces: `document_text._pdf_pages(data: bytes) -> list[tuple[int, list[Block]]]`; `blocks.to_json(pages) -> str`, `blocks.from_json(text) -> pages`; `limits.layout_enabled() -> bool` (`DOCUMENT_LAYOUT`, default `1`). `python -m backend.rag.read_pdf <max_pages> <max_chars> <layout 0|1>` reads a PDF on stdin and writes `{"pages": ..., "plain": n}` or `{"refused": "encrypted"|"pages"|"long"|"unreadable"}`.

- [ ] **Step 1: Write failing tests**
  - `test_a_reader_that_hangs_is_killed`: with `READ_SECONDS` patched to 1 and the command patched to `[sys.executable, "-c", "import time; time.sleep(60)"]`, `extract("a.pdf", b"%PDF-1.7")` raises `InvalidInput("This PDF could not be read.")` in under 5 s, and no child is left.
  - `test_a_reader_that_crashes_is_a_refusal`: command `[sys.executable, "-c", "import os; os.abort()"]`, same message.
  - `test_output_that_is_not_ours_is_a_refusal`: command prints `not json`, same message.
  - `test_the_reader_gets_no_secrets`: with `DATABASE_KEY`, `GEMINI_API_KEY` and `INTERNAL_SERVICE_TOKEN` set, a command printing its environment's names shows none of them.
  - `test_the_service_loads_no_pdf_parser`: in a fresh interpreter, `import backend.rag.server` leaves `pypdf` and `pypdfium2` out of `sys.modules`; `import backend.rag.read_pdf` leaves out `sqlcipher3`, `google` and `grpc`.
  - `test_no_document_text_in_the_log`: a PDF holding `MARKER-7Q` logs one INFO line with pages, tables, plain pages and ms, and no marker.
  - The existing password, page-limit, broken-file and scanned-file tests must pass unchanged.
- [ ] **Step 2: Run them** — expect failures.
- [ ] **Step 3: Implement.** `subprocess.run` with `input=data`, `capture_output=True`, `timeout=READ_SECONDS` (100), the repository root as `cwd`, and an environment of only `PATH`, `LANG`, `LD_LIBRARY_PATH` if set. The child sets `RLIMIT_AS` to 1 GB and `RLIMIT_CORE` to 0. It reads pages with pypdf as today for now, importing it inside the function. Move the page and length checks into the child; any unexpected failure in the parent is `UNREADABLE` plus a WARNING with the exit code. An encrypted PDF is refused even if it opens with an empty password, as today.
- [ ] **Step 4: Run** `DATABASE_KEY=test-key uv run pytest tests/rag tests/test_layout.py` — pass.
- [ ] **Step 5: Commit** `feat(rag): read PDFs in a process of their own`

### Task 3: Find tables and columns on a page

**Files:** Create `backend/rag/layout.py`, `tests/rag/test_layout_rules.py`, `tests/rag/files/` (PDFs, their HTML sources, `make.sh`). Modify `backend/rag/read_pdf.py`, `pyproject.toml`, `uv.lock`, `tests/rag/pdfs.py`.

**Interfaces:**
- Consumes: Task 1 blocks, Task 2 child.
- Produces: `layout.Word(text, x0, top, x1, bottom)`, `layout.Rule(x0, top, x1, bottom)` (origin at the top left, points); `layout.page_blocks(words: list[Word], rules: list[Rule], width: float) -> list[Block]`; `layout.join_pages(pages) -> pages`; `pdfs.make_page(cells: list[tuple[float, float, str]], rules=(), rotate=0) -> bytes`.

- [ ] **Step 1: Make the fixtures** from HTML with LibreOffice (`soffice --headless --convert-to pdf`), all content made up, each under 60 KB, committed with their sources: `ruled.pdf` (empty cells, wrapped cells), `borderless.pdf` (price list with right-aligned numbers), `long.pdf` (80 rows over 3 pages, header only on the first), `columns.pdf` (two columns of prose under a full-width heading), `mixed.pdf` (prose, table, prose), `prose.pdf` (contents page, numbered list, signature block).
- [ ] **Step 2: Write failing tests**

```python
ROWS = [["Basic", "10", ""], ["Team", "", "25"], ["Pro", "40", "100"]]

@pytest.mark.parametrize("rules", [GRID, ()])          # ruled, then only aligned
@pytest.mark.parametrize("rotate", [0, 90, 180, 270])  # drawn so that it reads upright
def test_a_table_keeps_its_empty_cells(rules, rotate): ...
    # -> [Table(["Plan", "Price", "Seats"], ROWS)]

@pytest.mark.parametrize("order", ["across", "down"])
def test_columns_are_read_one_after_the_other(order): ...
    # "The tenant must pay rent on the first day of every month." comes whole,
    # and before "The landlord repairs the roof and the heating system."
```
  And, on the fixture files:
  - `ruled.pdf`, `borderless.pdf`: the exact `Table`; a wrapped cell is one cell.
  - `long.pdf`: every page's table has the names; 80 rows in all, none twice, no name row among them.
  - `columns.pdf`: the heading first, then the whole left column, then the right; no `Table`.
  - `mixed.pdf`: `[Text, Table, Text]`, the caption is the line above the table.
  - `prose.pdf`: no `Table`; its words in order equal pypdf's.
  - Every fixture: non-space characters of the blocks equal the page's, as a multiset (`join_pages`' repeated names aside).
  - `test_a_page_the_rules_break_on_is_plain_text`: with `page_blocks` patched to raise, then to drop a word, the page's text still arrives and `plain` counts it.
  - `test_a_drawing_with_many_lines_is_quick`: 20,000 random rules and 500 words finish in under 1 s.
- [ ] **Step 3: Run them** — expect failures.
- [ ] **Step 4: Implement `layout.py`.** Constants at the top of the file; start from these values and change one only with a fixture that shows why:
  1. **Lines:** words whose vertical middles are within half a word height.
  2. **Ruled table:** horizontal and vertical rules (a box counts as its four sides; thinner than 2 pt is a line) snapped within 3 pt that form at least 2 × 2 cells. A word belongs to the cell holding its centre. A cell between two missing rules is merged: its text goes in its first cell. Over 2,000 rules on a page: skip this step.
  3. **Gutter:** a vertical strip at least 8 pt wide with no word in 3 or more neighbouring lines.
  4. **Aligned table or page columns:** neighbouring lines with the same gutters are a table if some column after the first has a median of at most 3 words per cell and there are 3 or more columns, or that column is mostly numbers. Else, with 2 or 3 columns, they are page columns: each is read on its own by the same rules, one level deep. Else plain text.
  5. **Wrapped cell in an aligned table:** a line with an empty first cell and closer to the line above than the table's usual row distance joins the row above.
  6. **Names:** the first row, if no cell in it is empty or a number; else `header=[]`.
  7. **`join_pages`:** a table first on its page, right after one last on the page before, with the same number of columns and edges within 5 pt, takes that table's names and caption. Its first row is dropped if it equals the names.
- [ ] **Step 5: Implement in the child.** With layout on, read characters, boxes and path objects with pypdfium2, in displayed coordinates (apply `/Rotate`), closing each page. Check characters as in Global Constraints. After 50 s the remaining pages are read plainly, and 100 s kills the process. Plain reading is pypdf, imported only when needed. Rules inside form objects may be missed: aligned detection still applies.
- [ ] **Step 6: Run** `DATABASE_KEY=test-key uv run pytest tests/rag` — pass. Run the rules over a few real PDFs already on this computer (`/usr/share/doc/**/*.pdf`) and look at every table found: none may be made of prose.
- [ ] **Step 7: Commit** `feat(rag): keep tables and page columns of a PDF`

### Task 4: Measure it

**Files:** Create `scripts/document_table_cases.json`. Modify `scripts/evaluate_documents.py`, `tests/test_evaluate_documents.py`.

**Interfaces (produces):** `evaluate_documents.cell_found(passages: list[str], row: str, column: str, value: str) -> bool`: one passage has a table row whose first cell is `row` and whose cell under `column` is `value` (`""` allowed). Command `tables [--live] [--max-calls N]`.

- [ ] **Step 1: Write failing tests** for `cell_found`: true for Team / Seats / 25 and Team / Price / `""`; false for `Team 25` as text, for 25 under Price, and for a passage without the names.
- [ ] **Step 2: Write 24 cases** over the fixture files: 16 cells (4 of them empty, 4 past the first page of `long.pdf`), 4 sentences from `columns.pdf` that must appear whole, 4 from `prose.pdf`. Each has a question in a user's words.
- [ ] **Step 3: Implement.** Without `--live`: the share of cases found, with `DOCUMENT_LAYOUT=0` and `1`, no API call. With it: also the share whose passage is in the top 5 (about 60 embeddings).
- [ ] **Step 4: Add the no-API part to the tests:** layout on finds 24 of 24.
- [ ] **Step 5: Ask, then run live** `tables --live` and the existing `run --label tables`. **Gate:** 22 of 24 in the top 5, and the existing hit rates and cut-offs do not get worse. If table passages score under `DOCUMENT_MIN_SCORE`, report it before changing a cut-off.
- [ ] **Step 6: Commit** `test(rag): measure questions about tables and columns`

### Task 5: Show a table as a grid

Use the `frontend-design` skill first; the existing tokens and dialog win.

**Files:** Create `frontend/src/passageTable.js`. Modify `PassageDialog.jsx`, `index.css` (beside `.passage-text`), `App.test.jsx`.

**Interfaces (produces):** `passageParts(text: string) -> Array<{text: string} | {header: string[], rows: string[][]}>`.

- [ ] **Step 1: Write failing tests**
  - `passageParts` reads the text form in Task 1 back, `\|` and `\\` included. A line with pipes but no `| --- |` row under it stays text.
  - Opening a table source shows a `table` with `th` Plan, Price, Seats, an empty `td` for Team's price, and the caption as text.
  - A cell `<b>x</b> **y**` shows exactly those characters; the dialog holds no `b` or `strong`.
  - The existing plain-text passage tests pass unchanged.
- [ ] **Step 2: Run** `cd frontend && npx vitest run -t "passage"` — expect failures.
- [ ] **Step 3: Implement.** `.passage-text` becomes a `div` and stays the one focusable, scrolling element. A wide table scrolls sideways inside it. Empty header cells draw no header row.
- [ ] **Step 4: Run** `npm test` and `npm run build` — pass.
- [ ] **Step 5: Commit** `feat(documents): show a table source as a grid`

### Task 6: Answers, limits, documentation and the real app

**Files:** Modify `backend/llm/prompts/agents/documents.txt`, `scripts/agent_cases.json`, `compose.yaml`, `render.yaml`, `README.md`, `CLAUDE.md`.

- [ ] **Step 1: Ask, then run** `evaluate_agents.py run --label tables-before` on the document cases plus two new ones: a cell question ("how many seats does Team include?" → 25), and an empty cell ("what does Team cost?" → the document gives no price, and 25 is not offered as one).
- [ ] **Step 2: Add to the prompt's Rules:** "A passage may hold a table: read a value under its own column name and in its own row. An empty cell means the document gives no value: say so. A long table comes in several passages, so never give a total or a count unless you have read all of it."
- [ ] **Step 3: Run again** as `tables-after`, then `compare`. **Gate:** both new cases pass and none gets worse. Then `offline_evals.py record --stale`.
- [ ] **Step 4: Add `DOCUMENT_LAYOUT`** (`1`) to both deployment files, README and CLAUDE.md. Document there what is read, what is not, and that a document uploaded before keeps its old passages until it is deleted and uploaded again.
- [ ] **Step 5: Check under a small host's limits:** build the image, then read a 50-page dense PDF with `--memory 512m --cpus 0.1`. **Gate:** under 100 s, the child's peak under 80 MB, and the service answers a list request meanwhile. Record the numbers in the spec.
- [ ] **Step 6: Run everything, side by side:** backend tests, `make evals`, frontend tests, the build. Then the CLAUDE.md smoke check in a browser: upload `ruled.pdf`, `long.pdf` and `columns.pdf`, ask about a cell on page 3, open its source narrow and wide, replace a document, and upload a broken PDF.
- [ ] **Step 7: Commit** `feat(documents): answer from tables`. **Ask before pushing.** After the deploy: upload one table PDF on the live site and check its status, its source and the service's memory.

## Going back

Set `DOCUMENT_LAYOUT=0` and restart: new uploads are read plainly. Nothing stored needs changing, since a passage is still text.
