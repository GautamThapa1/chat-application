# Documents Table and Embedding Counts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Commit directly to `main` (standing preference); do not push. Use the `frontend-design` skill before Task 3.

**Goal:** Show the Documents screen as a table with a placeholder while it loads and a spinner while a document is processed, and count the embedding calls each document and each user makes.

**Architecture:** The rag service counts: a column on `documents` for each document's calls, and a second counter in `embed_usage` for calls made to embed questions. Two existing messages gain fields; no new RPC. The browser draws the numbers it is given.

**Tech Stack:** SQLCipher, gRPC, FastAPI, React, existing CSS tokens. No new dependency.

**Spec:** the user's request of 2026-12-22 and its screenshot: a bordered table (Name, Pages, Passages, Size, Added, Status, actions) with grey bars in place of the values while loading.

## Today

- `documents._count_embed` counts indexing calls per user and Pacific day, only to enforce the daily limits (300 a user, 700 in all). No count per document.
- `search._by_meaning` embeds each question and counts nothing.
- The Usage page shows only "Document passages indexed today: N of 700", for all users together.
- The list shows "Loading…" on first load. "Uploaded" and "Indexing 60 of 140" have no moving sign.

## Global Constraints

- One counted call = Gemini answered: a vector, or a refusal (HTTP 400). Quota and network errors are not counted, as today.
- Question embeddings never use up the daily indexing limits: they have their own column.
- Counting must never fail or slow an answer: a failed count is logged by type and the search goes on.
- Usage data is counts only, never titles. `DocumentUsage` stays token-only.
- Never reuse a proto field number. Run `make proto` after each proto change.
- Colours, radii and fonts come from the tokens in `index.css`. Only **Failed** is coloured.
- Reuse the words in use: Upload, Rename, Retry, Delete, Save changes, Cancel, Show more.
- Out of scope: embeddings for notes, memories, the journal and news. The label therefore says "Document embeddings", never "Embedding calls", on the Usage page.

## Review Focus

- A database made before this change: opens, keeps its documents, and shows a sensible count for each.
- A document deleted while a passage is being embedded: the user's count still rises, nothing fails.
- A user who deleted every document but used embeddings in the period: still has their number on the Usage page.
- Gemini down during a question: keywords answer, and no call is counted.
- A 200-character title on a 375 px screen: no sideways scroll of the page.

---

### Task 1: Count the calls in the rag service

**Files:**
- Modify: `backend/rag/documents.py`, `backend/rag/search.py`, `backend/rag/server.py`
- Test: `tests/rag/test_documents.py`, `tests/rag/test_worker.py`, `tests/rag/test_search.py`

**Interfaces:**
- Produces: `documents.embed_calls INTEGER NOT NULL DEFAULT 0`; `embed_usage.questions INTEGER NOT NULL DEFAULT 0`; `"embed_calls"` in `_FIELDS`; `documents.count_question(user_id: int, day: str) -> None`; `documents.usage(day: str, since: str) -> dict` with `users` (each `user_id, documents, chunks, bytes, index_embeds, question_embeds`), `embeds_today`, `questions_today`.

- [ ] **Step 1: Write the failing tests**
  - `test_each_document_counts_its_embedding_calls`: two documents of 3 and 2 passages, one passage refused once and then accepted: counts are 4 and 2.
  - `test_a_quota_error_is_not_counted`: the embedder raises 429: `embed_calls == 0` and `usage(...)["embeds_today"] == 0`.
  - `test_an_old_database_gains_the_counts`: old-schema tables with one document of 3 passages, 2 with vectors, one with `attempts = 1`: after `create_tables`, `embed_calls == 3`; running it again leaves 3.
  - `test_a_question_is_counted_apart_from_indexing`: one search: `questions_today == 1`, `embeds_today` unchanged, and `next_to_embed` still offers the full limit.
  - `test_a_failed_question_embedding_is_not_counted` and `test_a_failed_count_does_not_fail_the_search` (`count_question` patched to raise: passages still returned).
  - `test_usage_covers_the_period_and_users_without_documents`: rows on three days, `since` keeps two; a user with usage and no documents is listed with `documents == 0`.
- [ ] **Step 2: Run them, expect failures**
  Run: `DATABASE_KEY=test-key uv run pytest tests/rag -q -n auto`. Expected: the new tests FAIL, the rest pass.
- [ ] **Step 3: Implement**
  - `create_tables`: after the schema, add each missing column (`PRAGMA table_info`, as in `records/store.py:75`). When `embed_calls` is added, fill it once with the document's passages that have a vector plus the sum of `attempts`.
  - `save_vector` and `fail_chunk` add 1 to the document's `embed_calls` in the transaction that calls `_count_embed`.
  - `search.search` calls `count_question` right after `embed(query)` returned, inside its own `try`.
- [ ] **Step 4: Run again, expect all to pass**
- [ ] **Step 5: Commit** `feat(rag): count embedding calls per document and per question`

### Task 2: Carry the numbers to the browser

**Files:**
- Modify: `backend/proto/rag.proto` (then `make proto`), `backend/rag/server.py`, `backend/orchestrator/documents.py`, `backend/orchestrator/admin.py`
- Test: `tests/rag/test_server.py`, `tests/orchestrator/test_documents_routes.py`, `tests/test_admin_usage.py`

**Interfaces:**
- Consumes: Task 1's `usage` and `_FIELDS`.
- Produces, proto: `Document.embed_calls = 10`; `DocumentUsageRequest.days = 1` (0 means 1); `UserDocuments.index_embeds = 5`, `question_embeds = 6`; `DocumentUsageResponse.questions_today = 5`.
- Produces, JSON: `embed_calls` on each document of `GET /api/documents`; on `GET /api/admin/usage` each user's `document_embeds` (indexing plus questions in the period, `null` if rag gave no answer) and `documents.questions_today`.

- [ ] **Step 1: Write the failing tests**: the list route returns `embed_calls: 4`; the usage route with `days=7` passes 7 to rag and returns `document_embeds: 12` for index 10 and questions 2; with rag down it is `null` and the page still answers 200.
- [ ] **Step 2: Run them, expect failures**
  Run: `DATABASE_KEY=test-key uv run pytest tests/rag/test_server.py tests/orchestrator/test_documents_routes.py tests/test_admin_usage.py -q -n auto`
- [ ] **Step 3: Implement.** The period is `days` Pacific days ending today, as in chat's usage report.
- [ ] **Step 4: Run again, expect all to pass**, and `make proto` leaves `backend/generated/` unchanged.
- [ ] **Step 5: Commit** `feat(usage): report document embedding calls`

### Task 3: The Documents table

**Files:**
- Modify: `frontend/src/components/DocumentsPanel.jsx`, `frontend/src/components/Composer.jsx` (`DocumentLine`), `frontend/src/index.css`
- Test: `frontend/src/App.test.jsx` (`documentRow` gains `embed_calls: 30`)

**Interfaces:**
- Consumes: `size_bytes`, `chunks`, `embed_calls` from Task 2.
- Produces: `isWorking(doc) -> boolean` in `documentsStore.js`: true for `uploading`, `uploaded` and `indexing`.

Layout, wide (one bordered box, a line between rows, numbers right-aligned):

```text
Name                     Pages  Passages    Size       Added  Embedding calls  Status
Lease.pdf                   12        30  240 KB  Tue 22 Dec               30  Ready                 [trash]
Employee handbook.pdf       48       140  1.2 MB  Tue 22 Dec               60  (o) Indexing 60 of 140 [trash]
```

Under 720 px only Name, Status and the trash button stay as columns; under the name one line reads `12 pages, 30 embedding calls`.

- [ ] **Step 1: Write the failing tests**
  - While the first load is held: the header row and 3 placeholder rows show, "Loading documents" is there for screen readers, and "No documents yet" is not.
  - A later quiet reload shows no placeholders.
  - A row shows `12`, `30`, `240 KB`, the day, `30` and `Ready`; a text file shows a dash for pages.
  - `uploading`, `uploaded` and `indexing` have a `.spinner`; `ready`, `no_text` and `failed` have none.
  - The spinner also shows in the chat's document line.
  - Existing tests for opening a row, Rename, Retry, Delete, search, Show more and a dropped file pass on the table.
- [ ] **Step 2: Run them, expect failures**
  Run: `cd frontend && npx vitest run -t document`
- [ ] **Step 3: Implement** a real `<table>` with `<th scope="col">`; the name is the button that opens a row, and its body is a second `<tr>` spanning all columns. The placeholders are bars of `--surface-2` with the existing `pulse` animation, still under `prefers-reduced-motion`. An empty list keeps today's empty box, with no table.
- [ ] **Step 4: Run again, expect all to pass**, then `npm run build`.
- [ ] **Step 5: Screenshot** loading, every status, open row, rename and empty; 1280 and 375 px, light and dark. Look at each. Expected: no sideways page scroll, statuses line up.
- [ ] **Step 6: Commit** `feat(documents): show documents as a table with loading states`

### Task 4: The Usage page

**Files:**
- Modify: `frontend/src/components/AdminPanel.jsx`, `CLAUDE.md`, `README.md`
- Test: `frontend/src/App.test.jsx`

**Interfaces:**
- Consumes: `document_embeds`, `documents.embeds_today`, `documents.embeds_limit`, `documents.questions_today` from Task 2.

- [ ] **Step 1: Write the failing tests**: a "Document embeddings" column after "Documents" shows `12`, or a dash for `null`; the summary reads `Document embeddings today: 42 of 700 for indexing, 5 for questions`; with documents off neither shows.
- [ ] **Step 2: Run them, expect failures**, implement, run again, expect a pass.
- [ ] **Step 3: Update the docs.** `CLAUDE.md` says "Embedding calls are not counted": change it to say that document embeddings are, and the others are not.
- [ ] **Step 4: Run everything**: `DATABASE_KEY=test-key make test`, `make evals`, all frontend tests, the build. Expected: all pass.
- [ ] **Step 5: Commit** `feat(usage): show document embeddings per user`, rebuild the local stack and check the screens in it.
