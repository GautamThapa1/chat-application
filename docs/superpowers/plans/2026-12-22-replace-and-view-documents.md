# Replace and View Documents Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Commit directly to `main` (standing preference); do not push. Use the `frontend-design` skill before Tasks 2 and 4.

**Goal:** Let a user open an uploaded PDF inside Luma, at the page a source points to, and replace a document with a newer version while the old one keeps answering.

**Architecture:** rag keeps each PDF in a second encrypted file, `rag-files.db`, with its own backup, so indexing does not upload every PDF again each minute. The browser fetches the bytes and draws them with pdf.js; the server never shows a PDF inline. A replacement is a hidden `documents` row that takes the old one's place, in one transaction, once it is ready.

**Tech Stack:** SQLCipher, gRPC, FastAPI, React. One new dependency: `pdfjs-dist` 6.5.x (Apache-2.0), loaded only when a PDF is opened.

**Spec:** the user's requests of 2026-12-22: a Replace button (old version answers until the new one is Ready; unchanged passages keep their embeddings; old source links say the document was replaced) and viewing the PDF, which Luma cannot do today.

## Today

- The file is read once for its text and dropped, so there is nothing to show.
- `backend/db_backup.py` uploads the whole database file after any change, checked every 60 s. Indexing changes `rag.db` on every pass.
- A source is `#doc-<document id>-<passage no>`. Ids are never reused.
- Uploading a changed file makes a second document; both then answer.

## Decisions

| Question | Choice | Why |
|---|---|---|
| Which files are kept? | PDFs only | Text and Markdown files are already readable as passages |
| Where? | `rag-files.db`, keyed by the random `document_key` | Uploaded to S3 only when a file is added or removed |
| How much? | 25 MB a user, 100 MB in all | Every added file uploads the whole of `rag-files.db` again |
| No room left? | The document is still added and searchable, without View | Answering matters more than viewing |
| Documents uploaded before this? | No View. Uploading the same PDF again adds its file, with no new embedding | The file was never kept |
| Title after Replace? | Kept | The user may have renamed it, and the router matches on it |
| New version's id? | A new one | An old source can then never open the wrong text |
| How is a PDF drawn? | pdf.js on a canvas, no links, forms or scripts from the file | Works on phones; keeps the rule that no PDF is shown inline from our origin |

Out of scope: editing a document, keeping old versions, highlighting the passage on the page, selecting text in the viewer, attachments in chat.

## Global Constraints

- Every query on both databases is scoped by `user_id`; another user's document is `NOT_FOUND`.
- Never log titles, text or file names. Never reuse a proto field number. Run `make proto` after each proto change.
- No prompt changes, so the recorded evaluations stay valid. No step needs a live Gemini call.
- `rag-files.db` uses `sqlcipher.connect` and the same `DATABASE_KEY`.
- A missing or unreadable `rag-files.db` only removes View; search and answers go on.
- Words: **View**, **Replace**, **Retry**, **Keep current version**, **Download**, **Close**. Colours and radii come from the tokens in `index.css`.

## Review Focus

- The new file is a scan, too long, encrypted or too large: refused with the reason, and the old version is untouched.
- The day's embedding limit runs out halfway: the old version keeps answering until the next day.
- The old version is deleted, or replaced again, while a replacement is waiting: no hidden row, vector or file is left.
- A restart, or a restore of the two databases from different minutes: no crash; View is missing where the file is.
- A 50-page PDF on a phone: only the pages near the screen are drawn, so memory stays bounded.

---

### Task 1: Keep the PDF

**Files:** Create `backend/rag/files.py`, `tests/rag/test_files.py`. Modify `backend/rag/{documents,server,main,limits}.py`, `backend/proto/rag.proto`, `backend/orchestrator/documents.py`, `compose.yaml`, `render.yaml`, `deploy/start.sh`.

**Interfaces (produces):**
- Table `files(document_key TEXT PRIMARY KEY, user_id INTEGER, size_bytes INTEGER, data BLOB)`.
- `files.keep(user_id, document_key, data) -> bool` (False: no room), `files.read(user_id, document_key) -> bytes | None`, `files.forget(document_key)`, `files.kept(keys) -> set[str]`, `files.purge(known_keys) -> int`.
- `limits.user_file_bytes()` = `DOCUMENT_FILES_USER_BYTES` (25,000,000); `limits.total_file_bytes()` = `DOCUMENT_FILES_TOTAL_BYTES` (100,000,000). Path: `RAG_FILES_DB_PATH` (`rag-files.db`; `/data/rag-files.db` in Compose and Render).
- `Document.has_file = 11`, `Passage.has_file = 6`; `rpc GetDocumentFile(DocumentRef) returns (DocumentFile)` with `DocumentFile {bytes data = 1; string title = 2;}`.
- `GET /api/documents/{id}/file`: `application/pdf`, `Content-Disposition: attachment; filename="document-<id>.pdf"`, `Content-Security-Policy: sandbox`, `X-Content-Type-Options: nosniff`, `Cache-Control: private, no-store`. 404 `This document's file was not kept.`

- [ ] **Step 1: Failing tests**, one for each: a PDF comes back byte for byte; a `.txt` file is not kept; another user gets `NOT_FOUND`; past either limit `add` still returns the document with `has_file` false; adding the same PDF again fills in a missing file and makes no second document; deleting a document deletes its file; `purge` removes only files with no document; with `files.read` raising, search and list still answer; the route sends exactly the headers above; no log line holds a marker title.
- [ ] **Step 2:** Run `DATABASE_KEY=test-key uv run pytest tests/rag/test_files.py tests/orchestrator/test_documents_routes.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement.** Save the document first, then its file. `main.py` purges once at start and gives `rag-files.db` a second `DatabaseBackup` (`rag-files.db`, `rag-files-owner.json`), restored before the server starts and stopped like the first.
- [ ] **Step 4:** Same command, plus `tests/rag tests/test_layout.py`. Expected: all pass. `make proto` changes nothing more.
- [ ] **Step 5:** Commit `feat(rag): keep uploaded PDFs so they can be viewed`.

### Task 2: View the PDF

**Files:** Create `frontend/src/components/PdfViewer.jsx`, `frontend/src/pdf.js`. Modify `documentsStore.js`, `chatStore.js` (a fetch that returns bytes), `DocumentsPanel.jsx`, `PassageDialog.jsx`, `App.jsx`, `index.css`, `package.json`, `vite.config.js`, `App.test.jsx`.

**Interfaces:**
- Consumes: `has_file` and `/file` from Task 1.
- Produces: `state.documents.viewer = {id, title, page, loading, error, data} | null`; actions `viewDocument(id, page = 1)`, `closeViewer()`. `pdf.js` exports `openPdf(bytes) -> Promise<{pages, draw(pageNo, canvas, width), close()}>` and is the only file that imports `pdfjs-dist`.

- [ ] **Step 1: Failing tests** (`openPdf` mocked): an open row shows **View** only with `has_file`; the passage window shows **Open page 5** for a source on page 5 and the viewer starts there; Escape and **Close** return focus to the button that opened it; a 404 shows its message; an unreadable PDF shows `This PDF could not be shown. Download it instead.`; closing while it loads shows nothing later; signing out clears the bytes; at most the visible page and one on each side are drawn.
- [ ] **Step 2:** Run `cd frontend && npx vitest run -t "view"`. Expected: fail.
- [ ] **Step 3: Implement.** A full-screen dialog: title, `Page 3 of 8` with previous and next, zoom, **Download**, **Close**. Import pdf.js with `import()`. Serve its worker, `cmaps`, `standard_fonts` and `wasm` from our own `dist`, never a CDN. Turn off eval and XFA, and draw no annotation layer. Check the option names in the installed version's type files.
- [ ] **Step 4:** All frontend tests and the build pass. The main bundle grows by less than 10 KB.
- [ ] **Step 5:** Screenshot the viewer in Chromium, wide, phone width and dark, with `docs/rag-test/juniper-house-handbook.pdf`; it uses a font that is not embedded, so it also checks `standard_fonts`.
- [ ] **Step 6:** Commit `feat(documents): view a PDF, from the list or from a source`.

### Task 3: Replace, in rag

**Files:** Modify `backend/rag/{documents,server,worker,index}.py`, `backend/proto/rag.proto`, `backend/orchestrator/documents.py`. Test: `tests/rag/test_replace.py`, `tests/orchestrator/test_documents_routes.py`.

**Interfaces (produces):**
- Column `documents.replaces INTEGER` (NULL: a normal document); table `replaced_documents(old_id INTEGER PRIMARY KEY, user_id INTEGER, new_id INTEGER)`.
- `documents.replace(user_id, document_id, filename, data) -> dict`: the document to show.
- `documents.mark_indexed(chunk_ids) -> tuple[int, list[str]]`: how many still exist, and the keys of documents just replaced, whose points the worker deletes.
- `rpc ReplaceDocument(ReplaceDocumentRequest {int64 document_id = 1; string filename = 2; bytes data = 3;}) returns (Document)`; `Document.replacement = 12` of type `Replacement {int64 id = 1; string status = 2; int32 chunks = 3; int32 chunks_done = 4;}`.
- `PUT /api/documents/{id}/file`: checks and limits as for an upload, sharing its 20 per 15 minutes. The existing retry and delete routes also take a replacement's id.

**Rules:**
1. The hidden row takes the old title. A new passage with exactly the text of an old one copies its vector and model, so it needs no embedding.
2. When its last passage is indexed, one transaction deletes the old row, clears `replaces` and writes `replaced_documents`. If the old document is not `ready`, this happens at once.
3. Hidden rows are left out of the list, count, titles, pending count and vector search; they do not count towards 50 documents. The passage limits count the new version instead of the old.
4. A second Replace drops the waiting one first. Deleting the old document deletes its replacement.
5. The same file as now: `This is the same file.` A file the user has as another document: `You already have this file in another document.` No text in it: `No text was found in this file, so the current version was kept.`
6. A passage or file of a replaced id: `NOT_FOUND`, `This document was replaced by a newer version.`

- [ ] **Step 1: Failing tests**, one for each rule and each line of Review Focus about replacing, and: the old text is found while the new one indexes and only the new text after; changing one page of eight embeds only that page's passages (count the fake's calls); no search result ever mixes the two; a database made before this change opens; both `StoredIndex` and in-memory Qdrant end with only the new points; another user's id is `NOT_FOUND`.
- [ ] **Step 2:** Run `DATABASE_KEY=test-key uv run pytest tests/rag/test_replace.py -q`. Expected: fail.
- [ ] **Step 3: Implement**, then `make proto`.
- [ ] **Step 4:** `tests/rag`, the route tests and `tests/test_documents_tool.py` pass.
- [ ] **Step 5:** Commit `feat(rag): replace a document without losing the old one first`.

### Task 4: The Replace button

**Files:** Modify `documentsStore.js`, `DocumentsPanel.jsx`, `index.css`, `App.test.jsx`.

**Interfaces:** consumes `replacement` and `PUT …/file`. Produces `replaceDocument(id, file)` and `keepCurrent(id)`.

- [ ] **Step 1: Failing tests:** **Replace** sits beside **Rename** and opens a file picker; while it works the row says `Updating 3 of 12` with the spinner and the list keeps polling; when it is done the row shows the new pages and day and stays open under its new id; a refused file shows the reason and the row is unchanged; a failed update says `The new version could not be indexed. The current one is still used.` with **Retry** and **Keep current version**; an old source shows `This document was replaced by a newer version.`, not "deleted".
- [ ] **Step 2:** Run `cd frontend && npx vitest run -t "replace"`. Expected: fail.
- [ ] **Step 3: Implement.** The row's buttons read View, Replace, Rename.
- [ ] **Step 4:** All frontend tests and the build pass. Screenshot updating, failed and done, wide and narrow.
- [ ] **Step 5:** Commit `feat(documents): replace a document from its row`.

### Task 5: Docs and the whole path

- [ ] **Step 1:** `README.md` and `CLAUDE.md`: the PDF is now kept (three places say it is not, counting the comment in `rag.proto`), the two limits, `rag-files.db`, the viewer rule, how Replace works. The note under the documents list gains: `Luma keeps a copy of each PDF so you can open it.` Update the poster and `architecture-full.md` (a fifth database file).
- [ ] **Step 2:** `DATABASE_KEY=test-key make test`, `make evals`, all frontend tests, the build.
- [ ] **Step 3:** Run Render's start script in a throwaway container with 512 MB, no network and a fake key. Fill `rag-files.db` to 100 MB, open a 4 MB PDF, and record the memory used at the peak. Expected: under 450 MB. If not, lower the total limit and say so.
- [ ] **Step 4:** Rebuild the local stack. Check health and that `rag.db` kept its documents.
- [ ] **Step 5:** Commit `docs(documents): describe viewing and replacing`.

## Before going live

- Look at the S3 bucket's lifecycle rule. If it keeps every version, each added PDF stores up to 100 MB more; set it to keep only the last one.
- Not testable here: a 4 MB file through Vercel in either direction, and memory on Render.
