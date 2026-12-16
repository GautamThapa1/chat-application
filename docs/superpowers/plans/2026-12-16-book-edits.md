# Book edits Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Books can be edited from the sidebar and from a chat card, with versioned edit and delete, like journal entries and tracker records.

**Architecture:** Records gains `books.update` and a versioned `books.delete`, with a field-hash version like `trackers.version_of`, served as `UpdateBook` / `DeleteBook`. The web app adds `PUT /api/books/{id}` and a `version` on list and delete. The book card's Save takes `book_edits`, normalised by records before `CreateBook`. The browser marks books `versioned` and reuses the journal/tracker edit flow.

**Tech Stack:** Python 3.12, gRPC (`make proto`), FastAPI, SQLCipher; React + Vitest.

**Spec:** `docs/superpowers/specs/2026-12-16-book-edits-design.md`

## Global Constraints

- Every book route and RPC still refuses while books are off: `FAILED_PRECONDITION` "Books are turned off." (HTTP 409).
- Stale version → `store.StaleVersion` with `books.STALE_BOOK = "This book changed since you opened it. The list now shows the latest version."` (HTTP 409).
- Missing book → `store.NotFound("Book not found.")` (HTTP 404). An edit equal to what is stored succeeds (safe retry).
- Updates use `books.validate(fields, timezone)`: title 1–`MAX_TITLE_CHARS`, author ≤ `MAX_AUTHOR_CHARS`, no future date, rating 0–5.
- Never reuse proto field numbers. No schema change.
- Button words: Edit, Save changes, Cancel (sidebar); Edit on the card, then Save / Dismiss as now.
- Before finishing: backend tests, frontend tests and the build (CLAUDE.md).

## Review Focus

- Rating "none" (0) survives an edit round trip, both ways (tested in Task 1 and Task 4).
- A future date typed in the sidebar shows the server's message in the editor, which stays open (400 → `editError`; Task 4).
- Books switched off while the editor is open: 409, the list reloads and Books hides (existing 409 path; Task 2 checks the code).
- A card edit with extra spaces in the title is normalised and saved, not refused as "not normalised" (Task 3).
- A delete from a list loaded before an edit in another tab is refused as stale (Task 1).

---

### Task 1: Records: versioned book update and delete

**Files:**
- Modify: `backend/proto/records.proto`, then `make proto`
- Modify: `backend/records/books.py`, `backend/records/server.py`
- Test: `tests/records/test_books.py`

**Interfaces:**
- Produces: proto `Book.version = 5`; `DeleteBookRequest.version = 3`; `message UpdateBookRequest { int64 id = 1; BookFields fields = 2; string version = 3; string key = 4; }`; `rpc UpdateBook(UpdateBookRequest) returns (Book)`.
- Produces: `books.version_of(book: dict) -> str` (sha256 of sorted JSON of title, author, finished_on, rating); `books._book` adds `"version"`; `books.update(user_id, book_id, fields, version, key, timezone=None) -> dict`; `books.delete(user_id, book_id, version, key) -> dict`.

- [ ] **Step 1: Write the failing tests**

```python
def test_update_book_checks_the_version(records_db, on):
    book = books.create(7, DUNE, "k1")
    edited = books.update(7, book["id"], {**DUNE, "rating": 5}, book["version"], "k2")
    assert edited["rating"] == 5 and edited["version"] != book["version"]
    assert books.update(7, book["id"], {**DUNE, "rating": 5}, book["version"], "k3") == edited
    with pytest.raises(store.StaleVersion):
        books.update(7, book["id"], {**DUNE, "rating": 0}, book["version"], "k4")
    back = books.update(7, book["id"], {**DUNE, "rating": 0}, edited["version"], "k5")
    assert back["rating"] == 0
    with pytest.raises(store.NotFound):
        books.update(8, book["id"], DUNE, back["version"], "k6")  # another user's

def test_update_book_refuses_a_future_date(records_db, on):
    book = books.create(7, DUNE, "k1")
    with pytest.raises(store.InvalidInput):
        books.update(7, book["id"], {**DUNE, "finished_on": "2999-01-01"}, book["version"],
                     "k2", "UTC")

def test_delete_book_checks_the_version(records_db, on):
    book = books.create(7, DUNE, "k1")
    edited = books.update(7, book["id"], {**DUNE, "title": "Dune Messiah"}, book["version"], "k2")
    with pytest.raises(store.StaleVersion):
        books.delete(7, book["id"], book["version"], "k3")
    assert books.delete(7, book["id"], edited["version"], "k4") == {"deleted": book["id"]}
```

Also: add `UpdateBook` to the RPC list in `test_books_refused_when_switched_off`, and update the existing `test_delete_book` to pass a version.

- [ ] **Step 2: Run to verify they fail**

Run: `DATABASE_KEY=test-key uv run pytest tests/records/test_books.py -v`
Expected: FAIL (`version` key missing, `update` undefined).

- [ ] **Step 3: Implement**

Proto changes as in Interfaces, then `make proto`. In `books.py`: `_on()` first in `update` and `delete`. `update` mirrors `trackers.update`: read the row by id and user, 404 if none, return as is if the fields already equal the clean ones, `StaleVersion(STALE_BOOK)` if the version differs, else `UPDATE`. `delete` reads the row first and compares versions. In `server.py`: `UpdateBook` handler, `DeleteBook` passes `request.version`, `_book` sets `version`.

- [ ] **Step 4: Run to verify they pass**

Run: `DATABASE_KEY=test-key uv run pytest tests/records -q`
Expected: PASS.

- [ ] **Step 5: Commit** `feat(records): books can be updated, with versioned edits and deletes`

### Task 2: Web app: book edit and delete routes

**Files:**
- Modify: `backend/orchestrator/books.py`
- Test: `tests/orchestrator/test_books_routes.py`

**Interfaces:**
- Consumes: Task 1's `UpdateBook`, `Book.version`, `DeleteBookRequest.version`.
- Produces: `GET /api/books` rows gain `"version"`; `PUT /api/books/{id}` with body `{"fields": {title, author, finished_on, rating}, "version"}` answers the saved book (the same shape as a list row); `DELETE /api/books/{id}?version=` (required, 1–200 chars).

- [ ] **Step 1: Write the failing tests**

```python
def test_edit_book_sends_the_version():
    api, stub = client()
    body = {"fields": {"title": "Dune", "author": "", "finished_on": "2026-12-10",
                       "rating": 0}, "version": "v1"}
    assert api.put("/api/books/4", json=body).json()["title"] == "Dune"
    request = stub.UpdateBook.await_args.args[0]
    assert (request.id, request.version, request.fields.rating) == (4, "v1", 0)
    assert request.key.startswith("sidebar:")

def test_stale_book_edit_is_409():
    api, stub = client()
    stub.UpdateBook.side_effect = rpc_error(grpc.StatusCode.FAILED_PRECONDITION, "changed")
    body = {"fields": {"title": "Dune", "author": "", "finished_on": "2026-12-10",
                       "rating": 0}, "version": "v1"}
    assert api.put("/api/books/4", json=body).status_code == 409

def test_delete_book_needs_a_version():
    api, stub = client()
    assert api.delete("/api/books/4").status_code == 422
    assert api.delete("/api/books/4?version=v1").json() == {"deleted": 4}
    assert stub.DeleteBook.await_args.args[0].version == "v1"
```

`rpc_error` is the helper the other orchestrator route tests use for a fake `AioRpcError` (reuse it; add one to this file if none is shared). Update `test_delete_book` and the listing test to the new shape (version `""` on `BOOK`).

- [ ] **Step 2: Run to verify they fail**

Run: `DATABASE_KEY=test-key uv run pytest tests/orchestrator/test_books_routes.py -v` → FAIL.

- [ ] **Step 3: Implement**

Pydantic `BookFields` (title 1–200, author ≤ 200, finished_on exactly 10 chars, rating 0–5) and `BookEdit {fields, version}`, matching `trackers.py`'s `RecordEdit`. Errors map through `records.call` as for journal and trackers (`FAILED_PRECONDITION` → 409).

- [ ] **Step 4: Run to verify they pass** (same command) → PASS.

- [ ] **Step 5: Commit** `feat(orchestrator): edit and delete books with their version`

### Task 3: Book cards take edits on Save

**Files:**
- Modify: `backend/orchestrator/record_proposals.py`, `backend/orchestrator/record_logic.py`
- Test: the module that already tests book card answers (find with `grep -rln "book" tests/orchestrator/test_record_proposals.py tests/orchestrator/test_proposals*.py`)

**Interfaces:**
- Consumes: `records_client.client().normalize(user_id, "book", "create", fields, "")`.
- Produces: `Answer.book_edits: books.BookFields | None` (Task 2's model); `_apply_book` uses `normalize(edits)` when edits are given, else `proposal["fields"]`; the result carries the saved fields.

- [ ] **Step 1: Write the failing test**

`test_book_card_saves_the_edited_fields`: a pending book proposal answered with `{"decision": "save", "book_edits": {"title": "  Dune  Messiah ", "author": "Frank Herbert", "finished_on": "2026-12-10", "rating": 3}}` creates a book titled `"Dune Messiah"` with rating 3 (read it back from records), and answers 200 with status `saved`.

- [ ] **Step 2: Run to verify it fails** → FAIL (edits ignored: title is still "Dune").

- [ ] **Step 3: Implement** as in Interfaces. A Normalize `INVALID_ARGUMENT` surfaces as `InvalidInput` (400 with the message); books-off stays the refused path.

- [ ] **Step 4: Run to verify it passes** → PASS.

- [ ] **Step 5: Commit** `feat(orchestrator): a book card's Save takes the user's edits`

### Task 4: Browser: Edit in the sidebar and on the card

**Files:**
- Modify: `frontend/src/chatStore.js`, `frontend/src/components/BookCard.jsx`, `frontend/src/components/library/BooksList.jsx`
- Test: `frontend/src/App.test.jsx` (Books section); fake API gains `PUT|DELETE /api/books/:id`, recorded in `db.bookWrites`, answering `{id, ...fields, version: version + "+1"}` or `db.bookWriteError`.

**Interfaces:**
- Consumes: Task 2's routes, Task 3's `book_edits`.
- Produces: `LIBRARY.books.versioned = true`; `BookEditor({form, setForm})`, `bookFormOf(book)`, `bookFieldsOf(form)` exported from `BookCard.jsx` (inputs `name=title|author|finished_on|rating`; rating is a select of "No rating" (0) and 1–5); `answerBookDraft(chat, draft, confirm, edits)` sends `book_edits`.

- [ ] **Step 1: Write the failing tests**

```js
test("editing a book from the sidebar", async () => {
  // open Books, open the row, Edit, change the title, set rating to "No rating", Save changes
  // → PUT /api/books/4 body { fields: { title: "Dune Messiah", author: "Frank Herbert",
  //   finished_on: "2026-12-10", rating: 0 }, version: "v4" }; the editor closes;
  //   the row shows "Dune Messiah"
});
test("a refused book edit keeps the editor open with the reason", async () => {
  // bookWriteError = [{ detail: "A book's date cannot be in the future." }, 400]
  // → .pending-error / edit error text shown, input[name=title] still present
});
test("deleting a book sends its version", async () => {
  // DELETE /api/books/4?version=v4 after the confirm dialog
});
test("a book card can be edited before saving", async () => {
  // Edit on .book-card, change title, Save → bookSent[0].body ==
  //   { decision: "save", book_edits: { title: "Dune Messiah", author: "Frank Herbert",
  //     finished_on: "2026-12-10", rating: 4 } }
});
```

Sample books in these tests carry `version: "v4"`.

- [ ] **Step 2: Run to verify they fail**

Run: `cd frontend && npx vitest run -t "book"` → FAIL.

- [ ] **Step 3: Implement**

`BooksList` copies `JournalList`'s `Editing` + `ItemActions` pattern. `BookCard` copies `TrackerCard`'s Edit flow (form state, Edit as a quiet button, Save sends edits). Rating input: a select with values 0–5, labelled "Rating".

- [ ] **Step 4: Run all frontend tests and the build**

Run: `cd frontend && npm test && npm run build` → all pass, build ok.

- [ ] **Step 5: Docs and full check**

CLAUDE.md: Books bullet (card has Edit; sidebar edits and deletes are versioned) and the Sidebar library bullet (books join journal and trackers in the versioned list). Run `DATABASE_KEY=test-key make test` → all pass.

- [ ] **Step 6: Commit** `feat(frontend): edit books from the sidebar and the card`
