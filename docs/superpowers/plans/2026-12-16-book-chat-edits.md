# Book chat edits Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Change and delete books from the chat through cards, and make no duplicate book card on Regenerate.

**Architecture:** New book tools only make record proposals (like trackers); the web app applies them with the versioned UpdateBook/DeleteBook RPCs; records gains GetBook for the card's "Was" values and the tools.

**Tech Stack:** Python 3.12, gRPC, FastAPI, LangGraph/Gemini, React/Vite, pytest, vitest.

**Spec:** docs/superpowers/specs/2026-12-16-book-chat-edits-design.md

## Global Constraints

- The model never writes a book: `update_book` and `delete_book` only make proposals.
- Status labels: "📚 Book change ready", "🗑️ Delete card ready", "Already saved".
- Card words: "Change book", "Delete book"; Apply / Keep as is; Delete book / Keep; done "Book updated", "Book deleted".
- Stale or missing on save: `RECORD_CHANGED` ("This record changed after the card was made. Ask again."); off: "Books are turned off.".
- Never reuse proto field numbers; run `make proto`.

## Review Focus

- A book deleted from the sidebar while its edit card is pending: Apply is refused with RECORD_CHANGED, the card stays.
- Books switched off while an edit or delete card is pending: "Books are turned off.", not RECORD_CHANGED.
- `update_book` with nothing new: an error for the model, no card.
- Regenerate of a reply with an unsaved (dismissed) book: still re-offered.
- `update_book`/`delete_book` with an id not listed this turn: refused by `_unseen_id`.

---

### Task 1: GetBook in records, client and port

**Files:** `backend/proto/records.proto`, `backend/records/books.py`, `backend/records/server.py`, `backend/orchestrator/records_client.py`, `backend/llm/ports.py`, `backend/orchestrator/llm_ports.py`; tests `tests/records/test_books.py`.

**Produces:** `books.get(user_id, book_id) -> dict` (NotFound if missing, TurnedOff if off); RPC `GetBook(GetBookRequest{int64 id=1}) returns (Book)`; `RecordsClient.book_get(user_id, id) -> dict | None`, `book_update(user_id, id, fields, version, key) -> dict`; client `_book` adds `version`; port `book_get`.

- [ ] Test `test_get_book_over_rpc` (own book returned with version; another user's → NOT_FOUND) and `GetBook` added to the switched-off test; watch fail.
- [ ] Implement; `make proto`; tests pass; commit `feat(records): GetBook returns one book with its version`.

### Task 2: Book tools, saving edit and delete cards, Regenerate check

**Files:** `backend/llm/gemini_chat.py`, `backend/llm/book_tools.py`, `backend/llm/tools/books.py`, `backend/llm/graph/supervisor.py`, `backend/orchestrator/record_logic.py`, `backend/orchestrator/record_proposals.py`; tests `tests/chat/test_books_agent.py`.

**Consumes:** Task 1's `book_get`, `book_update`, `book_delete`.

- [ ] Tests: `list_books` gives ids; `update_book` makes an edit card with the changes and base_version, nothing-new is an error; `delete_book` makes a delete card; an unlisted id is refused; saving an edit card updates the book, a stale one is refused with RECORD_CHANGED, books off says "Books are turned off."; saving a delete card deletes; the card list gives `record_id` and `before` for an edit; a regenerated `propose_book_record` of a book saved from this chat returns "Already saved" and makes no card, while a new message still drafts it; watch fail.
- [ ] Implement; tests pass; commit `feat(books): change and delete books from the chat through cards`.

### Task 3: Card UI

**Files:** `frontend/src/components/BookCard.jsx`, `frontend/src/chatStore.js`, `frontend/src/App.test.jsx`.

- [ ] Tests: an edit card shows old values struck out with Apply / Keep as is and becomes "Book updated"; a delete card has a red "Delete book" and Keep, no Edit, and becomes "Book deleted"; `update_book`/`delete_book` results reload Books; watch fail.
- [ ] Implement (`WRITE_TOOLS`, `SECTION_FOR_TOOL`, card); `npm test`, `npm run build`; commit `feat(frontend): book edit and delete cards`.

### Task 4: Prompts, router, evaluations, docs

**Files:** `backend/llm/prompts/agents/books.txt`, `BOOK_ROUTER_LINES` in `supervisor.py`, `scripts/routing_cases.json`, `CLAUDE.md`.

- [ ] Run the routing (`--core --repeats 2`) and agent (`--core --repeats 1`) evaluations before the prompt change, with a records service with books on.
- [ ] Update the prompts and add routing cases `books-change` / `books-delete` (core); run both evaluations again and compare.
- [ ] Update CLAUDE.md (Books bullet, sidebar paragraph); full backend suite; commit `feat(books): the books agent changes and deletes through cards`.
