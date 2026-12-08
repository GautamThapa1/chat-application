# Sidebar Library Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the user browse their notes, tasks, journal, tracker records and memories from the left sidebar, beside the chat list.

**Architecture:** (See the Amendment for journal and tracker writes.) Three new list RPCs (`ListNotes`, `ListJournalEntries`, `ListTrackerRecords`) wrap service functions that already exist (or one small new journal query). New orchestrator routes `GET /api/notes`, `/api/tasks`, `/api/journal`, `/api/trackers` and task write routes expose them over HTTP. In the frontend, a section switcher at the top of `Sidebar.jsx` swaps the chat list for one of five library lists. All state and fetching lives in `chatStore.js` (`state.library`); components in `frontend/src/components/library/` only render it.

**Tech Stack:** Python 3.12, grpc.aio, FastAPI, SQLCipher; React 19, Vite, Vitest + Testing Library; playwright-core (already in `frontend/node_modules`) with the cached Chromium at `~/.cache/ms-playwright/chromium-1228/chrome-linux64/chrome` for screenshots.

**Spec:** the scope agreed in chat on 2026-12-08, restated here:

| Section | Actions |
|---|---|
| Notes | read, delete |
| Memories | read, delete |
| Tasks | read, mark done, delete |
| Journal | read, edit, delete |
| Trackers | read, edit, delete, plus this month's totals per unit |

No create from the sidebar, and no edit for notes, memories or tasks in this version.

## Amendment (2026-12-08, user): journal and tracker edit and delete

The user asked for edit and delete on journal entries and tracker records. The CLAUDE.md rule "changed only by a confirmed card" exists so the **model** cannot change them without the user. A sidebar edit is the user acting over an authenticated HTTP route the model cannot reach, the same trust as confirming a card. So it is allowed, and CLAUDE.md is reworded in Task 6.

Concurrency and retries: each listed item carries an opaque `version` (`journal.entry_version(entry)` or `trackers._version(record)`). Edit and delete send it back.
- **Edit:** if the stored item no longer matches `version`, the change is refused with `InvalidInput("This entry changed since you opened it. Reload and try again.")` (the tracker message says "record"). A retried edit whose stored fields already equal the requested fields succeeds, so no separate idempotency key is needed.
- **Delete:** with a stale version, it is refused with the same message. If the item is missing, the result is `NOT_FOUND` (404), which the browser treats as already deleted.

Additions to Task 1 (service, tests in `backend/service/test_library_rpcs.py`):
- `journal.update_entry_checked(user_id, entry_id, fields: dict, version: str) -> dict | None` uses the existing `update_in_transaction` and `_refuse_future`, and returns the new entry or None if missing. `journal.delete_entry_checked(user_id, entry_id, version) -> bool` uses `_delete`.
- `trackers.update_record(user_id, record_id, fields: dict, version: str) -> dict | None` and `trackers.delete_record(user_id, record_id, version) -> bool`. The UPDATE and amounts rewrite move out of `confirm_draft` into `_apply_edit(conn, user_id, record_id, clean)`, used by both. `_refuse_future` applies to edits.
- Proto: `JournalEntry` and `TrackerRecord` get `string version = 4` / `= 3`, plus:
  ```proto
  rpc UpdateJournalEntry(UpdateJournalEntryRequest) returns (JournalEntry);
  rpc DeleteJournalEntry(DeleteJournalEntryRequest) returns (DeleteJournalEntryResponse);
  rpc UpdateTrackerRecord(UpdateTrackerRecordRequest) returns (TrackerRecord);
  rpc DeleteTrackerRecord(DeleteTrackerRecordRequest) returns (DeleteTrackerRecordResponse);
  message UpdateJournalEntryRequest { int64 entry_id = 1; JournalFields fields = 2; string version = 3; }
  message DeleteJournalEntryRequest { int64 entry_id = 1; string version = 2; }
  message DeleteJournalEntryResponse { bool success = 1; }
  message UpdateTrackerRecordRequest { int64 record_id = 1; TrackerFields fields = 2; string version = 3; }
  message DeleteTrackerRecordRequest { int64 record_id = 1; string version = 2; }
  message DeleteTrackerRecordResponse { bool success = 1; }
  ```
- Tests:
  - `test_update_journal_entry_with_current_version`
  - `test_update_journal_entry_refuses_stale_version`
  - `test_update_journal_entry_retry_is_accepted`
  - `test_update_journal_entry_refuses_future_date`
  - `test_delete_journal_entry_and_missing_is_not_found`
  - `test_update_tracker_record_replaces_amounts`
  - `test_update_tracker_record_refuses_stale_version`
  - `test_delete_tracker_record`
  - Users: `test_list_rpcs_only_return_own_rows` also asserts that user A cannot update or delete user B's entry or record (NOT_FOUND).

Additions to Task 2 (routes), as a ruling on file placement: the journal routes go in `backend/orchestrator/journal.py`, the tracker routes in `trackers.py`, `GET /api/notes` in `notes.py`, and the task routes in a new `tasks.py`. There is no `library.py`; each router keeps its own `_call`.
- `PUT /api/journal/{entry_id}` with body `{"fields": Fields, "version": str}` returns the entry JSON.
- `DELETE /api/journal/{entry_id}?version=...` returns `{"ok": true}`.
- `PUT /api/trackers/{record_id}` with body `{"fields": {category, event_date, note, amounts:[{unit, amount}]}, "version": str}` returns the record JSON.
- `DELETE /api/trackers/{record_id}?version=...` returns `{"ok": true}`.
- The list JSON for entries and records includes `"version"`.
- Tests in `tests/orchestrator/test_journal_api.py` and `test_trackers_api.py`.

Additions to Task 3 (store): `saveLibraryEdit(section, id, fields)` for `journal`/`trackers` sends the item's `version`, replaces the row with the response and clears `editing`. On 404 it removes the row; on 400 it keeps the editor open and shows the message. Each section gets `editing: null | id`, toggled by `editLibraryItem(section, id | null)`. `deleteLibraryItem` also covers `journal` and `trackers` and sends `version`. Tests: `journal edit saves and replaces the row`, `stale journal edit shows the error and keeps the editor`, `tracker delete asks first and sends version`.

Additions to Task 4 (UI): export `Editor` and `formOf` from `JournalCard.jsx` (as `JournalEditor`, `journalFormOf`) and from `TrackerCard.jsx` (as `TrackerEditor`, `trackerFormOf`), and reuse them inside an expanded row. Expanded journal and tracker rows show the Edit and Delete buttons. While editing, the row shows the editor with Save changes and Cancel; Save changes is disabled while busy. Test: `editing a journal entry from the sidebar`.

## Global Constraints

- Never read, print or commit `.env` or `*.pem` files.
- The orchestrator imports nothing from `backend.service`; only the service touches the database.
- Every query is scoped by `user_id` taken from `current_user_id()`, never from request fields.
- Never reuse proto field numbers. Never hand-edit `backend/generated/`; run `make proto`.
- New `/api` routers are registered in `backend/orchestrator/main.py` before the static mount.
- Sync DB work in handlers goes through `asyncio.to_thread`. Bad input is rejected with `_abort_invalid` / `db.InvalidInput`.
- Task writes from HTTP need an idempotency key (`CompleteTaskRequest.idempotency_key`, `DeleteTaskRequest.idempotency_key`); the browser sends a fresh `newRequestId()` per click.
- Frontend: store mutates state then calls `emit()`; late responses are dropped with `userStateGeneration`. Note and memory content renders through `Markdown.jsx` (no raw HTML, no images); titles stay plain text.
- Copy is sentence case, plain verbs, no all-caps labels, no `→` on buttons. A delete asks first through `askConfirm`.
- Design reuses the tokens in `frontend/src/index.css` (`--sidebar`, `--hover`, `--active`, `--accent`, `--muted`, `--line`, `--danger`, `--radius-sm`, `--font-sans`, `--font-display`) in both light and dark schemes. No new colours.
- Tests first for each step. Before finishing: `DATABASE_KEY=test-key make test`, `cd frontend && npm test`, `cd frontend && npm run build`.
- Commits: `type(scope): summary`, blank line, wrapped body; directly on `main`; do not push.

## Review Focus

1. **Another user's ids.** `DELETE /api/tasks/{id}` or `POST /api/tasks/{id}/complete` with someone else's id must answer 404 and change nothing. Test: `test_task_routes_map_not_found_to_404` (Task 2) and `test_list_rpcs_only_return_own_rows` (Task 1).
2. **Signed out mid-session.** A 401 from any library list must send the user to the sign-in screen like other 401s, not show an empty list. Test: `library list 401 returns to sign in` (Task 3).
3. **Logout or user switch while a list loads.** A late response must not show the previous user's notes. Test: `library response after logout is dropped` (Task 3).
4. **A chat reply that changes data while a section is open.** The open list must refresh after `complete`/`cancelled` when a write tool ran, and after a journal/tracker/clear card is confirmed. Test: `open notes list refreshes after a reply that saved a note` (Task 3).
5. **Long and many items.** A 300-character title must not push the delete button out of the 280px sidebar, and more than one page shows "Show more". Test: `notes list shows more when total exceeds the page` (Task 4) plus the overflow screenshot in Task 5.

---

## File Structure

| File | Responsibility |
|---|---|
| `backend/proto/chat.proto` | 3 new RPCs and their messages |
| `backend/service/journal.py` | new `list_entries` |
| `backend/service/chat_service.py` | 3 new handlers |
| `backend/service/test_library_rpcs.py` (create) | RPC tests |
| `backend/orchestrator/library.py` (create) | `GET /api/notes`, `/api/journal`, `/api/trackers`, `/api/tasks`; `POST /api/tasks/{id}/complete`; `DELETE /api/tasks/{id}` |
| `backend/orchestrator/notes.py` | unchanged (keeps `DELETE /api/notes/{id}`) |
| `backend/orchestrator/main.py` | register `library.router` |
| `tests/orchestrator/test_library_api.py` (create) | route tests |
| `frontend/src/chatStore.js` | `state.library`, actions, refresh hooks |
| `frontend/src/components/library/SectionTabs.jsx` (create) | section switcher |
| `frontend/src/components/library/TextItemList.jsx` (create) | notes and memories |
| `frontend/src/components/library/TaskList.jsx` (create) | tasks |
| `frontend/src/components/library/JournalList.jsx` (create) | journal |
| `frontend/src/components/library/TrackerList.jsx` (create) | trackers |
| `frontend/src/components/Sidebar.jsx` | render tabs, then chat list or the chosen list |
| `frontend/src/components/Icon.jsx` | icons: `chat`, `note`, `check`, `book`, `chart`, `brain` |
| `frontend/src/index.css` | library styles |
| `frontend/src/App.test.jsx` | store and UI tests; fake `fetch` routes for the new endpoints |
| `CLAUDE.md` | document RPCs, routes, sidebar |

---

### Task 1: List RPCs for notes, journal and tracker records

**Files:**
- Modify: `backend/proto/chat.proto` (after `ListTrackerDraftsResponse`, and in `service`)
- Modify: `backend/service/journal.py` (near `get_entries`)
- Modify: `backend/service/chat_service.py` (near `ListMemories`)
- Create: `backend/service/test_library_rpcs.py`

**Interfaces:**
- Produces (proto):
  ```proto
  rpc ListNotes(ListNotesRequest) returns (ListNotesResponse);
  rpc ListJournalEntries(ListJournalEntriesRequest) returns (ListJournalEntriesResponse);
  rpc ListTrackerRecords(ListTrackerRecordsRequest) returns (ListTrackerRecordsResponse);

  message ListNotesRequest { int32 limit = 1; int32 offset = 2; }
  message ListNotesResponse { repeated Note notes = 1; int32 total_count = 2; }

  message JournalEntry { int64 id = 1; JournalFields fields = 2; string created_at = 3; }
  message ListJournalEntriesRequest { int32 limit = 1; int32 offset = 2; }
  message ListJournalEntriesResponse { repeated JournalEntry entries = 1; int32 total_count = 2; }

  message TrackerRecord { int64 id = 1; TrackerFields fields = 2; }
  message ListTrackerRecordsRequest {}
  message ListTrackerRecordsResponse {
    repeated TrackerRecord records = 1;      // newest first, at most trackers.MAX_LISTED (50)
    repeated TrackerAmount month_totals = 2; // sums for the current month in the user's timezone
    string month = 3;                        // "2026-12"
  }
  ```
- Produces (Python): `journal.list_entries(user_id: int, limit: int = 20, offset: int = 0) -> tuple[list[dict], int]`, rows shaped like `journal._entry` (keys `id, title, content, created_at, event_date, category, tags`), ordered `event_date DESC, id DESC`; `limit` outside 1..100 or negative `offset` raises `db.InvalidInput`.
- Consumes: `text_items.list_items(text_items.ItemKind.NOTE, ...)` (check the enum member name in `text_items.py`), `trackers.list_records(user_id)`, `trackers.totals(user_id, start, end)`, `db.get_user_timezone(user_id)`. Convert `amount_x100` to `TrackerAmount.amount` the same way `ListTrackerDrafts` does.

- [ ] **Step 1: Write the failing tests** in `backend/service/test_library_rpcs.py`, using a temp DB and the servicer helpers from `grpc_test_support.py` as `test_tracker_confirm.py` does:
  - `test_list_notes_pages_newest_first`: save 3 notes; `ListNotes(limit=2)` returns the 2 newest titles in order and `total_count == 3`; `offset=2` returns the oldest.
  - `test_list_journal_entries_orders_by_event_date`: entries dated 2026-12-01 and 2026-12-05 (saved in that order) come back 12-05 first, with `fields.category` and `fields.tags` filled.
  - `test_list_journal_entries_rejects_bad_limit`: `limit=101` aborts with `INVALID_ARGUMENT`.
  - `test_list_tracker_records_with_month_totals`: user timezone `Asia/Kathmandu`, today pinned to 2026-12-08 (patch the date source the handler uses); records `{km: 5, min: 28}` on 2026-12-03, `{km: 3}` on 2026-12-07, `{money: 450}` on 2026-11-30. Expect 3 records newest first, `month == "2026-12"`, `month_totals == [km 8.0, min 28.0]` (no money).
  - `test_list_rpcs_only_return_own_rows`: user B's notes, entries and records never appear in user A's responses.

- [ ] **Step 2: Run to verify they fail**

  Run: `DATABASE_KEY=test-key uv run pytest backend/service/test_library_rpcs.py -v`
  Expected: FAIL (`AttributeError` on the missing request classes).

- [ ] **Step 3: Add the proto messages and RPCs above, then run `make proto`.** Pick field numbers only inside the new messages; touch no existing message.

- [ ] **Step 4: Implement `journal.list_entries`** with `_read` and `_SELECT + " ORDER BY d.event_date DESC, t.id DESC LIMIT ? OFFSET ?"`, plus a `COUNT(*)` with the same join and user filter.

- [ ] **Step 5: Implement the three handlers** in `chat_service.py`, following `ListMemories` (`asyncio.to_thread`, `_abort_invalid` on `ValueError`, `limit or 20`). `ListTrackerRecords` computes the first of the month and today in `ZoneInfo(db.get_user_timezone(user_id))`, then calls `trackers.totals(user_id, first, today)` and keeps only the per-unit sums.

- [ ] **Step 6: Run the tests to verify they pass**

  Run: `DATABASE_KEY=test-key uv run pytest backend/service/test_library_rpcs.py backend/service/test_interceptor.py -v`
  Expected: PASS. The interceptor tests confirm the new RPCs need a session (default-deny).

- [ ] **Step 7: Commit**
  ```bash
  git add backend/proto/chat.proto backend/generated backend/service/journal.py backend/service/chat_service.py backend/service/test_library_rpcs.py
  git commit  # feat(service): list notes, journal entries and tracker records
  ```

---

### Task 2: HTTP routes for the library

**Files:**
- Create: `backend/orchestrator/library.py`
- Modify: `backend/orchestrator/main.py:114-122` (add `app.include_router(library.router)` before the static mount)
- Create: `tests/orchestrator/test_library_api.py`

**Interfaces:**
- Consumes: the Task 1 RPCs, plus the existing `ListTasks`, `CompleteTask`, `DeleteTask` and `ListMemories`.
- Produces (JSON contract the store relies on):
  - `GET /api/notes?limit=20&offset=0` → `{"notes": [{"note_id", "title", "content", "created_at"}], "pagination": {"limit", "offset", "total_count"}}`
  - `GET /api/journal?limit=20&offset=0` → `{"entries": [{"entry_id", "title", "content", "event_date", "category", "tags", "created_at"}], "pagination": {...}}`
  - `GET /api/trackers` → `{"records": [{"record_id", "category", "event_date", "note", "amounts": [{"unit", "amount"}]}], "month": "2026-12", "month_totals": [{"unit", "amount"}]}`
  - `GET /api/tasks` → `{"tasks": [{"task_id", "title", "due_at_utc", "timezone", "legacy_due_date", "completed", "created_at"}]}`
  - `POST /api/tasks/{task_id}/complete` with body `{"idempotency_key": str (1..100 chars)}` → `{"ok": true}`
  - `DELETE /api/tasks/{task_id}?idempotency_key=...` → `{"ok": true}`
  - Errors: no cookie → 401; gRPC `INVALID_ARGUMENT` → 400, `UNAUTHENTICATED` → 401, `NOT_FOUND` or `success == false` → 404 "Task not found.", `ALREADY_EXISTS` → 409, other → 503 "Service temporarily unavailable." (same `_call` helper shape as `memories.py`).
  - `limit` is `Query(ge=1, le=100)` and `offset` is `Query(ge=0)`; `task_id` is `Path(gt=0)`.

- [ ] **Step 1: Write the failing tests** in `tests/orchestrator/test_library_api.py`, with a `SimpleNamespace` stub as in `test_memories_api.py`:
  - `test_library_routes_require_a_session`: every route without a cookie → 401 and the stub is not awaited.
  - `test_list_routes_shape_json`: each GET returns the shape above; the tracker amount `5.0` comes back as `5.0`.
  - `test_list_routes_pass_paging`: `GET /api/notes?limit=10&offset=20` calls `ListNotes(limit=10, offset=20)`; `limit=0` → 422.
  - `test_task_writes_pass_idempotency_key`: complete and delete forward `task_id` and the key.
  - `test_task_routes_map_not_found_to_404`: `success=False` → 404 "Task not found."; an `AioRpcError` with `NOT_FOUND` → 404.

- [ ] **Step 2: Run to verify they fail**

  Run: `DATABASE_KEY=test-key uv run pytest tests/orchestrator/test_library_api.py -v`
  Expected: FAIL (`ModuleNotFoundError: backend.orchestrator.library`).

- [ ] **Step 3: Implement `library.py`** with an `APIRouter(prefix="/api", tags=["library"])` and the routes above, then register it in `main.py`. `GET /api/notes` must not clash with the existing `DELETE /api/notes/{note_id}`, because the methods differ.

- [ ] **Step 4: Run to verify they pass**

  Run: `DATABASE_KEY=test-key uv run pytest tests/orchestrator -v`
  Expected: PASS, including `test_main.py` (route order).

- [ ] **Step 5: Commit** (`feat(api): add library list routes and task actions`).

---

### Task 3: Library state and actions in the store

**Files:**
- Modify: `frontend/src/chatStore.js`
- Test: `frontend/src/App.test.jsx` (add fake-`fetch` routes to `respond` for the six endpoints, backed by `db.library = { notes, memories, tasks, journal, trackers }`, and record writes in `db.librarySent`)

**Interfaces:**
- Produces, exported from `chatStore.js`:
  - `export const LIBRARY_SECTIONS = ["chats", "notes", "tasks", "journal", "trackers", "memories"];`
  - `export const SECTION_FOR_TOOL` maps each `WRITE_TOOLS` name to its section (`save_note…clear_notes` → `notes`, `*_memory` → `memories`, `*task*` → `tasks`, `*journal*` → `journal`, `*tracker*` → `trackers`).
- Produces `state.library`:
  ```js
  { section: "chats",
    notes:    { items: [], total: 0, loading: false, error: "", loaded: false, expanded: null },
    memories: { ...same },
    journal:  { ...same },
    tasks:    { items: [], loading: false, error: "", loaded: false },
    trackers: { records: [], month: "", monthTotals: [], loading: false, error: "", loaded: false } }
  ```
  It is reset on login and logout, alongside the other per-user state.
- Produces actions: `openSection(name)`, `loadSection(name, { more = false } = {})`, `toggleLibraryItem(section, id)`, `deleteLibraryItem(section, id)` (notes and memories, via the existing `DELETE /api/notes/{id}` and `/api/memories/{id}`), `completeTask(id)`, `deleteTask(id)`.
- Page size is 20 (`LIBRARY_PAGE = 20`). `more` appends using `offset = items.length`.
- Refresh rule: `markLibraryStale(sections)` sets `loaded = false` and reloads only the open section. Call it from the `complete`/`cancelled` branch of `handleServerEvent` with sections from `SECTION_FOR_TOOL` over `chat.toolResults`. Also call it after a confirmed journal draft (`journal`), tracker draft (`trackers`) and clear card (its action's section).

- [ ] **Step 1: Write the failing tests** (store-level, through `page.store`):
  - `openSection loads notes once`: `openSection("notes")` fetches `/api/notes?limit=20&offset=0` once; opening it again does not fetch again; `state.library.notes.items` has the fake notes.
  - `library response after logout is dropped`: hold `GET /api/notes`, open notes, log out, release; the new user's `library.notes.items` is empty.
  - `library list 401 returns to sign in`: `/api/notes` → 401 sets `state.view === "auth"`.
  - `open notes list refreshes after a reply that saved a note`: notes open; socket sends `tool_result {tool: "save_note"}` then `complete`; `/api/notes` is fetched a second time. A `complete` with only `search_notes` causes no refetch.
  - `completeTask sends a fresh idempotency key and reloads tasks`: two clicks send two different keys.
  - `deleteLibraryItem asks first`: `deleteLibraryItem("notes", 7)` sets `state.confirm`; `answerConfirm(true)` sends `DELETE /api/notes/7` and removes the row; a 503 sets `library.notes.error` and keeps the row.

- [ ] **Step 2: Run to verify they fail**

  Run: `cd frontend && npx vitest run -t "library|openSection|completeTask|deleteLibraryItem"`
  Expected: FAIL (`store.actions.openSection is not a function`).

- [ ] **Step 3: Implement the state, actions and refresh hooks above** in `chatStore.js`, using the existing `api()` helper and the `generation`/`stale()` pattern at line ~391 for late responses.

- [ ] **Step 4: Run to verify they pass**

  Run: `cd frontend && npm test`
  Expected: PASS, with no regressions in the existing tests.

- [ ] **Step 5: Commit** (`feat(frontend): load library sections in the store`).

---

### Task 4: Sidebar sections and lists

**Files:**
- Create: the five files in `frontend/src/components/library/` (see File Structure)
- Modify: `frontend/src/components/Sidebar.jsx`, `frontend/src/components/Icon.jsx`, `frontend/src/index.css`
- Test: `frontend/src/App.test.jsx`

**Interfaces:**
- Consumes: `state.library`, the Task 3 actions and `LIBRARY_SECTIONS`.
- DOM contract the tests use:
  - `#library-tabs`, a `role="tablist"` with six `button[role="tab"]` whose `aria-label`s are "Chats", "Notes", "Tasks", "Journal", "Trackers" and "Memories". The open one has `aria-selected="true"`. Left and Right arrows move focus and open the next tab, with roving `tabIndex`.
  - `#library-panel`, a `role="tabpanel"` holding an `h2.library-heading` with the section name and its count ("Notes" + `<span class="library-count">12</span>`).
  - In the Chats section, the search form, recent searches, chat list and "Show more" render exactly as today, so the existing tests keep passing unchanged.
  - Rows are `.library-item`; each row's title `button.library-item-toggle` has `aria-expanded`; `.library-item-delete` has `aria-label="Delete <title>"`.
  - Tasks: `ul.task-list` under the headings "Open" and "Done". Each row has `input[type=checkbox]` labelled with the task title (checked and disabled when done) and `.library-item-delete`. The due label shows "Due today 5 pm" / "Due Mon 14 Dec", or "Overdue" in a `.due.overdue` span, formatted with `Intl.DateTimeFormat` in the task's `timezone`.
  - Journal: entries grouped under `h3.library-group` month names ("December 2026"). Each row shows the day number in a fixed-width left column, then the title and the category. Expanding it shows `Markdown` content and the tags.
  - Trackers: `.tracker-month` shows month totals, e.g. "December: 8 km · 28 min · Rs 450", using `VITE_TRACKER_CURRENCY` for money the same way `TrackerCard.jsx` does. Each `.library-item` record reads "5 km, 28 min" with the category and date in muted text below. There is no delete button.
  - Empty states (`p.library-empty`):
    - Notes: "No notes yet. Ask Luma to save one."
    - Tasks: "No tasks yet. Ask Luma to remind you of something."
    - Journal: "No journal entries yet. Tell Luma about your day."
    - Trackers: "Nothing tracked yet. Tell Luma something like “ran 5 km”."
    - Memories: "Luma remembers things only when you ask it to."
  - Loading uses `<Spinner />` and "Loading…". Errors use `<Notice error onRetry>`.
  - "Show more" appears when `items.length < total`.
- Design (index.css):
  - The tab row sits under the brand as six 36px icon buttons in a single row. The selected one uses `--active` and `--accent`; tooltips come from `title`.
  - The section heading is the one display moment: `--font-display`, 1.5rem, with the count in `--muted` and `--font-sans` at 0.8rem.
  - Rows reuse `.conversation-item` spacing and the `--hover` background with no shadows. The preview is clamped to 2 lines (`-webkit-line-clamp: 2`) and the title gets `text-overflow: ellipsis`.
  - The delete button is visible on hover or `:focus-within`, and always visible on `(pointer: coarse)`.
  - Expanding has no animation beyond a `prefers-reduced-motion: no-preference` 120ms opacity fade.

- [ ] **Step 1: Write the failing tests:**
  - `sidebar shows the library tabs and switches to notes`: click the "Notes" tab; the heading reads "Notes" and "3"; the fake note titles render; `#conversations` is gone.
  - `notes list shows more when total exceeds the page`: total 25, 20 items → "Show more" fetches `offset=20`.
  - `expanding a note shows its content as markdown`: `**bold**` renders a `<strong>`; `aria-expanded` flips.
  - `ticking a task completes it`: the checkbox posts to `/api/tasks/5/complete`, and the task moves under "Done".
  - `journal entries group by month`: entries in November and December show two `h3.library-group` headings, December first.
  - `trackers show month totals and no delete`: `.tracker-month` text contains "8 km" and "28 min"; no `.library-item-delete` in the panel.
  - `empty notes invite the user`: shows the notes copy above exactly.
  - `arrow keys move between library tabs`.

- [ ] **Step 2: Run to verify they fail**

  Run: `cd frontend && npx vitest run -t "library|notes list|task|journal entries|trackers show|empty notes|arrow keys"`
  Expected: FAIL (no `#library-tabs`).

- [ ] **Step 3: Implement the components, icons, `Sidebar.jsx` switch and CSS** to the contract above. `TextItemList` takes `section` ("notes" or "memories") as a prop and serves both.

- [ ] **Step 4: Run all frontend tests and the build**

  Run: `cd frontend && npm test && npm run build`
  Expected: PASS, and the build finishes with no errors.

- [ ] **Step 5: Commit** (`feat(frontend): browse notes, tasks, journal, trackers and memories in the sidebar`).

---

### Task 5: Visual review loop

**Files:**
- Create (scratch, not committed): `/tmp/claude-1000/s/414507803674/scratchpad/seed_library.py`, `/tmp/claude-1000/s/414507803674/scratchpad/shoot.mjs`
- Modify as needed: `frontend/src/index.css`, `frontend/src/components/library/*`

- [ ] **Step 1: Start a throwaway stack.**
  - Run `DB_PATH=<scratchpad>/library.db make service` and `DB_PATH=<scratchpad>/library.db make back` in the background, plus `cd frontend && npm run dev`.
  - Keys come from `.env` through make; do not read the file.

- [ ] **Step 2: Seed data.**
  - Register user `demo` through `POST /api/register`.
  - Run `seed_library.py` to call the service's `db`, `text_items`, `journal` and `trackers` save functions for that user:
    - 25 notes, one with a 300-character title
    - 8 memories
    - 12 tasks: 3 overdue, 2 done, 1 with no due date
    - 15 journal entries over 3 months
    - 20 tracker records over 2 months, with mixed units
  - Also create a second user with no data, for the empty states.

- [ ] **Step 3: Screenshot.**
  - `shoot.mjs` uses `playwright-core` with `executablePath` set to the cached Chromium.
  - It logs in and captures every section at 1280×800 and 390×844 (drawer open), with `colorScheme` set to light and dark.
  - It adds one shot with a note expanded, one of empty states and one with keyboard focus on a tab.
  - Save the images to the scratchpad and view each one with Read.

- [ ] **Step 4: Critique against the design rules.**
  - Check hierarchy (the heading reads first), title overflow, delete-button reach on mobile, due-label colour contrast in dark mode, and the tracker totals line wrapping.
  - Check that the chat section is unchanged.
  - Write down each problem found.

- [ ] **Step 5: Fix, re-run `npm test`, and re-shoot.** Repeat until the critique finds nothing material, at most three rounds.

- [ ] **Step 6: Commit** any style changes (`style(frontend): polish sidebar library after visual review`).

- [ ] **Step 7: Stop the background servers** and delete the scratch DB.

---

### Task 6: Docs and final verification

**Files:**
- Modify: `CLAUDE.md`
  - Add the 3 RPCs to the architecture and pipeline notes.
  - Under the "Path" table, add `backend/orchestrator/library.py` and `frontend/src/components/library/`.
  - Add a note that the sidebar library is read-only for journal and trackers, and why.
  - Add a "Tool result shown in UI" row noting that the library refreshes from `SECTION_FOR_TOOL`, which must be kept in step with `WRITE_TOOLS`.

- [ ] **Step 1: Update `CLAUDE.md`** as above.
- [ ] **Step 2: Run the full verification.**

  Run: `DATABASE_KEY=test-key make test && cd frontend && npm test && npm run build && cd .. && make proto && git diff --exit-code backend/generated`
  Expected: everything passes, and `backend/generated` shows no diff.

- [ ] **Step 3: Commit** (`docs: describe the sidebar library`). Do not push.
