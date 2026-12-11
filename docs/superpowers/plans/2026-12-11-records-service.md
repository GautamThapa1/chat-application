# Plan 2 of 3: Records Service

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Scope change (user, 2026-12-11, option B):** records holds journal, trackers and books only.
> Notes, memories and tasks stay in chat: their create-once-per-turn keys, Undo cards and retry
> records share chat's transactions, and moving them needs its own plan. Tasks 2 and 3 are
> dropped; Task 6 switches only journal and tracker callers; Task 6b reads tasks from chat.

> **Order change (2026-12-11):** Task 1 is done (`dc7cfd2`). Run the rest in this order: **Task 7**
> (the interrupt, built against today's journal and tracker storage in chat, which removes the
> draft tables), then **Tasks 4 and 6** (move journal entries and tracker records to records and
> switch callers; with no drafts left, nothing spans two databases), then **Task 5**
> (Normalize), **Task 6b** (task questions, reading tasks from chat), **Task 8** (books) and
> **Task 9** (round trip and docs). Reason: drafts reference saved records (a foreign key, copied
> text) and are dropped inside chat's save transaction; moving storage first would need
> throwaway cross-database code until the drafts go.

**Goal:** Move everything the user saves into a records service with its own contract and
database, and give it the rules for extracting and checking that data:
- the data: notes, memories, tasks and their reminders, journal entries, tracker records, and a
  new "books read" type behind a switch;
- a confirm step for journal, tracker and book saves: the assistant pauses (LangGraph
  interrupt) and resumes after the user's answer;
- proof of the round trip.

**Architecture:**
- `backend/records/` is a service (:50052, `records.proto`, `RECORDS_DB_PATH`) on the internal
  network.
- **It makes no outside calls:**
  - vectors for meaning search are computed by its caller and handed in;
  - due reminders are claimed by a caller that sends the push;
  - backups are streamed out by `Snapshot`.
- **It owns the extraction rules.** For each record type it publishes:
  - the schema the LLM fills in (`ListRecordTypes`, with tool declarations);
  - the normalising and checking of what was filled in (`Normalize`, which takes the user's own
    text and timezone). For example, the local time the model filled in ("2026-12-12T11:00") is
    read in the user's timezone, and a tracker amount must be a number written in the text.
- **The LLM call itself is made by whoever runs the LLM library.** In this plan that's still the
  chat service; plan 3 moves it to the orchestrator.
- **Calls into records:**
  - the orchestrator, for the sidebar;
  - the chat service, while it runs the LLM (until plan 3);
  - both with `x-internal-token` and the user identity from plan 1.

  Records calls nobody.
- **Chat keeps only conversation data:** messages, replies, files, the cards under replies,
  checkpoints, turn keys and drafts of stopped replies.

**Tech Stack:** Python 3.12, grpc.aio, SQLCipher, LangGraph 1.2 (`interrupt`, `Command`),
FastAPI, React/Vite.

**Depends on:** [Plan 1](2026-12-11-auth-service-llm-library.md) (the auth service, the
`backend/llm` library with `ports.py`, `backend/internal_auth.py`, `backend/sqlcipher.py`).
**Followed by:** [Plan 3](2026-12-11-orchestrator-outside-calls.md).

**Diagrams:** `docs/records-service-architecture.svg` (the end state) and
[2026-12-11-records-service-diagrams.html](2026-12-11-records-service-diagrams.html).

**Spec:** the user's design of 2026-12-11. Chat is responsible for chatting and replies;
records for extracting the information and saving it. The orchestrator is the only process that
calls outside APIs. Add one new record type behind a switch, and prove message → confirm → saved
in records → asked later → exact answer.

---

## Example: "I need to save a note of meeting tomorrow at 11:00AM"

```text
(LLM library, run by chat in this plan, by the orchestrator in plan 3)
 router ─► tasks specialist; its tool declarations come from records.ListRecordTypes
 Gemini fills create_task(title="Meeting", due_at_local="2026-12-12T11:00")
       (the model turns "tomorrow at 11:00AM" into a local time from today's date in its prompt,
        as it does today)
 ─► records.Normalize(task, fields, source_text, timezone=Asia/Kathmandu)
       → {title: "Meeting", due: 2026-12-12T11:00+05:45}   (records' rules: read in the user's
         timezone; a date alone means 9:00 AM; a past time is saved with "no reminder" warning)
 ─► records.CreateTask(fields, idempotency key) ─► records DB; reminder queued for 11:00
 reply "📅 Task added: Meeting, tomorrow 11:00 AM" + Undo card
 chat stores the user's message and the reply (and the card, pointing at task 42)
```

A task is a reversible add, so it's saved at once with Undo, as today. Journal, tracker and book
saves wait for Save (Task 7).

## Decisions

| # | Decision |
|---|---|
| D1 | Records holds notes, memories, tasks (with reminders and push subscriptions), journal, trackers and books. Chat holds conversations only. |
| D2 | Records' database is a separate SQLCipher file (`RECORDS_DB_PATH`, default `/data/records.db`) keyed with `DATABASE_KEY` (derived per file). |
| D3 | Records publishes each type's schema and normalising rules; the LLM library builds its record tools from `ListRecordTypes`, so a new type needs no LLM code beyond its prompt section. |
| D4 | No outside calls from records: the caller passes vectors, claims due reminders and streams the backup. |
| D5 | Pending journal, tracker and book saves live in the graph checkpoint (an interrupt), not in draft tables. Checkpoints are always on. |
| D6 | Cards under replies stay in chat. They point at record ids without a foreign key, and the conversation route asks records for current versions to hide stale ones. |
| D7 | A one-time script copies the data from the chat DB, keeping ids. The old chat tables are dropped one release later. |
| D8 | `RECORDS_BOOKS_ENABLED` (default `0`) is read only by records. When it's off, books are absent from `ListRecordTypes`, the book RPCs answer `FAILED_PRECONDITION`, and the sidebar hides the tab. |

### Behavior changes (because of D5)

1. Pending journal, tracker and book cards end when any new run starts in that chat (a new
   message, edit or regeneration). A new message's turn can still correct one, because pending
   proposals are carried into it.
2. A stopped or failed turn leaves no pending journal, tracker or book cards.
3. A proposal expires after 24 h, as drafts do today.

## Global Constraints

- **Default-deny.** Every records RPC needs `x-internal-token` and a positive `x-user-id`, and
  every query is scoped by that user. Another user's id answers `NOT_FOUND`.
- **Idempotency.** Every write takes an idempotency key and stores the answer in the same
  transaction, so a retry returns the first answer.
- **Compare-and-set** is kept wherever it exists today:
  - Undo's `expected` for notes, memories and tasks;
  - `version` for journal entries and tracker records.

  A conflict answers `FAILED_PRECONDITION` (409).
- **Errors.** `INVALID_ARGUMENT` carries a message the user can read.
- **No content in logs:** no text, titles or amounts.
- **Layout:** `backend/records` imports only `backend/sqlcipher.py`, `backend/internal_auth.py`
  and `backend/generated`. No other package imports it.
- **New settings:**
  - `RECORDS_BIND` and `RECORDS_TARGET` (`127.0.0.1:50052`)
  - `RECORDS_DB_PATH`
  - `RECORDS_BOOKS_ENABLED` (`0`)
- **Startup.** `deploy/start.sh` starts records with the other services; nobody waits for
  anybody. Records down means 503 from the sidebar, and the card shows "Could not save right
  now".
- **Proto.** `make proto` builds `records.proto`. Field numbers are never reused.

## Review Focus

1. **The same Save twice** (double click, two tabs) saves one record. Task 7:
   `test_two_resumes_of_one_proposal_save_once`.
2. **A deadline is read in the user's timezone, not the server's**, including near midnight
   and across a daylight-saving change. Task 5:
   `test_normalize_task_reads_local_time_in_the_users_timezone`.
3. **A card under an old reply whose task has since changed** shows no Undo after a reload.
   Task 6: `test_conversation_hides_cards_whose_item_changed_in_records`.
4. **A question about a task changed since it was mentioned** ("when is my meeting" after the
   meeting moved) answers with the new value. Task 6b:
   `test_snapshot_reflects_a_change_made_after_the_earlier_reply`.
5. **A reminder that is due** is claimed once, even with two senders, and is re-offered if not
   acknowledged within its lease. Task 3: `test_due_reminder_claimed_once_and_released_on_timeout`.
6. **Books switched off after a proposal was made**: Save is refused and nothing is written.
   Task 8: `test_book_proposal_after_switch_off_is_refused`.

---

### Task 1: Records skeleton, contract and deployment

**Files:**
- Create:
  - `backend/proto/records.proto`
  - `backend/records/` (`main.py`, `server.py`, `store.py` on `backend.sqlcipher`)
  - `tests/records/test_skeleton.py`
- Modify: `Makefile`, `Dockerfile`, `compose.yaml` (`records` on the internal network, no
  published port), `render.yaml`, `deploy/start.sh`

**Interfaces:**
- `service RecordsService`:
  - `ListRecordTypes(Empty) → RecordTypes{repeated RecordType{name, tool_declarations_json,
    prompt_section}}`
  - `Snapshot(Empty) → stream SnapshotChunk{bytes data}`: a consistent online backup, in chunks of
    1 MiB or less
- `store.init_db()` creates `idempotency_keys(user_id, key, response_json, created_at)`.
- The server uses `InternalInterceptor()` from plan 1.

- [ ] Write the failing tests:
  - `test_call_without_internal_token_is_unauthenticated`
  - `test_call_without_user_id_is_unauthenticated`
  - `test_list_record_types_has_no_books_when_switched_off`
  - `test_snapshot_streams_a_readable_encrypted_copy`
- [ ] Run them: FAIL. Implement, run `make proto`, run them: PASS. Four healthy containers on
  `docker compose up --build`.
- [ ] Commit: `feat(records): a records service with its own contract`.

### Task 2: Notes and memories

**Files:**
- Move: from `backend/chat/`, `text_items.py`, `memory_store.py` and the item parts of `db.py`
  (items, `item_vectors`, `item_embedding_jobs`, search) → `backend/records/items.py`, with
  their tests
- Modify: `records.proto`, `server.py`

**Interfaces:**
- `SaveNote`, `UpdateNote` and `DeleteNote` (each with `idempotency_key`; `Update` takes the
  optional `expected` and returns `before`), `ListNotes(Page)`, `ClearNotes(key)`; the same set
  for memories.
- `SearchItems(kind, query, query_vector, model)`: keyword and vector search as today. An empty
  `query_vector` means keyword search only.
- `ClaimEmbeddingJobs(limit, lease_seconds) → jobs{item_id, kind, content_hash, text}` and
  `StoreVectors(vectors{item_id, content_hash, model, values})`. A vector whose hash is stale is
  rejected, as today.
- `CurrentItems(ids) → items{kind, id, title, content, done, deadline}`, used to check cards.

- [ ] Port the item tests and add:
  - `test_stale_vector_is_rejected`
  - `test_search_without_vector_falls_back_to_keywords`
  - `test_embedding_job_lease_expires_and_is_reclaimed`
  - `test_update_with_expected_refuses_a_changed_note`
- [ ] Run: FAIL. Move the code. Run: PASS.
- [ ] Commit: `feat(records): notes and memories live in records`.

### Task 3: Tasks, reminders and push subscriptions

**Files:**
- Move: the task, `task_reminders` and `push_subscriptions` parts of `backend/chat/db.py` →
  `backend/records/tasks.py`, with their tests. The sending half of
  `task_reminder_worker.py` stays in chat for now; plan 3 moves it.
- Modify: `records.proto`, `server.py`

**Interfaces:**
- `CreateTask` and `CreateTasks` (up to 50, each with a key), `UpdateTask(keep_deadline,
  expected)`, `CompleteTask`, `ReopenTask`, `DeleteTask`, `ListTasks`, `ClearTasks`.
- `SavePushSubscription`, `DeletePushSubscription`.
- `ClaimDueReminders(limit, lease_seconds) → reminders{reminder_id, user_id, title, due,
  subscriptions}` and `AckReminder(reminder_id, outcome: sent|gone|retry)`. `gone` deletes that
  subscription.

- [ ] Port the task tests and add:
  - `test_due_reminder_claimed_once_and_released_on_timeout`
  - `test_reopen_requeues_only_a_future_reminder`
  - `test_bulk_create_of_51_saves_nothing`
- [ ] Run: FAIL. Move the code. Run: PASS.
- [ ] Commit: `feat(records): tasks and reminders live in records`.

### Task 4: Journal and trackers

**Files:**
- Move: `backend/chat/journal.py`, `trackers.py`, `tracker_units.py` and the journal-vector
  parts → `backend/records/journal.py` and `backend/records/trackers.py`, with their tests.
  `journal_questions` (per-chat paging state) stays in chat.
- Modify: `records.proto`, `server.py`

**Interfaces:**
- **Journal:**
  - `CreateJournalEntry(fields, key, conversation_id)`, `GetJournalEntries(ids)`
  - `SearchJournal(start, end, category, topic, topic_vector, model)`: today's order and
    fallback
  - `ListJournalEntries(Page)`, `UpdateJournalEntry(id, fields, version, key)`,
    `DeleteJournalEntry(id, version, key)`, `ClearJournal(key)`
- **Trackers:**
  - `CreateTrackerRecord(fields, key, conversation_id, source_hash)`,
    `ListTrackerRecords(start, end, category, limit, offset)`
  - `RecentTrackerRecords(conversation_id, source_hash, since)`,
    `NewestTrackerRecord(conversation_id)`
  - `TrackerTotals(start, end, category, unit)`: per unit, never added across units
  - `UpdateTrackerRecord`, `DeleteTrackerRecord` (version and key), `ClearTrackerRecords(category,
    key)`
- Stale versions answer `FAILED_PRECONDITION` with today's messages.

- [ ] Port the store tests and add:
  - `test_totals_never_add_units_together`
  - `test_journal_topic_search_keeps_unindexed_entries`
  - `test_stale_version_is_failed_precondition`
- [ ] Run: FAIL. Move the code. Run: PASS.
- [ ] Commit: `feat(records): journal and trackers live in records`.

### Task 5: Extraction rules

**Files:**
- Create: `backend/records/types.py` (one entry per type: schema, prompt section, normaliser),
  `tests/records/test_normalize.py`
- Move: `backend/llm/journal_dates.py` date words → `backend/records/dates.py` (the library keeps
  only what it needs to describe periods); the tracker `numbers_in` rule → records; the task
  deadline reading (`_parse_due_at`, `_format_due_at` and the past-deadline warning, now in
  `backend/records/tasks.py` since Task 3) is called by `Normalize`
- Modify: `records.proto`, `backend/llm/tools/` (record tools are built from `ListRecordTypes`)

**Interfaces:**
- `Normalize(type, action, fields_json, source_text, timezone) → fields_json | INVALID_ARGUMENT
  (user-readable)`
- The rules, moved and unchanged:
  - journal and tracker date words ("today", "yesterday", weekdays), as `resolve_event_date`
    does today;
  - task deadlines: an ISO local date or datetime from the model, read in the user's timezone;
    a date alone means 9:00 AM; an unreadable one goes back to the model as an argument error;
  - no future journal, tracker or book dates;
  - a tracker amount must be written in `source_text`;
  - tracker units and categories;
  - book fields.
- The record tools call `Normalize` before any create, update or proposal. Records refuses a
  `Create*` whose fields aren't normalised (it normalises again and compares).

- [ ] Write the failing tests:
  - `test_normalize_task_reads_local_time_in_the_users_timezone` (`2026-12-12T11:00` in
    Asia/Kathmandu is stored as 05:15 UTC)
  - `test_normalize_task_date_only_means_9am`
  - `test_unreadable_deadline_is_invalid_argument_for_the_model`
  - `test_tracker_amount_not_in_text_is_refused`
  - `test_create_with_unnormalised_fields_is_refused`
  - `test_record_tools_come_from_list_record_types`
- [ ] Run: FAIL. Implement. Run: PASS.
- [ ] Commit: `feat(records): records owns the extraction rules`.

### Task 6: Callers switch to records; migration

**Files:**
- Create:
  - `backend/chat/records_client.py`
  - `backend/chat/llm_records.py` (implements a new `ports.RecordsPort`)
  - `backend/orchestrator/records.py` (stub and identity)
  - `scripts/migrate_records.py`
- Modify:
  - `backend/llm/ports.py`: the item, task, journal and tracker methods leave `ChatData` for
    `RecordsPort`
  - the orchestrator routes `notes.py`, `tasks.py`, `memories.py`, `journal.py`, `trackers.py`,
    `undo.py`, `reminders.py` and `clear_cards.py` call records
  - `conversations.py` hides stale cards using `CurrentItems`
  - chat's embedding worker and reminder sender use the Claim RPCs (they still run in chat until
    plan 3)
  - `chat.proto` and `chat_service.py`: the moved RPCs are deleted
  - `db.py`: no item, task, journal or tracker DDL
- Test: `tests/test_layout.py`, `tests/orchestrator/test_records_routes.py`

- [ ] Write the failing tests:
  - `test_chat_has_no_sql_on_record_tables`
  - `test_conversation_hides_cards_whose_item_changed_in_records`
  - `test_sidebar_routes_call_records_with_the_identity`
  - `test_migration_copies_everything_once_keeping_ids`
  - `test_migration_refuses_a_second_run`
- [ ] Run: FAIL. Switch the callers and write the migration.
- [ ] Run the full backend suite, the frontend tests and the build: PASS. Then on a copy of a
  real database, run the migration, sign in, and check that the notes, tasks, journal and
  trackers are all there.
- [ ] Commit: `refactor(records): every saved item lives in records`.

### Task 6b: Questions about tasks always read the latest tasks from records

Decided by the user on 2026-12-11: questions about existing tasks must use data fetched now from
records, through whoever runs the LLM (the chat service in this plan, the orchestrator after plan
3), never the conversation history.

**Files:**
- Create: `backend/llm/graph/task_snapshot.py`
- Modify:
  - `backend/llm/graph/nodes.py`: the tasks specialist gets the snapshot before its first call
  - `backend/llm/graph/state.py`: `task_snapshot`
  - `backend/llm/prompts/agents/tasks.txt`: Rules: "Answer questions about tasks only from
    `current_tasks`; earlier replies may be out of date"
  - `scripts/agent_cases.json`: a core case
- Test: `backend/llm/test_task_snapshot.py`

**Interfaces:**
- `task_snapshot.fetch(records: RecordsPort, user_id: int) -> dict`. It calls
  `records.list_tasks(user_id, include_done=True, limit=50)` and returns `{"current_tasks":
  [...], "fetched_at": iso}` in the same shape as the `list_tasks` tool result.
- On every turn routed to `tasks`, before the specialist's first Gemini call, code runs `fetch`
  and adds the result to the specialist's input:
  - It's a function call `list_tasks` plus its response, as if the model had called it, so the
    model reads it as tool data, not as instructions.
  - It also counts as listing for the "change or delete by id" rule (`TurnControl.seen_ids`).
  - It's added to the specialist's working copy only, never to `contents`, history or a
    checkpoint.
- If records is unavailable, the specialist gets
  `{"error": "Could not load your tasks right now."}` in place of the list, and its prompt tells
  it to say so rather than answer from history.
- The snapshot is logged as `Tool list_tasks ok|error ms` with no content, as any tool call is.

- [ ] Write the failing tests:
  - `test_tasks_turn_fetches_the_snapshot_before_the_first_call` (fake Gemini; asserts
    `list_tasks` ran first and its response is in the first request's contents)
  - `test_snapshot_reflects_a_change_made_after_the_earlier_reply`: history holds "📅 Task added:
    Meeting, tomorrow 11:00 AM", then the task is moved to 15:00 in records; the snapshot sent to
    the model has 15:00
  - `test_snapshot_ids_allow_change_by_id_without_listing`
  - `test_records_down_gives_the_error_not_history`
  - `test_snapshot_never_enters_history_or_checkpoint`
  - `test_turn_logging` marker case for the snapshot
- [ ] Run: FAIL. Implement. Run: PASS.
- [ ] Add the agent case `task_question_after_change` (`core`): a task changed after its reply,
  then "when is my meeting"; the reply must hold the new time. Run `evaluate_agents.py --core
  --repeats 1` before and after, and `compare`.
- [ ] Commit: `feat(agent): questions about tasks read the latest tasks`.

### Task 7: Journal, tracker and book saves wait at an interrupt

**Files:**
- Create: `backend/llm/graph/confirm.py` (`park_records_node`, `confirm_records_node`,
  `after_confirm`), `backend/chat/record_proposals.py`
- Modify:
  - `backend/llm/graph/state.py` (`proposals`, `last_outcome`)
  - `backend/llm/graph/graph.py`: after a specialist, go to `park_records` when there are
    proposals; `confirm_records` loops back to itself or goes to END; checkpointer always on
  - `backend/llm/runner.py`: pending proposals are carried into a new run; an interrupt is a
    normal end
  - `backend/chat/checkpoint_store.py`: forgetting keeps parked threads
  - `chat.proto`: `ListRecordProposals`, `ResolveRecordProposal`
  - the typed yes/no resumes the turn
  - the orchestrator's `record_proposals.py` routes
  - `chatStore.js` and the card components
  - `journal_drafts` and `tracker_drafts` are removed
- Test: `backend/llm/test_record_interrupt.py`, `tests/orchestrator/test_record_proposals.py`,
  `frontend/src/App.test.jsx`

**Interfaces:**
- A proposal: `{proposal_id, type, action: create|update|delete, record_id, base_version, fields,
  summary, created_at}`.
- An answer: `{proposal_id, decision: save|dismiss, edits}`.
- `last_outcome`: `{proposal_id, status: saved|dismissed|refused, message, record}`.
- `confirm_records` makes one `interrupt()` per run. On resume it calls `Normalize` and then
  `Create*` / `Update*` / `Delete*` with `key = proposal_id`.
- `ResolveRecordProposal` holds the thread's lock. It refuses "This draft is no longer pending."
  and "This draft expired." (24 h). If records is down, the outcome is `refused` with "Could not
  save right now. Try again." and the proposal stays pending.

- [ ] First, a spike test on LangGraph: `test_new_input_on_an_interrupted_thread_starts_fresh`.
  If it fails, delete the thread after carrying the proposals.
- [ ] Write the failing tests:
  - `test_a_proposal_parks_the_turn_and_writes_nothing`
  - `test_save_creates_once_with_the_proposal_key`
  - `test_two_resumes_of_one_proposal_save_once`
  - `test_resolving_after_a_new_run_is_refused`
  - `test_save_while_records_is_down_keeps_the_proposal`
  - `test_typed_yes_resumes_the_single_pending_proposal`
  - `test_invalid_card_edit_keeps_the_proposal`
  - `test_parked_checkpoint_holds_no_conversation_text`
  - frontend: `a pending proposal shows its card after reload`, `Save resolves the proposal and
    the card shows done`
- [ ] Run: FAIL. Implement. Run: PASS. Check the cards in the running app (screenshots).
- [ ] Commit: `feat(agent): record saves wait at an interrupt for the user's answer`.

### Task 8: Books read, behind `RECORDS_BOOKS_ENABLED`

**Files:**
- Create: `backend/records/books.py`, `backend/llm/graph/book_question.py`,
  `backend/llm/prompts/agents/books.txt` (the prompt section is published by
  `ListRecordTypes`), `frontend/src/components/BookCard.jsx`,
  `frontend/src/components/library/BooksList.jsx`, `backend/orchestrator/books.py`
- Modify: `records.proto`, `types.py`, the router lines (added only when books are listed),
  `chatStore.js`

**Interfaces:**
- **Fields:**
  - `title` (1–200 characters)
  - `author` (0–120)
  - `finished_on` (not after the user's today)
  - `rating` (0, or 1–5)
- **RPCs:** `CreateBook`, `ListBooks(start, end, limit, offset)` (newest first), `DeleteBook`.
  When the switch is off they answer `FAILED_PRECONDITION` "Books are turned off."
- **`transfer_to_book_question(period, start, end)`** has no model call. Its reply is exactly:
  - none: `No books finished in {describe_range(start, end)}.`
  - some: `📚 {n} book{s} finished in {describe_range(start, end)}:`, then one line per book,
    newest first: `- *{title}* by {author} ({format_day(finished_on)})`

- [ ] Write the failing tests:
  - `test_books_refused_when_switched_off`
  - `test_router_offers_books_only_when_enabled`
  - `test_book_proposal_after_switch_off_is_refused`
  - `test_book_question_reply_is_exact`
  - `test_book_question_with_none_says_so`
- [ ] Run: FAIL. Implement. Run: PASS. Add routing and agent eval cases (`core`). Run
  `evaluate_routing.py --core --repeats 2` before and after, and `compare`.
- [ ] Commit: `feat(records): books read, behind RECORDS_BOOKS_ENABLED`.

### Task 9: Round-trip proof and docs

- [ ] `tests/integration/test_books_round_trip.py::test_message_confirm_saved_asked_exact_answer`,
  over real gRPC (auth, chat and records on random ports) and the app, with today pinned to
  2026-12-11:
  1. Send "I finished Dune by Frank Herbert yesterday". Expect one book proposal and
     `ListBooks == []`.
  2. Save the card. The status is `saved`, and `ListBooks` holds exactly Dune, Frank Herbert,
     2026-12-10.
  3. Send "Which books did I finish this month?". The reply equals `"📚 1 book finished in
     1–11 December 2026:\n- *Dune* by Frank Herbert (10 December 2026)"`.
  4. Save the same card again: the same outcome, and still one book.
- [ ] Run it: PASS. Then the full suites and the build. Then do the same steps by hand in the
  browser with `RECORDS_BOOKS_ENABLED=1`, with screenshots. Switch it off and check that books
  are gone.
- [ ] `CLAUDE.md` (Architecture, Persistence, Invariants, Configuration, Known defects),
  `README.md`.
- [ ] Commit: `docs: the records service`.
