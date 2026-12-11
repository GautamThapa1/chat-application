# Records Service Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move journal entries and tracker records into a separate gRPC records service with its
own contract (`records.proto`) and database. The chat agent confirms saves through a LangGraph
`interrupt()` instead of draft tables. Add a "books read" record type behind a switch, and prove
the round trip end to end.

**Architecture:** A third process, `backend/records/`, owns a separate SQLCipher file and serves
`RecordsService` on :50052 (loopback or the private network). It has two clients. The orchestrator
calls it directly for the sidebar's record routes, forwarding the user's session token. The chat
service calls it for the agent, with the user id from its server context. The services call each
other only through their contracts: chat → records for the agent's reads and confirmed writes, and
records → chat (`AuthenticateSession`) to check a forwarded session token. Proposals are held in
the graph state. A `confirm_records` node interrupts the turn. The user's answer resumes the
thread, either from a card (HTTP route) or a typed yes/no (code check), and only then does the
node call `Create*` on the contract.

**Tech Stack:** Python 3.12, grpc.aio, SQLCipher, LangGraph 1.2 (`interrupt`, `Command`, the
existing `SqlCipherSaver`), FastAPI, React/Vite.

**Diagrams:** [2026-12-11-records-service-diagrams.html](2026-12-11-records-service-diagrams.html)
(open in a browser: the system map, the agent's pause loop, the round trip, and what moves where).

**Spec:** the user's request of 2026-12-11 (separate records service, own proto, contract-only
access, interrupt-based confirmation, one new type behind a switch, proven round trip), plus the
decisions below once approved.

---

## Architecture

```text
Browser ──HTTP /api/* + /ws──► Orchestrator (FastAPI)
                                 │ chat.proto :50051          │ records.proto :50052
                                 │ (chat, cards, proposals)   │ (sidebar: journal, trackers, books)
                                 │ session token              │ internal token + session token
                                 ▼                            ▼
                       Chat service (backend/service/)   ◄── AuthenticateSession (records → chat):
                                                              token → user id + timezone
                       ├─ LangGraph agent ─► Gemini
                       │    router → journal / trackers / books specialists
                       │      specialists only PROPOSE (validate via contract, add to state)
                       │    → park_records → confirm_records ── interrupt() ──┐
                       │                                                      │ turn ends; the
                       │    resume: Command(resume=answer)  ◄─ card Save/Dismiss (ResolveRecordProposal)
                       │                                    ◄─ typed "yes"/"no" (code check)
                       │    confirm_records → records_client.create_*(idempotency_key=proposal_id)
                       ├─ chat DB (SQLCipher): users, chats, notes, tasks, memories,
                       │    checkpoints (now always on: pending proposals live here),
                       │    journal_questions (per-chat paging state stays with the chat)
                       └─ records_client.py ── gRPC :50052 (records.proto) ──┐
                                                metadata: x-internal-token,  │
                                                x-user-id, x-user-tz,        │
                                                x-trace-id                   ▼
                                              Records service (backend/records/)
                                              ├─ chat_client.py ── chat.proto: AuthenticateSession
                                              ├─ records DB (separate SQLCipher file):
                                              │    journal entries, tracker records, books,
                                              │    record vectors + embedding jobs, idempotency
                                              ├─ embedding worker (journal topic search)
                                              └─ backup loop (S3 prefix records/)
```

Rules this adds, written into `CLAUDE.md` Invariants in Task 8:

- Only the records service touches the records DB. No two of `backend/service`,
  `backend/records` and `backend/orchestrator` import each other: they share only
  `backend/generated/` and `shared_common/`. The chat service has no SQL on journal, tracker or
  book tables (an AST/grep test enforces all of this).
- The records service is default-deny. Every RPC needs `x-internal-token` equal to
  `INTERNAL_SERVICE_TOKEN` (`hmac.compare_digest`), so only our own services can call it, plus
  exactly one identity:
  - From the chat service: `x-user-id` (and `x-user-tz`), taken from the chat service's server
    context, never from model arguments.
  - From the orchestrator: the user's session token (`x-session-token`). The records service
    turns it into a user id and timezone by calling the chat service's `AuthenticateSession`,
    which also moves the session's idle end, as any authenticated RPC does today. A token it
    refuses is `UNAUTHENTICATED` (HTTP 401). The orchestrator never sends a user id.
  Every query is scoped by that user id.
- `AuthenticateSession` is the chat service's only internal RPC. Its interceptor accepts it only
  with `x-internal-token`; every other chat RPC keeps the session rule.
- No call loops. The records service calls the chat service only for `AuthenticateSession`,
  which never calls records. The chat service never calls records from inside a call that records
  made to it.
- A record is created, changed or deleted on the model's behalf only by `confirm_records`, after
  a resume that came from the user (card route or typed yes/no). The model has no tool that
  resumes or that calls a write RPC.
- Each `Create*` / `Update*` / `Delete*` call carries an idempotency key (the proposal id), so a
  replayed resume never writes twice.

### Confirmation flow (one proposal)

```text
turn 1  user: "I finished Dune by Frank Herbert yesterday"
        router → transfer_to_books → propose_book(title, author, finished_on)
          → records.ValidateBook (rules live in the records service)
          → state.proposals += {proposal_id, type: book, action: create, fields, created_at}
          → reply: "📚 Book draft ready. Press Save on the card, or reply yes."
        → park_records (blank contents/messages) → confirm_records: interrupt({proposals})
        stream ends normally; reply saved; checkpoint holds the pending interrupt
browser GET /api/conversations/{id}/record-proposals → card
        POST /api/conversations/{id}/record-proposals/{pid} {decision: save, edits?}
          → ChatService.ResolveRecordProposal → graph.ainvoke(Command(resume=answer))
          → confirm_records → records.CreateBook(key=pid) → state.last_outcome
          → more pending? interrupt again : END
        card shows "📚 Book saved"
turn 2  user: "Which books did I finish this month?"
        router → transfer_to_book_question(period=this_month)  (no model call after the router)
          → records.ListBooks(start, end) → code writes the exact reply
```

### Decisions to approve

| # | Decision | Recommendation |
|---|---|---|
| D1 | Who calls the records service | **The orchestrator and the chat service** (decided 2026-12-11). The orchestrator's journal, tracker and book sidebar routes call `records.proto` directly; the chat service calls it for the agent. Records calls back to the chat service for `AuthenticateSession` only. The browser's API paths do not change. Proposal routes stay on the chat service, because they resume the agent. |
| D2 | Records database | **A separate SQLCipher file** (`RECORDS_DB_PATH`, default `/data/records.db`), keyed with the same `DATABASE_KEY` (the key is already derived per file). Its own backup prefix. |
| D3 | Where pending confirmations live | **In the graph checkpoint** (the interrupt), not in a drafts table. `journal_drafts` and `tracker_drafts` are removed. Checkpoints become always on (`AGENT_CHECKPOINTS` removed). |
| D4 | Several proposals in one reply | **One interrupt per `confirm_records` run.** Each answer resolves one proposal, and the node loops back through a graph edge while any remain. This avoids replaying side effects within a node. |
| D5 | Journal meaning search | **Moves with the data.** The records service embeds journal entries itself (own job table and worker, `backend/embeddings.py`), so it needs `GEMINI_API_KEY`. |
| D6 | Existing data | **A one-time copy script** (`scripts/migrate_records.py`) moves journal entries and tracker records (not drafts) into the records DB. The old chat tables are dropped one release later. |
| D7 | Books switch | **`RECORDS_BOOKS_ENABLED`** (default `0`) is read only by the records service. The chat service asks `ListRecordTypes` at startup. When it is off, there is no books specialist, router line or tools, the book RPCs answer `FAILED_PRECONDITION`, and the sidebar hides the tab. |
| D8 | Books in the sidebar | **A read and delete list only** (`ItemRow`, "Show more"). Editing a book from the sidebar comes later. |

### Behavior changes (accepted if D3 is approved)

1. Pending cards end when any new run starts in that chat (new message, edit, regenerate). Today
   an edit or regeneration drops only the drafts of the turns it replaces. A new message's reply
   still sees them, and can correct one (`correct_tracker_record`) because they are carried into
   the new turn.
2. A stopped or failed turn leaves no cards. The graph never reaches `confirm_records`, so the
   proposals go too. Today a stopped turn's drafts stay.
3. A proposal still expires after 24 h: `ResolveRecordProposal` refuses one older than that.
4. Deleting a note, task or memory no longer wipes a chat's pending proposals. A parked checkpoint
   holds no conversation text (see Task 5).

## Global Constraints

- One web app process and one chat service process (in-memory locks per thread rely on it).
- `backend/generated/` is generated only: `make proto` builds both protos, and CI fails if it is
  stale.
- Never log user content: record fields, titles, book names and answers are never logged. The
  records service follows `shared_common/common/log.py`, and `x-trace-id` travels to it.
- New settings each go into their reader, `compose.yaml`, `render.yaml`, README and `CLAUDE.md`
  Configuration: `RECORDS_TARGET` (orchestrator and chat service, default `127.0.0.1:50052`),
  `RECORDS_BIND` (records service, default `127.0.0.1:50052`), `CHAT_TARGET` (records service,
  default `127.0.0.1:50051`), `RECORDS_DB_PATH`, `INTERNAL_SERVICE_TOKEN` (secret, required by
  all three processes), `RECORDS_BOOKS_ENABLED` (`0`).
- In `compose.yaml` the records service is reachable from `app` and `service` only (no published
  port), like the chat service. Both gRPC links are plaintext: private network or loopback only.
- `deploy/start.sh` starts the records service first, waits for it like the chat service, and
  exits if any of the three processes exits. The Dockerfile copies `backend/records/`.
- Card words: "📚 Book draft ready", "📚 Book saved", buttons Save / Edit / Dismiss as on today's
  journal card. Indigo only on Save.
- Tests first; one logical change per commit, `type(scope): summary` plus a body.

## Review Focus

1. **Two answers to the same card at once** (double click, two tabs): exactly one record is saved
   and the second gets the first's outcome. Test in Task 5:
   `test_two_resumes_of_one_proposal_save_once`.
2. **A new message while a proposal is pending, then Save on the old card**: refused with "This
   draft is no longer pending.", not a crash or a write. Task 5:
   `test_resolving_after_a_new_run_is_refused`.
3. **Records service down when the user presses Save**: the card shows an error and the proposal
   stays pending (retry works). Task 5: `test_save_while_records_is_down_keeps_the_proposal`.
   Likewise, when the chat service is down, a sidebar records call cannot check the session and
   answers 503, never 401 (the user stays signed in). Task 4:
   `test_sidebar_call_with_chat_down_is_503_not_401`.
4. **Books switch flipped off after a book proposal was made**: Save is refused with a fixed
   message and nothing is written. Task 7: `test_book_proposal_after_switch_off_is_refused`.
5. **Card edits that fail validation** (future date, empty title): the error shows on the card,
   the proposal stays pending, and it can be fixed and saved. Task 6:
   `test_invalid_card_edit_keeps_the_proposal`.

---

### Task 1: Records service skeleton, contract and deployment

**Files:**
- Create: `backend/proto/records.proto`, `backend/records/__init__.py`, `backend/records/main.py`,
  `backend/records/server.py`, `backend/records/auth.py`, `backend/records/chat_client.py`,
  `backend/records/store.py`, `backend/records/backup.py`
- Modify: `backend/proto/chat.proto` (`rpc AuthenticateSession(AuthenticateSessionRequest{token})
  returns (AuthenticatedUser{user_id, timezone})`), `backend/service/auth_interceptor.py`
  (`INTERNAL_METHODS`: accepted only with `x-internal-token`), `backend/service/chat_service.py`
  (the handler: `db.get_session_user`, which moves the idle end, plus the user's timezone)
- Modify: `Makefile` (`proto` builds both files and rewrites `import records_pb2` the same way),
  `Dockerfile`, `deploy/start.sh`, `compose.yaml` (new `records` service, healthcheck, `service`
  depends on it), `render.yaml`
- Test: `tests/records/test_auth.py`, `tests/records/test_store.py`

**Interfaces:**
- Produces: `package records; service RecordsService` with `rpc ListRecordTypes(Empty) returns
  (RecordTypes)` (`repeated string enabled`). Every other RPC is added by Tasks 2, 3 and 7.
- Produces: `backend.records.store.get_connection() -> sqlite3.Connection` (SQLCipher, own file)
  and `init_db() -> None` (creates `idempotency_keys(user_id, key, response_json, created_at)`).
- Produces: `backend.records.auth.RecordsAuthInterceptor`, which checks `x-internal-token`, then
  takes the identity from `x-user-id` / `x-user-tz` or from `x-session-token` (through
  `chat_client.authenticate_session(token) -> tuple[int, str] | None`), and sets
  `backend.records.auth.current_user() -> tuple[int, str]` (user id, timezone). A session
  token and a user id in one call are refused.
- Produces: `backend.records.chat_client.ChatClient(target: str, token: str)`, with a 2 s
  timeout. A chat service that cannot be reached raises `ChatUnavailable`, which the interceptor
  turns into `UNAVAILABLE`, not `UNAUTHENTICATED`.
- Produces: `backend.records.server.create_server(port: int, host: str) -> grpc.aio.Server`.

- [ ] Write the failing tests:
  - `test_a_call_without_the_token_is_unauthenticated`
  - `test_a_call_with_a_wrong_token_is_unauthenticated`
  - `test_a_call_without_a_user_id_is_unauthenticated`
  - `test_a_session_token_is_checked_with_the_chat_service` (a fake chat server answers the user
    and timezone)
  - `test_a_refused_session_token_is_unauthenticated`
  - `test_session_token_and_user_id_together_are_refused`
  - `test_chat_service_down_is_unavailable_not_unauthenticated`
  - On the chat side: `test_authenticate_session_needs_the_internal_token` and
    `test_authenticate_session_moves_the_idle_end`
  - `test_list_record_types_answers_journal_and_tracker`, which asserts `enabled ==
    ["journal", "tracker"]` with the books switch off
  - `test_init_db_makes_an_encrypted_file`, which asserts the file is not readable without the
    key
  - Each runs a real `grpc.aio` server on a random port with a temp DB.
- [ ] Run `DATABASE_KEY=test-key uv run pytest tests/records -q`: FAIL (module missing).
- [ ] Implement the proto, interceptor (default deny, `hmac.compare_digest`), store, server and
  `main.py`, which refuses to start without `RECORDS_SERVICE_TOKEN` or `DATABASE_KEY`. Then run
  `make proto`.
- [ ] Run the tests: PASS. Then `docker compose up --build` shows three healthy services.
- [ ] Commit: `feat(records): a records service with its own contract`.

### Task 2: Journal store moves into the records service

**Files:**
- Create: `backend/records/journal.py` (from `backend/service/journal.py`: tables, validation,
  entries, checked update/delete, clear, `matching_ids`), `backend/records/vectors.py` and
  `backend/records/embedding_worker.py` (journal entries only, the same job-table pattern as
  `backend/service/embedding_worker.py`)
- Modify: `backend/proto/records.proto`, `backend/records/server.py`
- Test: `tests/records/test_journal.py` (ported from `backend/service/test_journal_store.py` and
  the search cases), `tests/records/test_journal_rpcs.py`

**Interfaces:**
- Produces RPCs:
  - `ValidateJournalEntry(JournalFields) returns (JournalFields)`: clean fields, or
    `INVALID_ARGUMENT` with a user-readable message.
  - `CreateJournalEntry(CreateJournalEntryRequest{fields, idempotency_key, conversation_id})
    returns (JournalEntry)`
  - `GetJournalEntries(EntryIds) returns (JournalEntries)`
  - `SearchJournal(SearchJournalRequest{start, end, category, topic}) returns (EntryIds)`: the
    same order as `matching_ids` today.
  - `ListJournalEntries(Page) returns (JournalEntryPage)`
  - `UpdateJournalEntry(UpdateJournalEntryRequest{entry_id, fields, version, idempotency_key})
    returns (JournalEntry)`
  - `DeleteJournalEntry(DeleteRecordRequest{id, version, idempotency_key}) returns (Deleted)`
  - `ClearJournal(IdempotencyKey) returns (Cleared)`
- `JournalEntry` carries `version` (today's `entry_version`). A stale version answers
  `FAILED_PRECONDITION` with `STALE_ENTRY`, and a missing entry answers `NOT_FOUND`.

- [ ] Port the store tests (they pass against `backend.records.journal` once it exists) and add
  RPC tests:
  - `test_create_with_the_same_key_returns_the_first_entry`
  - `test_another_users_entry_is_not_found`
  - `test_search_ranks_by_meaning_then_keeps_unindexed_entries`
  - `test_a_future_date_is_invalid_with_its_message`
- [ ] Run them: FAIL.
- [ ] Move the code. Idempotency goes through `idempotency_keys` in the same transaction as the
  write. The embedding worker starts in `main.py`.
- [ ] Run the tests: PASS.
- [ ] Commit: `feat(records): journal entries live in the records service`.

### Task 3: Tracker store moves into the records service

**Files:**
- Create: `backend/records/trackers.py` (from `backend/service/trackers.py`) and
  `backend/records/tracker_units.py` (moved; the chat service imports units only through
  `ListTrackerUnits`)
- Modify: `backend/proto/records.proto`, `backend/records/server.py`
- Test: `tests/records/test_trackers.py` (ported), `tests/records/test_tracker_rpcs.py`

**Interfaces:**
- Produces RPCs:
  - `ValidateTrackerRecord(TrackerFields) returns (TrackerFields)`
  - `CreateTrackerRecord(CreateTrackerRecordRequest{fields, idempotency_key, conversation_id,
    source_hash}) returns (TrackerRecord)`
  - `ListTrackerRecords(ListTrackerRecordsRequest{start, end, category, limit, offset}) returns
    (TrackerRecordPage)`: newest first, at most 50.
  - `RecentTrackerRecords(RecentRequest{conversation_id, source_hash, since}) returns
    (TrackerRecordPage)`: for the 10-minute repeat rule.
  - `NewestTrackerRecord(ConversationId) returns (TrackerRecord)`: `NOT_FOUND` if none.
  - `TrackerTotals(TotalsRequest{start, end, category, unit}) returns (Totals)`: per unit, exact
    hundredths, never across units.
  - `UpdateTrackerRecord`, `DeleteTrackerRecord` (with version and key)
  - `ClearTrackerRecords(ClearTrackerRequest{category, idempotency_key})`
  - `ListTrackerUnits(Empty) returns (TrackerUnits)`

- [ ] Port the store tests and add:
  - `test_totals_never_add_units_together`
  - `test_recent_records_find_a_save_within_ten_minutes`
  - `test_a_stale_version_is_failed_precondition`
- [ ] Run them: FAIL. Then move the code. Then run them: PASS.
- [ ] Commit: `feat(records): tracker records live in the records service`.

### Task 4: Both clients use the contract: the chat service and the orchestrator

**Files:**
- Create: `backend/service/records_client.py`, `scripts/migrate_records.py`,
  `tests/test_records_boundary.py`
- Modify: `backend/orchestrator/journal.py` and `backend/orchestrator/trackers.py` (the sidebar
  list, edit and delete routes call `RecordsService` through a new
  `backend/orchestrator/records_session.py`, which adds `x-internal-token` and the cookie's
  session token; same paths, bodies and status mapping as today, plus `UNAVAILABLE` → 503),
  `backend/orchestrator/main.py` (a records channel from `RECORDS_TARGET`, closed on shutdown),
  `backend/proto/chat.proto` (remove the journal and tracker sidebar RPCs from `ChatService`;
  reserve their field numbers), `backend/service/chat_service.py` (those handlers go),
  `backend/service/clear_cards.py` (`clear_journal` and the tracker clears call
  `Clear*`), `backend/service/gemini/agent/journal_question.py` (`SearchJournal`,
  `GetJournalEntries`), `backend/service/gemini/agent/tracker_question.py` (`TrackerTotals`),
  `backend/service/journal_tools.py` and `backend/service/tracker_tools.py` (reads only for now),
  `backend/service/db.py` (`init_db` no longer creates journal or tracker tables; `journal_questions`
  moves into `db.py`)
- Delete: `backend/service/journal.py` and `backend/service/trackers.py` once nothing imports
  them

**Interfaces:**
- Produces: `records_client.RecordsClient`
  - Constructed with `(target: str, token: str)`.
  - Its async methods mirror the RPCs, e.g. `create_journal_entry(user_id: int, fields: dict,
    key: str, conversation_id: int) -> dict` and `search_journal(user_id: int, start: date |
    None, end: date | None, category: str, topic: str) -> list[int]`.
  - It raises `db.InvalidInput` (`INVALID_ARGUMENT`), `db.StaleVersion`
    (`FAILED_PRECONDITION`), `RecordNotFound` (`NOT_FOUND`) and `RecordsUnavailable` (any other
    code).
  - Calls time out after 5 s, and it sends `x-trace-id` from the log context.
- Produces: `records_client.get_client() -> RecordsClient`, a process-wide client built from
  `RECORDS_TARGET` and `RECORDS_SERVICE_TOKEN`. Tests replace it with an in-process server.

- [ ] Write the failing boundary test `tests/test_records_boundary.py`:
  - `test_the_three_processes_import_nothing_from_each_other` (AST scan: `backend/service/**`,
    `backend/records/**` and `backend/orchestrator/**` import none of the others)
  - `test_chat_service_has_no_sql_on_record_tables` (no `journal_`, `tracker_` or `book` table
    name in a SQL string under `backend/service/`, tests excluded)
- [ ] Run it: FAIL (`journal.py` and `trackers.py` still hold SQL).
- [ ] Write failing orchestrator tests in `tests/orchestrator/test_records_routes.py`:
  - `test_journal_list_calls_records_with_the_session_token` (a fake records stub records the
    metadata: internal token and session token, no user id)
  - `test_a_stale_version_is_409_and_missing_is_404`
  - `test_sidebar_call_with_chat_down_is_503_not_401`
- [ ] Switch every caller. The chat service's agent, clear cards and question nodes use
  `RecordsClient`; the orchestrator's sidebar routes use `records_session.py`. Existing sidebar,
  clear-card and question tests run against an in-process records server fixture in
  `backend/service/grpc_test_support.py` (`records_server()`).
- [ ] Write `scripts/migrate_records.py` (copies entries and tracker records with their ids,
  created dates and versions; refuses if the records DB already has data). Test it with
  `test_migration_copies_entries_and_records_once`.
- [ ] Run the full backend suite: PASS.
- [ ] Commit: `refactor(records): the web app and the chat service use the records contract`.

### Task 5: Confirmation by interrupt

**Files:**
- Create: `backend/service/gemini/agent/confirm.py` (`park_records_node`,
  `confirm_records_node`, `after_confirm`), `backend/service/record_proposals.py` (resolve logic
  and the per-thread lock)
- Modify: `backend/service/gemini/agent/state.py` (`proposals: list[dict]`, `last_outcome:
  dict`), `backend/service/gemini/agent/graph.py` (`after_specialist` sends to `park_records`
  instead of END when `proposals` is non-empty; `park_records → confirm_records`;
  `confirm_records` conditional edge back to itself or END; checkpointer always on; remove
  `checkpoints_enabled`), `backend/service/gemini/runner.py` (before a new run, read the pending
  interrupt and pass its proposals into `turn_input(..., carried=...)`; a run that ends in
  `__interrupt__` is a normal end), `backend/service/checkpoint_store.py` (`forget_user` keeps
  threads parked at `confirm_records`), `backend/proto/chat.proto` (new RPCs below),
  `backend/service/chat_service.py` (the typed yes/no resumes; replaces `journal_replies`)
- Test: `backend/service/test_record_interrupt.py`

**Interfaces:**
- Proposal dict: `{"proposal_id": str (uuid4 hex), "type": "journal"|"tracker"|"book", "action":
  "create"|"update"|"delete", "record_id": int, "base_version": str, "fields": dict, "summary":
  str, "created_at": iso str}`
- Resume answer: `{"proposal_id": str, "decision": "save"|"dismiss", "edits": dict | None}`
- `last_outcome`: `{"proposal_id", "status": "saved"|"dismissed"|"refused", "message": str,
  "record": dict | None}`
- chat.proto:
  - `rpc ListRecordProposals(ConversationRef) returns (RecordProposals)`
  - `rpc ResolveRecordProposal(ResolveRecordProposalRequest{conversation_id, proposal_id,
    decision, edits_json}) returns (ProposalOutcome{status, message, record_json, remaining})`
- `record_proposals.resolve(user_id, conversation_id, answer) -> dict` (`last_outcome`):
  - Takes `thread_lock(thread_id)`, the same lock `StreamMessage` takes for a run.
  - Refuses with "This draft is no longer pending." when the proposal is not in the current
    interrupt, and "This draft expired." after 24 h.
  - `RecordsUnavailable` → status `refused`, "Could not save right now. Try again.", and the
    proposal stays pending.

- [ ] Spike test first, to pin LangGraph behavior we rely on:
  `test_new_input_on_an_interrupted_thread_starts_a_fresh_run` and
  `test_resume_reruns_only_the_interrupted_node`. If the first fails, the runner clears the thread
  (`delete_thread`) after carrying the proposals and before the new run.
- [ ] Write the failing tests (fake Gemini, in-process records server):
  - `test_a_proposal_parks_the_turn_and_writes_nothing`
  - `test_save_creates_the_record_once_with_the_proposal_key`
  - `test_dismiss_writes_nothing`
  - `test_two_proposals_resolve_one_at_a_time`
  - `test_two_resumes_of_one_proposal_save_once`
  - `test_resolving_after_a_new_run_is_refused`
  - `test_save_while_records_is_down_keeps_the_proposal`
  - `test_typed_yes_resumes_the_single_pending_proposal`
  - `test_parked_checkpoint_holds_no_conversation_text`
  - `test_deleting_a_note_keeps_pending_proposals`
  - Each test that resolves also checks the marker string never reaches a log line (extend
    `test_turn_logging.py`).
- [ ] Run them: FAIL. Then implement. Then run them: PASS. Then run the full backend suite.
- [ ] Commit: `feat(agent): record saves wait at an interrupt for the user's answer`.

### Task 6: Journal and tracker tools propose; drafts tables go

**Files:**
- Modify: `backend/service/journal_tools.py` and `backend/service/tracker_tools.py` (propose,
  correct and delete append to `state.proposals` through a `control.propose(proposal)` hook;
  repeat detection reads carried proposals plus `RecentTrackerRecords`),
  `backend/service/gemini/tools/wrappers.py`, `backend/service/turn_control.py`,
  `backend/service/db.py` (remove `keep_drafts` / `keep_tracker_drafts` and the draft drops from
  the save paths), `backend/orchestrator/` (new `record_proposals.py` router: `GET
  /api/conversations/{id}/record-proposals`, `POST .../record-proposals/{pid}`; remove the
  `journal-drafts` and `tracker-drafts` routes), `frontend/src/chatStore.js` (one
  `loadRecordProposals`, `resolveProposal`; cards fed the same shape as today's drafts),
  `frontend/src/components/` (journal and tracker cards switch to the proposal actions),
  `backend/proto/chat.proto` (remove the draft RPCs, reserve their message field numbers)
- Test: the existing `test_journal_tools.py`, `test_tracker_tools.py`, `test_journal_confirm.py`
  and `test_tracker_confirm.py`, rewritten to the proposal flow; `tests/orchestrator/
  test_record_proposals.py`; frontend card tests in `src/App.test.jsx`

- [ ] Rewrite the tool tests so they assert proposals in state, not draft rows. Keep every rule
  case (numbers only from the message, same-message repeat, correct-last, edit-myself,
  delete-by-version). Add `test_invalid_card_edit_keeps_the_proposal`.
- [ ] Run them: FAIL. Then implement. Then run them: PASS.
- [ ] Frontend: write failing tests (`a pending proposal shows its card after reload`, `Save
  resolves the proposal and the card shows done`, `a refused save shows the error on the card`),
  then implement, then run `cd frontend && npm test`: PASS.
- [ ] Check the cards in the running app with screenshots: journal create, tracker create, a
  delete card.
- [ ] Commit: `feat(chat): journal and tracker cards resolve the agent's interrupt`.

### Task 7: Books read, behind `RECORDS_BOOKS_ENABLED`

**Files:**
- Create: `backend/records/books.py`, `backend/service/book_tools.py`,
  `backend/service/gemini/agent/book_question.py`,
  `backend/service/prompts/agents/books.txt`, `frontend/src/components/BookCard.jsx`,
  `frontend/src/components/library/BooksList.jsx`
- Modify: `backend/proto/records.proto`, `backend/records/server.py`,
  `backend/service/gemini_chat.py` (declarations, fields, validation, dispatch),
  `backend/service/gemini/tools/`, `backend/service/gemini/agent/supervisor.py` (`books` in
  `AGENTS` and `book_question` in `ROUTABLE` only when `ListRecordTypes` includes `book`),
  `backend/service/prompts/router.txt` (the books lines are added only when enabled),
  `chatStore.js` (`SECTION_FOR_TOOL`, a library section loaded only when enabled),
  `backend/orchestrator/books.py` (`GET /api/books`, `DELETE /api/books/{id}`, `GET
  /api/record-types`, all straight to `RecordsService` like the other sidebar routes)
- Test: `tests/records/test_books.py`, `backend/service/test_book_tools.py`,
  `backend/service/test_book_question.py`

**Interfaces:**
- Book fields:
  - `title` (1–200 characters, required)
  - `author` (0–120)
  - `finished_on` (`YYYY-MM-DD`, not after the user's today)
  - `rating` (0 = none, or 1–5)
- RPCs: `ValidateBook`, `CreateBook` (with `idempotency_key`), `ListBooks(ListBooksRequest{start,
  end, limit, offset})` (newest `finished_on` first), `DeleteBook(id, version, key)`. All of them
  answer `FAILED_PRECONDITION` "Books are turned off." when the switch is off.
- Tool `propose_book(title, author, finished_on, rating)`: `finished_on` accepts the same words as
  journal dates (`journal_dates.resolve_event_date`). Status label "📚 Book draft ready".
- `transfer_to_book_question(period, start, end)` (no model call). Its reply is exactly:
  - none: `No books finished in {describe_range(start, end)}.`
  - some: `📚 {n} book{s} finished in {describe_range(start, end)}:` followed by one line per
    book, newest first: `- *{title}* by {author} ({format_day(finished_on)})` (with no author:
    `- *{title}* ({format_day(finished_on)})`).

- [ ] Write the failing tests:
  - `test_books_are_refused_when_switched_off`
  - `test_list_record_types_includes_book_when_on`
  - `test_router_offers_books_only_when_enabled`
  - `test_propose_book_resolves_yesterday`
  - `test_book_proposal_after_switch_off_is_refused`
  - `test_book_question_reply_is_exact` (two books in December 2026 → the exact lines above)
  - `test_book_question_with_none_says_so`
- [ ] Run them: FAIL. Then implement. Then run them: PASS.
- [ ] Add routing cases (`scripts/routing_cases.json`) and agent cases (`scripts/agent_cases.json`)
  for book logs and book questions, marked `core`. Run `evaluate_routing.py --core --repeats 2`
  before and after, and report the `compare` output.
- [ ] Commit: `feat(records): books read, behind RECORDS_BOOKS_ENABLED`.

### Task 8: Round-trip proof and docs

**Files:**
- Create: `tests/integration/test_books_round_trip.py`
- Modify: `CLAUDE.md` (Architecture diagram, path table, Agent → Journal / Trackers / new Books,
  Checkpointer, Persistence, Invariants, Configuration, Known defects: remove the draft-specific
  entries that no longer apply and add the behavior changes above), `README.md`,
  `docs/architecture*.svg`/`.png` only if the user wants them redrawn

**Interfaces:**
- Consumes everything above, over real gRPC: a records server on a random port with a temp DB,
  the chat server with the scripted fake Gemini (`router_handoff` to `books`, then a
  `propose_book` call, then `router_handoff` to `book_question` with `period=this_month`), and the
  orchestrator app through `httpx.AsyncClient` (cookie session, WebSocket for the turns).

- [ ] Write `test_book_round_trip_message_confirm_saved_asked_exact_answer`, with today pinned
  to 2026-12-11:
  1. Send "I finished Dune by Frank Herbert yesterday" over `/ws`. Expect `complete`, then
     `GET .../record-proposals` returns one book proposal, and `records.ListBooks` (called
     directly with the internal token) returns `[]`.
  2. `POST .../record-proposals/{pid}` `{decision: "save"}` → `status == "saved"`.
     `records.ListBooks` returns exactly one book: Dune, Frank Herbert, 2026-12-10.
  3. Send "Which books did I finish this month?". The `complete` text equals
     `"📚 1 book finished in 1–11 December 2026:\n- *Dune* by Frank Herbert (10 December 2026)"`.
  4. Repeat step 2's POST. It returns the same outcome and the records DB still holds one book.
- [ ] Run it: PASS. Then run the full backend tests, the frontend tests and the build.
- [ ] Live check with `RECORDS_BOOKS_ENABLED=1` and the Docker stack: do the same three steps in
  the browser, with screenshots of the card before and after Save and of the answer. Then turn
  the switch off, restart, and check that the tab and the router line are gone.
- [ ] Update `CLAUDE.md` and `README.md`. Commit: `docs: the records service and confirmation by
  interrupt`.
