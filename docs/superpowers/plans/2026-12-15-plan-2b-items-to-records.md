# Plan 2b: Notes, Memories and Tasks Move to Records Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Chat keeps only conversations. Notes, memories, tasks (with their vectors, embedding
jobs, reminders and push subscriptions) live in records. The web app runs the records port, and it
also handles the answers to journal, tracker and book cards, so chat calls no other service.

**Architecture:**
- Records gains three stores: items (notes and memories), tasks and pushes. It also takes over the
  turn-keyed create logic (`run_turn_create`), the lasting Undo cards (`reply_changes`, kept next
  to the items they undo) and a one-time, id-keeping import from chat's file.
- The orchestrator's ports and sidebar routes call records directly. The record-proposal logic
  (`record_proposals`, journal/tracker/book apply and card text) moves to `backend/orchestrator/`.
- Chat keeps:
  - conversations, attachments, checkpoints, turn seeds, turn markers;
  - delete-card confirmations, the web-search quota and journal-question state.

**Tech Stack:** Python 3.12, grpc.aio, SQLCipher, LangGraph, FastAPI.

**Spec:** the user's design of 2026-12-11 ("chat is responsible for chatting and replies; records
for extracting the information and saving it") as quoted in
[Plan 2](2026-12-11-records-service.md). Also the user's request of 2026-12-15: do Plan 2b,
fold in the records-port and card-answer move, and keep S3 backups in the services. Plan 3's
option-B scope note and its ledger say what is already done.

**Resuming:** the ledger is `.superpowers/sdd/2026-12-15-plan-2b-items-to-records/progress.md`.
Read it and `git log` first.
- Its first line names this plan. Every finished task has a `Task N: complete` line, and every
  green sub-step a `Task N: step k` line with its commit.
- Resume at the first step without one.
- Each commit leaves backend tests, frontend tests and the build green. Never commit red.

## Global Constraints

- **The browser sees no change.** Same routes, events, cards, words and error messages.
- **Ids are kept.** The import copies every row with its id, so links stay valid. These are links
  in lasting cards, retry records, task reminders and the browser's open items.
- **Every write that can be retried takes an idempotency key**, stored in records'
  `idempotency_keys`; a retry gets the first answer. Turn-keyed creates keep their exact keys
  (`turn:<hash>:<slot>`) and outcomes (`created`, returned as is, `changed_since`, revised as an
  update with `undo`).
- **Scope every query by `user_id`.** The user comes from the identity, never from arguments.
  Another user's id is `NOT_FOUND`.
- **Compare-and-set Undo:**
  - `expected` refuses with `FAILED_PRECONDITION` (HTTP 409) if the item differs, or if a task is
    done since.
  - A sidebar write sends no `expected`.
- **Lasting cards live in records** (user's decision of 2026-12-15). An item write drops its cards
  in the same transaction, as chat does today: no filtering when a chat loads. A reply's cards are
  stored after `SaveTurn`, keyed by `request_id`. The cards follow conversation changes: deleting a
  chat drops them, an edit moves them to the new reply, and a regenerate drops those of the
  replies it removes.
- **Deleted text leaves no trace in chat.** After a note, memory or task is deleted or cleared,
  chat drops that user's unparked checkpoints (`ForgetUnparked`) and lasting cards for it. Records
  blanks the text in its stored retry answers.
- **Destructive actions stay behind cards.** Deletes and delete-all still need a Delete press over
  a route the model cannot reach. Confirming is single use, and a retry deletes once.
- **No service calls another.**
- **Services import no outside client** (`test_services_import_no_outside_client`). S3 backup is
  the one exception, kept on purpose.
- **Never log user content.** Names, ids, counts and codes only.
- **One release of overlap.** Chat's old tables stay, unread, until the following release drops
  them (as Plan 2 did).

## Review Focus

1. **A live database with existing notes, tasks and vectors** imports once, ids intact, and is
   refused a second time. Pinned by Task 4's tests against an old-schema chat file.
2. **A reminder due during the switch** is sent once, not twice and not never. Pinned by Task 4:
   the import copies leases cleared and `sent` rows as sent.
3. **A regenerate after the switch,** of a turn whose creates were made before it, returns the same
   items rather than duplicates. Pinned by Task 4: it imports the turn-keyed retry records.
4. **A lasting Undo card for an item changed since** is gone on reload, because records dropped it
   in the write's own transaction. Pinned by Task 3's
   `test_item_write_drops_its_cards_in_the_same_transaction`.
5. **Two tabs answering one journal card** after the lock moves to the web app apply it once.
   Pinned by Task 6's `test_two_answers_to_one_card_apply_it_once`.

---

### Task 1: Records stores notes and memories

**Files:**
- Create: `backend/records/items.py` (items, `item_vectors`, `item_embedding_jobs`, keyword and
  vector search; port of `backend/chat/text_items.py` and `vectors.py`, `search_text.py`)
- Modify: `backend/proto/records.proto`, `backend/records/server.py`, `backend/records/store.py`
  (DDL)
- Test: `tests/records/test_items.py`

**Interfaces:**
- Produces these RPCs, all user-scoped unless marked:
  - `SaveItem(kind, title, content, key)`, `UpdateItem(kind, id, title, content, key,
    expected_json)`, `DeleteItem(kind, id, key)`, `ClearItems(kind, key)`, `ListItems(kind, limit,
    offset)`, `GetItem(kind, id)`.
  - `SearchItems(kind, keyword, query_vector, model, limit)`: hybrid when a vector is given, else
    keywords.
  - Embedding jobs: `ClaimEmbeddingJobs` and `FailEmbedding` (token-only), `StoreEmbedding`
    (user).
  - Item JSON carries the same fields chat's tools return today. A delete or clear answers with
    the deleted ids.
- `kind` is `note` or `memory`. Every query filters by `user_id` and `kind`.

- [ ] Write the failing tests:
  - `test_save_update_delete_round_trip_per_kind`
  - `test_update_with_stale_expected_is_failed_precondition`
  - `test_retried_key_returns_first_answer`
  - `test_search_is_hybrid_and_user_scoped`
  - `test_embedding_job_claim_store_fail` (copy the cases from `backend/chat/test_embedding_rpcs.py`)
  - `test_delete_blanks_text_in_stored_answers`
- [ ] Run `DATABASE_KEY=test-key uv run pytest tests/records/test_items.py`. Expected: FAIL (no
  such RPC).
- [ ] Implement by porting chat's SQL unchanged, plus `make proto`. Run it again. Expected: PASS.
- [ ] Run `DATABASE_KEY=test-key make test`. Expected: all pass. Commit
  `feat(records): notes and memories`.

### Task 2: Records stores tasks, reminders and push subscriptions

**Files:**
- Create: `backend/records/tasks.py` (tasks, `task_reminders`, `push_subscriptions`; port of the
  task and push parts of `backend/chat/db.py`)
- Modify: `records.proto`, `server.py`, `store.py`
- Test: `tests/records/test_tasks.py`

**Interfaces:**
- Produces:
  - `CreateTask(title, due_at_local, key)` and `CreateTasks(entries, key_prefix)` (at most 50,
    each its own transaction and key).
  - `UpdateTask(id, title, due_at_local, keep_deadline, key, expected_json)`.
  - `CompleteTask(id, key)`, `ReopenTask(id, key)`, `DeleteTask(id, key)`, `ClearTasks(key)`,
    `ListTasks()`, `GetTask(id)`.
  - `SavePushSubscription`, `DeletePushSubscription`.
  - `ClaimDueReminders` and `AckReminder`: token-only, same messages as chat's today. Ack deletes
    only the task owner's subscriptions.
- The user's timezone comes from `x-user-tz`. Date-only deadlines mean 9:00 AM there; reminders
  fire 15 minutes before.

- [ ] Write the failing tests:
  - `test_task_deadline_in_user_timezone_and_reminder_queued`
  - `test_reopen_requeues_only_a_future_reminder`
  - `test_update_task_stale_expected_or_done_is_failed_precondition`
  - `test_create_tasks_bulk_limit_50_and_per_entry_keys`
  - `test_claim_ack_and_gone_subscription` (copy from `tests/orchestrator/test_reminders_worker.py`)
- [ ] Run, expect FAIL. Implement by porting. Run, expect PASS. Run `make test`.
- [ ] Commit `feat(records): tasks, reminders and push subscriptions`.

### Task 3: Turn-keyed creates and lasting cards in records

**Files:**
- Create: `backend/records/turn_creates.py` (port of `db.run_turn_create` and its helpers)
- Modify: `records.proto`, `server.py`
- Test: `tests/records/test_turn_creates.py` (port the cases of `backend/chat/test_turn_creates.py`
  that test the decision)

**Interfaces:**
- Consumes the Task 1 and Task 2 stores.
- Produces `TurnCreate(kind: note|memory|task, key, fields_json, claimed: repeated (operation,
  id)) -> outcome, item_json, used_key, claimed`. Outcomes are as today (Global Constraints).
- Produces the lasting cards. `reply_changes` moves here, with `conversation_id` and `message_id`
  as plain numbers (no foreign key; records calls nobody). The RPCs:
  - `StoreReplyChanges(conversation_id, message_id, cards_json, key)`: one per item, the newest
    wins, kept only if the item still equals `undo.after`.
  - `ListReplyChanges(conversation_id) -> map message_id -> cards`. A corrupt row is skipped with
    a WARNING.
  - `MoveReplyChanges(conversation_id, from_message_ids, to_message_id, key)`.
  - `DropReplyChanges(conversation_id, message_ids | all)`.
- Every item write (update, delete, clear, complete, reopen, a turn create's revision) drops that
  item's rows in its own transaction (port of `db.drop_reply_changes`).
- The anchor and seed stay in chat (`turn_seed`), and the key arrives built.

- [ ] Write the failing tests:
  - `test_same_slot_same_values_returns_item`
  - `test_changed_since_returns_current_values`
  - `test_reworded_rerun_revises_with_undo`
  - `test_claimed_item_is_not_returned_twice`
  - `test_deleted_item_drops_its_turn_keys`
  - `test_item_write_drops_its_cards_in_the_same_transaction` (Review Focus 4; one per write kind)
  - `test_store_reply_changes_retry_stores_once_and_newest_wins`
  - `test_move_and_drop_reply_changes`
- [ ] Run, expect FAIL. Port. Run, expect PASS. Run `make test`.
- [ ] Commit `feat(records): turn-keyed creates and lasting cards`.

### Task 4: One-time import from chat

**Files:**
- Modify: `backend/records/legacy_import.py` (a second, separately guarded batch `chat-items`),
  `scripts/migrate_records.py`, `backend/records/main.py`
- Test: `tests/records/test_items_import.py`

**Interfaces:**
- `import_items(conn, source_path) -> dict[str, int]` (rows copied per table).
- It copies, keeping ids:
  - items, `item_vectors`, `item_embedding_jobs`;
  - tasks, `task_reminders` (leases cleared), `push_subscriptions`;
  - the `api_idempotency` rows whose operation is a note, memory or task write (turn keys
    included);
  - `reply_changes`.
- Its own marker row refuses a second run, even though the journal import already ran.
- `RECORDS_IMPORT_FROM` runs it at start, like the journal batch.

- [ ] Write the failing tests:
  - `test_import_keeps_ids_and_vectors` (an old-schema chat file built with chat's `init_db` and
    rows written through chat's functions)
  - `test_second_import_is_refused`
  - `test_due_reminder_imported_is_sent_once` (Review Focus 2)
  - `test_regenerate_after_import_returns_the_same_items` (Review Focus 3)
  - `test_import_runs_even_after_the_journal_batch`
- [ ] Run, expect FAIL. Implement. Run, expect PASS. Run `make test`.
- [ ] Run against a copy of the Docker volume's `app.db`, never the live file. Record the row
  counts in the ledger.
- [ ] Commit `feat(records): import notes, memories and tasks from chat`.

### Task 5: The web app uses records for items and tasks

**Files:**
- Modify:
  - `backend/orchestrator/llm_ports.py`: `RemoteData` item and task methods call records. The
    `*_request` and `run_turn_create` methods become `TurnCreate`. `turn_seed`,
    `reserve_web_search`, `clear_card_request`, `user_timezone` and journal-question state stay
    on chat.
  - `notes.py`, `memories.py`, `tasks.py`, `reminders.py` (sidebar and push routes call records)
  - `embeddings_worker.py` and `reminders_worker.py`: their stubs point to records
  - `conversations.py`: `GET /api/conversations/{id}` joins chat's messages with records'
    `ListReplyChanges` by message id
  - `turns.py`: after `SaveTurn` answers `saved` with the reply's message id, the turn calls
    `StoreReplyChanges` (key `cards:<request_id>`). Edit and regenerate call `MoveReplyChanges` /
    `DropReplyChanges` with the message ids `SaveTurn` reports removed. Deleting a conversation
    calls `DropReplyChanges(all)`.
  - `clear_cards` routes: chat `ClaimClearCard` returns the action, scope and key without
    consuming it. Then records clears with key `clear:<card>`. Then chat `FinishClearCard` and
    `ForgetUnparked`.
  - `backend/chat/chat_service.py` and `chat.proto`: delete the note, memory, task, push,
    embedding and reminder RPCs, and `CallData`'s item methods.
- Test:
  - `tests/orchestrator/test_items_routes.py`
  - `test_a_saved_reply_keeps_its_cards_after_reload`
  - `test_edit_moves_cards_and_regenerate_drops_removed_replies_cards`
  - `test_deleting_a_conversation_drops_its_cards`
  - `test_delete_card_retry_deletes_once`
  - `test_deleting_a_note_forgets_unparked_checkpoints`
  - the ported `backend/chat/test_turn_creates.py`, `test_reply_changes.py`,
    `test_clear_cards.py`, `test_bulk_tasks.py`

**Interfaces:**
- Consumes Tasks 1 to 3.
- Produces: `SaveTurn` additionally answers `message_id` (the saved reply) and
  `removed_message_ids`. Chat stops storing cards.
- Produces these chat RPCs:
  - `ClaimClearCard(conversation_id, action, scope) -> key, action, scope`
  - `FinishClearCard(conversation_id, action, scope)`
  - `ForgetUnparked()`, for the identity's user

**Sub-steps (each a green commit):**
- **5a: done.** Chat RPCs: `SaveTurn` answers `message_id` and `removed_message_ids`;
  `ClaimClearCard`, `FinishClearCard` and `ForgetUnparked`.
- **5b: the web app switches data.**
  - `RemoteData` item and task methods call records (a sync records stub in `TurnRunner`).
  - `run_turn_create` calls `TurnCreate`, with the identity's timezone.
  - `turns.py` stores cards after `SaveTurn`: `StoreReplyChanges(key "cards:<request_id>")`, then
    `MoveReplyChanges` for an edit or `DropReplyChanges` for a regenerate's
    `removed_message_ids`. These are moved out of the `change_cards_json` chat stored.
  - `GET /api/conversations/{id}` takes `change_cards` from records' `ListReplyChanges` (int
    keys). `DELETE /api/conversations/{id}` also calls `DropReplyChanges(all)`.
  - The notes, memories, tasks and push routes call records. A missing item (`found: false`)
    is 404.
  - The embedding and reminder workers use the records stubs.
  - Delete cards for `clear_notes|clear_memories|clear_tasks|delete_note|delete_memory|delete_task`:
    1. `ClaimClearCard` gives the key.
    2. Records `Clear*`/`Delete*` runs with key `clear:<key>`.
    3. `FinishClearCard`, then `ForgetUnparked`.

    The journal and tracker actions keep chat's `ConfirmClearCard` until Task 6.
  - Card listing: `ListClearCards` in chat still counts notes, memories and tasks from chat's
    tables. In 5b the web app fills `count`/`title` for those actions from records
    (`ListItems total_count`, `ListTasks`, `GetItem`/`GetTask`) and drops a single-delete card
    whose item is gone.
- **5c: delete chat's item RPCs.** Delete `CallData`'s item methods and port the tests listed
  above.

- [ ] Write the failing tests above. Run, expect FAIL.
- [ ] Switch the ports and routes. Run the orchestrator and records suites.
- [ ] Delete chat's item RPCs and port their tests. Run `make test`, `cd frontend && npm test` and
  `npm run build`: PASS.
- [ ] Commit `refactor: notes, memories and tasks are served by records`. The commit body says
  that deployers run Task 4's import first.

### Task 6: Card answers and the records port move to the web app

**Files:**
- Create:
  - `backend/orchestrator/proposals.py`: port of `backend/chat/record_proposals.py`, using
    `RpcCheckpointSaver` and a per-thread lock in the web app. Turn markers are read through chat
    `GetTurnMarker` and set through `GetTurnContext`, as now.
  - `backend/orchestrator/record_logic.py`: the apply, validate and card-text parts of
    `backend/chat/journal.py`, `trackers.py` and `books.py`, over records stubs.
- Modify:
  - `llm_ports.py`: `RemoteRecords` calls records directly
  - `record_proposals.py` routes and `turns.py`: the typed answer runs locally
  - chat: delete `ListRecordProposals`, `ResolveRecordProposal`, `TypedAnswer`, `CallData`'s
    records methods, `records_client.py`, `llm_records.py` and the apply parts of
    `journal.py`/`trackers.py`/`books.py`
  - `tests/test_layout.py`: `backend.chat` imports no `records_pb2_grpc`
- Test:
  - `tests/orchestrator/test_proposals.py`: the ported `test_journal_confirm.py`,
    `test_tracker_confirm.py`, `test_tracker_delete.py`, plus
    `test_two_answers_to_one_card_apply_it_once` (Review Focus 5)
  - the marker tests from `backend/chat/test_turn_rpcs.py`

**Interfaces:**
- Produces:
  - `proposals.list_pending(who, conversation_id)`, `proposals.resolve(who, conversation_id,
    proposal_id, decision, edits, request_id="")`, `proposals.typed_answer(...)`,
    `proposals.end_turn(...)`
  - chat `GetTurnMarker(conversation_id) -> request_id, started_at, kind` and
    `ClearJournalQuestions()`
- The marker rules are unchanged (CLAUDE.md, Record proposals).

- [ ] Write the failing tests. Run, expect FAIL.
- [ ] Port. Run `make test`, frontend tests and the build: PASS.
- [ ] Commit `refactor: card answers and the records port run in the web app`.

### Task 7: Chat keeps only conversations; docs and checks

**Files:**
- Modify:
  - `backend/chat/db.py` and `text_items.py`: delete the code for moved tables, keeping the
    tables unread until the next release
  - `compose.yaml` and `render.yaml`: chat loses `RECORDS_TARGET` and `GEMINI_EMBEDDING_MODEL`
  - `CLAUDE.md`: Project overview, Architecture, Agent, Persistence, Invariants, Configuration,
    Known defects
  - README
- Test:
  - `tests/test_layout.py`: `test_chat_has_no_sql_on_item_tables`,
    `test_chat_calls_no_other_service`

- [ ] Write the failing layout tests. Run, expect FAIL. Delete the dead code. Run, expect PASS.
- [ ] Run `make test`, frontend tests and the build: PASS.
- [ ] Run `scripts/evaluate_agents.py run --label plan2b --core --repeats 1`, with a local records
  service on a scratch database and `BACKUP_S3_BUCKET=` and `RECORDS_IMPORT_FROM=` forced empty.
  Expected: 14/14.
- [ ] Commit `docs: chat keeps only conversations`.
