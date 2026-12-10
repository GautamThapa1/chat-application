# Duplicate Creates, Late Stop, Hidden Regeneration Failure: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the first three entries of "Known defects and debt" in CLAUDE.md: (1) resend/edit/regenerate making a second item, (2) a Stop that lands during the final save keeping the full reply, (3) a regeneration that fails while the page is closed coming back with no notice.

**Architecture:**
1. Creates are keyed on the turn and a *slot* (the Nth create of that tool in the turn) instead of on the exact arguments. A rerun of the same turn with new wording revises the item it made before instead of adding one. A resend of the exact prompt right after a stopped reply reuses the stopped turn's slots.
2. Stop first *claims* the request in the database (new `ClaimStop` RPC), then cancels the stream. The service's final save sees the claim and saves nothing, so the partial text the user saw wins. If the full reply committed first, the claim says so and the stream is left to finish normally.
3. The orchestrator remembers a failed reply for 15 minutes. `sync` returns it, the browser shows the same notice it shows live, then acknowledges it.

**Tech Stack:** Python 3.12, grpc.aio, SQLCipher, FastAPI, React store (`chatStore.js`), pytest, vitest.

**Spec:** CLAUDE.md, "Known defects and debt", entries 1–3, plus the "Chat pipeline: Saving" section, which describes the current Stop behaviour.

## Global Constraints

- Tests first: a failing test, then the code (CLAUDE.md Conventions).
- Never log user content: no prompts, titles or exception messages. Log `type(exc).__name__`, ids and counts only.
- Only the service touches the database. The orchestrator imports nothing from `backend.service`.
- RPC auth is default-deny. `ClaimStop` is unary and authenticated, so it must **not** be added to the public list.
- Never reuse proto field numbers. Run `make proto` after editing `chat.proto`, and never hand-edit `backend/generated/`.
- Schema changes go in `init_db()` and must handle an existing database (`ALTER TABLE ... ADD COLUMN`). Test against an old schema.
- Commits: `type(scope): summary`, a body wrapped at ~72 chars, one logical change per commit, straight to `main`. Do not push.
- Before finishing: `DATABASE_KEY=test-key make test`, `cd frontend && npm test`, `cd frontend && npm run build`.

## Review Focus

- **Stop pressed twice, or in two tabs:** the second claim must answer `claimed` again and must not cancel a save in progress (`GenerationHub.cancel` already guards with `gen.stopping`; keep it). Test in Task 3.
- **The service stream ends quietly after a claimed Stop** (no `completed`, no `error`, because the save raised `ReplyStopped`): the orchestrator must treat this as stopped and save the partial. It must not report "Chat stream ended without a result". Test in Task 3.
- **A regenerated turn creates the same items in a different order:** slot 1 is revised to item B and slot 2 makes a new item A. The contents end up right with no duplicate; ids may swap. Test in Task 1.
- **The model calls the same create twice in one turn:** today the identical arguments give the same key and one item. Slots must keep that, so the same arguments within one turn reuse their first slot. Test in Task 1.
- **A new message starts in a conversation that has an unseen failure:** the old failure is dropped, so its notice can't appear on top of the new reply. Test in Task 5.

---

### Task 1: Creates keyed on turn slots; a rerun revises its own item

**Files:**
- Modify: `backend/service/turn_control.py` (fields on `TurnControl`)
- Modify: `backend/service/gemini_chat.py` (`_create_key` ~line 839, its callers ~945 and ~1109)
- Modify: `backend/service/db.py` (`run_idempotent_request` ~line 1395; new `revise_turn_create`)
- Test: `backend/service/test_turn_creates.py` (new)

**Interfaces:**
- Produces: `TurnControl.create_slots: dict[str, int]` (tool → creates used so far), `TurnControl.create_keys: dict[str, str]` (canonical `[name, args]` JSON → key already used this turn), and `TurnControl.create_anchor: int | None` (defaults to `None`, meaning "use `turn_anchor`"; set in Task 4).
- Produces: `_create_key(name: str, args: dict, control: TurnControl) -> str`, which keeps its signature. It now hashes `[conversation_id, control.create_anchor if not None else turn_anchor, name, slot]`. `create_tasks` entries use name `"create_task"` and share its slots.
- Produces: `db.revise_turn_create(conn, operation: str, user_id: int, stored: dict, payload: dict) -> dict | None`. It updates the item `stored["id"]` to the payload's values and returns a response with the same keys the create stored. It returns `None` if the item no longer exists. `operation` is one of `save_note`, `save_memory`, `create_task`.

- [ ] **Step 1: Write the failing tests** in `test_turn_creates.py`, using a temporary database (copy the fixture from `test_late_stop.py`). Call `gemini_chat.dispatch_tool_call` with a `TurnControl(conversation_id=c, turn_anchor=a)`, and use a fresh `TurnControl` with the same anchor to stand for a rerun.
  - `test_rerun_with_new_wording_revises_the_note`: run 1 `save_note(title="Milk", content="buy milk")`, run 2 `save_note(title="Milk list", content="buy oat milk")` → `db.list_notes` has exactly 1 note, titled `"Milk list"`, with the same id as run 1.
  - `test_rerun_revises_the_task_title_and_deadline`: same for `create_task`, with a changed `due_at_local` → 1 task with the new title and deadline.
  - `test_rerun_with_new_wording_revises_the_memory`.
  - `test_undone_item_comes_back_with_the_new_wording`: run 1 creates, the item is deleted through `db.delete_note_idempotent`, run 2 → 1 note with run 2's text.
  - `test_second_create_in_one_turn_is_a_new_item`: two different `save_note` calls in one turn → 2 notes.
  - `test_same_create_twice_in_one_turn_makes_one_item`: identical calls in one turn → 1 note, both results with the same id.
  - `test_rerun_in_a_different_order_leaves_no_duplicate`: run 1 notes A, B; run 2 notes B, A → 2 notes, titles `{A, B}`.
  - `test_bulk_rerun_revises_in_order`: run 1 `create_tasks([t1, t2])`, run 2 `create_tasks([t1', t2'])` → 2 tasks with titles t1', t2'.
  - `test_another_anchor_makes_a_new_item`: the same call with `turn_anchor=a+1` → 2 notes.

- [ ] **Step 2: Run them and check they fail**
  Run: `DATABASE_KEY=test-key uv run pytest backend/service/test_turn_creates.py -v`
  Expected: the rerun, order and undo tests fail with 2 notes or `IdempotencyConflict`; the others may pass.

- [ ] **Step 3: Implement.**
  - In `_create_key`, look up `create_keys[canonical]` first. Otherwise take `slot = create_slots.get(name, 0)`, increment it, store the key in `create_keys`, and return it.
  - In `run_idempotent_request`, when a `completed` row exists with a different `payload_hash` **and** the key starts with `TURN_KEY_PREFIX` **and** `row["operation"] == operation`, call `revise_turn_create` in the same `BEGIN IMMEDIATE` transaction. If it returns a dict, rewrite the row's `payload_hash` and `response_json` and return it. If it returns `None`, run `execute(conn)` and store it as for a new key. Every other mismatch still raises `IdempotencyConflict`.
  - `revise_turn_create` uses `text_items.update_in_transaction` for notes and memories, and `edit_task_in_transaction` for tasks (it re-queues the reminder). The item keeps its id, so Undo on run 1's card still deletes the right item.

- [ ] **Step 4: Run them and check they pass, plus the existing create and regenerate tests**
  Run: `DATABASE_KEY=test-key uv run pytest backend/service/test_turn_creates.py backend/service/test_bulk_tasks.py backend/service/test_chat_stream.py tests/orchestrator/test_websocket.py -q`
  Expected: all pass.

- [ ] **Step 5: Commit** `fix(tools): a rerun turn revises the items it made, not adds new ones`. The body should say: creates are keyed on the turn slot, not the arguments; an identical call in one turn still makes one item; there is no schema change.

### Task 2: `ClaimStop` RPC; a claimed Stop blocks the full reply's save

**Files:**
- Modify: `backend/proto/chat.proto`, then `make proto`
- Modify: `backend/service/db.py` (new `claim_stop`; `save_conversation` ~line 1225; `replace_assistant_response`; `replace_edited_turn` ~line 1015; `save_stopped_draft`)
- Modify: `backend/service/chat_service.py` (new `ClaimStop` handler; the `SaveConversation` handler passes `stop_save=True`)
- Test: `backend/service/test_late_stop.py`, `backend/service/test_stopped_drafts.py`

**Interfaces:**
- Produces: `rpc ClaimStop(ClaimStopRequest) returns (ClaimStopResponse)`. `ClaimStopRequest { <conversation id type used by SaveConversationRequest> conversation_id = 1; string request_id = 2; }`, `ClaimStopResponse { string outcome = 1; }`. `outcome` is `"claimed"` or `"already_completed"`. An unknown conversation is `NOT_FOUND`, and a blank or overlong `request_id` is `INVALID_ARGUMENT` (`_require_within_limits`).
- Produces: `db.claim_stop(user_id: int, conversation_id: int, request_id: str) -> str`. It inserts a `conversation_response_requests` row with `kind = 'stopping'`. An existing `'reply'` row gives `"already_completed"`; an existing `'stopping'`, `'stopped'` or `'draft'` row gives `"claimed"`.
- Produces: `db.save_conversation(..., stop_save: bool = False)`. The kind of the saved claim is now `'stopped'` when `stop_save` is true (Task 4 reads it).

- [ ] **Step 1: Write the failing tests** in `test_late_stop.py`:
  - `test_claimed_stop_blocks_the_full_reply`: `claim_stop == "claimed"`, then `save(chat, "partial and the rest")` raises `db.ReplyStopped`, then `db.save_conversation(..., "partial", "r1", stop_save=True) == "saved"`, and `replies(chat) == ["partial"]`.
  - `test_claim_after_the_full_reply_says_completed`: save the full reply, then `claim_stop == "already_completed"`.
  - `test_claiming_twice_is_still_claimed`.

  In `test_stopped_drafts.py`:
  - `test_claimed_stop_blocks_regenerate_and_edit`: after `claim_stop`, `replace_assistant_response` and `replace_edited_turn` raise `ReplyStopped`, and `save_stopped_draft` returns `"saved"`.

  Plus one gRPC test, next to the existing servicer tests that use `grpc_test_support.py`: `ClaimStop` with no session is `UNAUTHENTICATED`, and with a session returns `claimed`.

- [ ] **Step 2: Run them and check they fail**: `DATABASE_KEY=test-key uv run pytest backend/service/test_late_stop.py backend/service/test_stopped_drafts.py -v`. Expected: `AttributeError: claim_stop`.

- [ ] **Step 3: Implement.** The three service-side saves raise `ReplyStopped` on kind `'stopping'`. `save_conversation(stop_save=True)` and `save_stopped_draft` treat `'stopping'` as their own claim: they save, then set the kind to `'stopped'` or `'draft'`. `chat_service` already ends quietly on `ReplyStopped` (~line 524), so it needs no change there. Log `ClaimStop` outcomes as one INFO line with ids only.

- [ ] **Step 4: Run them and check they pass**, and check that `make proto` leaves no diff: `make proto && git status --short backend/generated` shows only the files you committed.

- [ ] **Step 5: Commit** `feat(stop): claim a stopped request before the reply saves`. The body should name the new RPC, the new `'stopping'` and `'stopped'` kinds, and say there is no schema change (the `kind` is free text).

### Task 3: The orchestrator claims, then cancels

**Files:**
- Modify: `backend/orchestrator/websocket.py` (`GenerationHub.cancel` ~line 173, the `"cancel"` frame ~line 437, the stream loop's "no terminal" branch ~line 365)
- Test: `tests/orchestrator/test_websocket.py`

**Interfaces:**
- Consumes: `stub.ClaimStop` from Task 2.
- Produces: `async def GenerationHub.stop(self, user_id: int, request_id: object, conversation_id: object, stub) -> None`. `_CLAIM_STOP_TIMEOUT_SECONDS = 2`. The `"cancel"` frame runs it as a task the hub keeps a reference to, so the socket loop keeps reading frames.

- [ ] **Step 1: Write the failing tests** with the fake stub the file already uses:
  - `test_stop_claims_before_cancelling`: the fake records the call order, and `ClaimStop` comes before the stream is cancelled; then `SaveConversation` is called with the streamed partial, and the browser gets `cancelled`.
  - `test_stop_after_the_reply_saved_lets_it_complete`: `ClaimStop` returns `already_completed`, the stream is **not** cancelled, the browser gets `complete`, and `SaveConversation` is never called.
  - `test_stop_still_cancels_when_the_claim_fails`: `ClaimStop` raises, so the old behaviour stays (cancel, then save the partial).
  - `test_stream_ending_quietly_after_a_claimed_stop_saves_the_partial`: after the claim, the fake stream ends with no terminal event; the browser gets `cancelled`, not `error`.
  - `test_second_stop_does_not_claim_again`.

- [ ] **Step 2: Run them and check they fail**: `DATABASE_KEY=test-key uv run pytest tests/orchestrator/test_websocket.py -k stop -v`.

- [ ] **Step 3: Implement** `GenerationHub.stop`. It returns at once if there is no generation or `gen.stopping` is set. Otherwise it sets `gen.stopping`, awaits `ClaimStop` (on any exception it logs a WARNING with the type name and falls through), and leaves the task running on `already_completed`. Otherwise it calls `gen.task.cancel()`. Keep the sync `cancel` for the cancel itself. In the stream loop, if `gen.stopping` is set and the stream ended without a terminal event, take the same path as a cancel.

- [ ] **Step 4: Run them and check they pass**, then the whole orchestrator suite: `DATABASE_KEY=test-key uv run pytest tests/orchestrator -q`.

- [ ] **Step 5: Commit** `fix(stop): a Stop during the final save keeps the stopped text`.

### Task 4: Resending the exact prompt after a stopped reply reuses its slots

**Files:**
- Modify: `backend/service/db.py` (`init_db`: add a nullable `user_message_id INTEGER` to `conversation_response_requests`; `save_conversation(stop_save=True)` fills it in; new `create_anchor`)
- Modify: `backend/service/chat_service.py` (`_prepare_turn` ~line 84 sets `control.create_anchor` for mode `message`)
- Test: `backend/service/test_turn_creates.py`, plus an old-schema test in `backend/service/test_db.py`

**Interfaces:**
- Consumes: kind `'stopped'` (Task 2) and `TurnControl.create_anchor` (Task 1).
- Produces: `db.create_anchor(user_id: int, conversation_id: int, message: str, turn_anchor: int) -> int`. It returns the stopped turn's anchor (the largest message id below U, or 0) when **all** of these hold: the conversation's last two messages are user U and then assistant; `U.content == message`; `message.strip()` is not blank; and a `'stopped'` claim row has `user_message_id = U.id`. Otherwise it returns `turn_anchor`.

- [ ] **Step 1: Write the failing tests:**
  - `test_resending_a_stopped_prompt_revises_its_items`: turn 1 saves a note and is stopped (`stop_save=True`); a new message with the same text and `create_anchor` from `db.create_anchor` saves a reworded note → 1 note.
  - `test_another_message_after_a_stop_makes_new_items`.
  - `test_resend_after_a_finished_reply_makes_new_items` (asking twice on purpose).
  - `test_old_requests_table_gains_user_message_id`: build the table without the column, run `init_db`, and the rows are kept.

- [ ] **Step 2: Run them and check they fail.**
- [ ] **Step 3: Implement** as in the interface above. Journal and tracker drafts keep using `turn_anchor`; only creates read `create_anchor`.
- [ ] **Step 4: Run them and check they pass**: `DATABASE_KEY=test-key uv run pytest backend/service/test_turn_creates.py backend/service/test_db.py -q`.
- [ ] **Step 5: Commit** `fix(tools): resending a stopped prompt does not repeat its items`. The body should note the schema change (new nullable column, added in place).

### Task 5: The orchestrator remembers failed replies; `sync` returns them

**Files:**
- Modify: `backend/orchestrator/websocket.py` (`GenerationHub`, the `finally` at ~line 377, `active_event` ~line 142, a new frame)
- Test: `tests/orchestrator/test_websocket.py`

**Interfaces:**
- Produces: `GenerationHub.record_failure(gen: Generation, error: str) -> None`, which keeps one per `(user_id, conversation_id)` with `_FAILURE_TTL_SECONDS = 900`. `start()` drops the record for that conversation.
- Produces: the `active` event gains `"failed": [{"conversation_id", "request_id", "mode", "prompt", "message_id", "assistant_message_id", "error", "tool_results"}]`, with expired records left out.
- Produces: the frame `{"type": "seen_failure", "request_id": str}` drops that user's record. It is handled before the rate limit, like `ping`.

- [ ] **Step 1: Write the failing tests:**
  - `test_failed_regeneration_is_listed_on_sync`: the fake stream errors with no socket connected, and the next `sync` returns `failed` with `mode: "regenerate"` and the generic error.
  - `test_seen_failure_drops_it`.
  - `test_new_generation_drops_the_old_failure`.
  - `test_failure_expires` (patch the clock).
  - `test_cancelled_and_completed_are_not_recorded`.
- [ ] **Step 2: Run them and check they fail.**
- [ ] **Step 3: Implement.** Record the failure only when `terminal[0] == "error"`. Never log the prompt.
- [ ] **Step 4: Run them and check they pass**: `DATABASE_KEY=test-key uv run pytest tests/orchestrator/test_websocket.py -q`.
- [ ] **Step 5: Commit** `feat(ws): keep a failed reply's error for the next sync`.

### Task 6: The browser shows a failure it missed

**Files:**
- Modify: `frontend/src/chatStore.js` (`reconcileActive` ~line 1286, `failGeneration` ~line 1340, the `"error"` case ~line 1272)
- Test: `frontend/src/App.test.jsx`

**Interfaces:**
- Consumes: `active.failed` and the `seen_failure` frame from Task 5.
- Produces: `failGeneration(conversationId, error, gen = chatState(conversationId).generation)`. A missed failure passes a `gen` built from the record, so the notice, the "previous answer was kept" line, the returned prompt and the reopened edit all come from one place.

- [ ] **Step 1: Write the failing tests:**
  - `"a regeneration that failed while the page was closed shows its error on load"`: boot, the socket's first `active` event carries a `failed` regenerate → the chat notice includes `"The previous answer was kept."` and the socket sent `{type: "seen_failure", request_id}`.
  - `"a missed failed message puts its text back in the input"`.
  - `"a live error also sends seen_failure"`.
  - `"a missed failure for a conversation that is running again is ignored"` (the same conversation is also in `generations`).
- [ ] **Step 2: Run them and check they fail**: `cd frontend && npx vitest run -t "failed while the page was closed"`.
- [ ] **Step 3: Implement.** For each `failed` item whose conversation is not in `generations`, call `failGeneration` with the built `gen`, then `wsSend({type: "seen_failure", request_id})`. Send the same frame from the live `"error"` case.
- [ ] **Step 4: Run them and check they pass**: `cd frontend && npm test && npm run build`.
- [ ] **Step 5: Commit** `fix(chat): show a reply's error even if the page missed it`.

### Task 7: Update CLAUDE.md

**Files:** Modify: `CLAUDE.md`

- [ ] **Step 1:** In "Chat pipeline: Saving", describe the Stop claim (`ClaimStop`, kinds `stopping`/`stopped`, a claim that loses to a finished save lets the reply complete). In "Agent: Context and memory" or the Invariants, describe slot keys (`create_slots`, `create_anchor`).
- [ ] **Step 2:** In "Known defects and debt", delete the three entries and add what remains:
  - A rerun that makes *fewer* items keeps the extras.
  - Resending after a finished reply makes new items, on purpose.
  - A failure record is lost if the web app restarts.
  - An orchestrator crash between the claim and the save still loses the partial text.
  Add the `ClaimStop` RPC and `seen_failure` frame to the pipeline steps.
- [ ] **Step 3:** Run the full checks: `DATABASE_KEY=test-key make test`, `cd frontend && npm test && npm run build`. Expected: all pass.
- [ ] **Step 4: Commit** `docs: Stop claims, turn slot keys and missed failures`.
