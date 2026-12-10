# Safe Repeat Cards and Lasting Change Cards: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix two defects left by the retry, Stop and regenerate fixes (plan `2026-12-10-retry-stop-regen-fixes.md`):
- **(A)** A repeated create returns the values it stored. If the user has since edited or ticked the item, the card shows stale text, and its Undo deletes the user's edited item.
- **(B)** A change a reply makes to an existing item (an update tool, or a rerun that revises its own item) has an Undo card only while the page holds the live `tool_result`. A reply that finishes while the tab is closed, or any reload, loses the card, and with it the only way to undo the change.

**Architecture:**
- **(A)** When the repeat path in `db.run_turn_create` finds the item changed since it was stored, it returns the item's current values and marks the result. The model reads the real values, and the browser shows the card without Undo.
- **(B)** Changes with an `undo` are saved with the reply that made them, in a new table `reply_changes`, in the same transaction as the reply. They are listed with the conversation's messages and shown under that message with the existing `UndoCard`.
  - A change row is dropped as soon as its item changes again (Undo included) or is deleted. A lasting card therefore only ever offers to undo the reply's own change.
  - A regeneration moves the replaced reply's change rows onto the new reply.

**Tech Stack:** Python 3.12 (SQLCipher, grpc.aio), FastAPI, React store (`chatStore.js`), pytest, vitest.

**Spec:** The final-review findings ledgered in `.superpowers/sdd/2026-12-10-retry-stop-regen-fixes/progress.md` ("exact repeat returns stale stored response…", "a regenerate finishing after the tab closed can revise an item with no card shown"), and CLAUDE.md "Design consistency" (a reversible action shows a card with Undo).

## Global Constraints

- Tests first (CLAUDE.md Conventions). Commit straight to `main`, one logical change per commit, `type(scope): summary` plus a wrapped body. Do not push.
- Never log user content. Scope every query by `user_id`.
- Only the service touches the database. Schema changes go in `init_db()` and must work on an existing database.
- Proto: never reuse field numbers; run `make proto`; never hand-edit `backend/generated/`.
- Cards are `pending-card` articles from `draftParts.jsx`. Reuse `UndoCard` and the existing words (Undo, Edit). Never invent a label.
- Data a card needs but the model does not goes in `ToolExecutionResult.browser`, never in the model's result.
- Before finishing: `DATABASE_KEY=test-key make test`, `cd frontend && npm test`, `cd frontend && npm run build`. Check the cards in the running app with screenshots.

## Review Focus

- **Reload right after a reply finishes:** the live card and the lasting card for the same change must not both show. Test in Task 4.
- **Undo on a lasting card, then reload:** the card is gone, because Undo changed the item and its row was dropped. Test in Tasks 2 and 4.
- **The user edits the item in the sidebar after the reply:** the lasting card disappears and never offers to write back the old values. Test in Task 2.
- **Regenerate replaces a reply that had a change card:** the card moves to the new reply, not lost. A failed or stopped regenerate leaves it where it was. Test in Task 2.
- **Another user's conversation id:** listing never returns another user's change rows. Test in Task 3.

---

### Task 1: A repeat whose item the user changed returns the current values and offers no Undo

**Files:**
- Modify: `backend/service/db.py` (`run_turn_create`, the two "repeated" returns at ~1698-1712; `_unchanged_since` ~1612)
- Modify: `backend/service/gemini_chat.py` (where the `"repeated"` outcome becomes a result, ~1367)
- Modify: `frontend/src/components/SavedCard.jsx`, `frontend/src/chatStore.js` (`isSavedResult` ~143 if needed)
- Test: `backend/service/test_turn_creates.py`, `frontend/src/App.test.jsx`

**Interfaces:**
- Produces: `run_turn_create` gives outcome `"repeated"` with a response built from the item's **current** row, in the same shape the create stores, whenever `_unchanged_since(operation, stored, current)` is false. The stored `response_json` is left as it is.
- Produces: the browser field `changed_since: true` in `ToolExecutionResult.browser` for such a result. The model's result carries only the current values.
- Produces: `SavedCard` shows Edit, starting from the current values, but no Undo when `item.result.changed_since` is set. Its label stays the tool's own.

- [ ] **Step 1: Write the failing tests**
  - `test_repeat_after_a_sidebar_edit_returns_the_edited_note`: a turn saves note "Milk"; the user edits it via `db.update_note`; a rerun with identical args returns outcome `"repeated"`, the edited title and content, and `browser["changed_since"] is True`.
  - `test_repeat_of_a_ticked_task_returns_it_done`: create a task, tick it done (`db.complete_task`), rerun → the result has `completed: true` and `changed_since`.
  - `test_repeat_of_an_unchanged_item_has_no_flag`: rerun with no edit → no `changed_since`.
  - vitest `"a repeated item the user changed shows no Undo"`: a `tool_result` for `save_note` with `changed_since: true` → the card has an Edit button and no Undo button, and shows the edited text.
- [ ] **Step 2: Run them and check they fail**: `DATABASE_KEY=test-key uv run pytest backend/service/test_turn_creates.py -k "repeat" -v`; `cd frontend && npx vitest run -t "repeated item"`.
- [ ] **Step 3: Implement.** In both repeated branches, read the current row (`_turn_item` already does) and compare it with `_unchanged_since`. On a difference, build the response from the current row, using the same helpers the create path uses (`_result` for notes and memories, `_task_from_row` for tasks), and set the flag.
- [ ] **Step 4: Run them and check they pass**, plus `backend/service/test_retried_writes.py backend/service/test_bulk_tasks.py` and `cd frontend && npm test`.
- [ ] **Step 5: Commit** `fix(tools): a repeat shows the user's edited item and no Undo`.

### Task 2: Store a reply's changes with the reply

**Files:**
- Modify: `backend/service/db.py`:
  - `init_db`: add the table.
  - `save_conversation`, `replace_assistant_response` (~1272) and `replace_edited_turn`: write the rows.
  - New `list_reply_changes`.
  - Every write path of notes, memories and tasks: drop the rows.
- Modify: `backend/service/text_items.py` (`update_in_transaction`, `delete_in_transaction`, `clear_in_transaction`)
- Modify: `backend/service/chat_service.py` (`_save_turn` ~120 passes the turn's changes; the turn collects them)
- Test: `backend/service/test_reply_changes.py` (new)

**Interfaces:**
- Produces: the table `reply_changes(change_id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, conversation_id INTEGER NOT NULL, message_id INTEGER NOT NULL REFERENCES messages(message_id) ON DELETE CASCADE, kind TEXT NOT NULL CHECK (kind IN ('note','memory','task')), item_id INTEGER NOT NULL, card_json TEXT NOT NULL)`, plus an index on `(user_id, kind, item_id)`. `card_json` is the browser's `tool_result` object, `{"tool", "result"}`, exactly as streamed. That includes `result.undo.{before, after}` and, for bulk revisions, the one entry's own object.
- Produces: the save functions take `changes: list[dict] = ()`, the `tool_result` objects whose result has an `undo`. They insert one row each, against the saved assistant message, inside their existing transaction. Nothing is written for a stopped or failed reply. `replace_assistant_response` first moves the rows of the replaced message to the new message (UPDATE `message_id`), then adds the new ones. If one item would then have two rows, keep only the newest.
- Produces: `db.drop_reply_changes(conn, user_id: int, kind: str, item_id: int) -> None`. It is called inside every write transaction that changes or deletes a note, memory or task (sidebar PUT and DELETE, `ReopenTask`, `CompleteTask`, tool updates and deletes, delete-all cards, and the Undo writes, which use the same PUT routes) and from `revise`. For a clear, call it once per kind with no id, or write the equivalent DELETE. The current turn's own changes are written at save time, after its own writes, so they are not dropped by them.
- Produces: `db.list_reply_changes(user_id: int, conversation_id: int) -> dict[int, list[dict]]`, which maps a message id to its `card_json` objects, oldest first.
- Consumes: the turn's streamed tool results. `chat_service` already builds each `tool_result` event, so keep the ones whose browser part has `undo`, or the bulk `updated` entries, in a list for `_save_turn`.

- [ ] **Step 1: Write the failing tests** in `test_reply_changes.py`:
  - `test_a_saved_reply_keeps_its_update_card`: save a reply with one `update_note` change → `list_reply_changes` returns it under that message id.
  - `test_a_sidebar_edit_drops_the_card`, `test_undo_drops_the_card` (a PUT with the old values), `test_deleting_the_item_drops_the_card`, `test_ticking_a_task_drops_its_card`, `test_clearing_notes_drops_their_cards`.
  - `test_a_regenerated_reply_takes_over_the_cards`: reply A1 has a change; `replace_assistant_response` saves A2 with none → the change is listed under A2.
  - `test_a_stopped_or_failed_reply_stores_nothing`.
  - `test_deleting_the_conversation_drops_the_cards`.
  - `test_existing_database_gets_the_table`.
- [ ] **Step 2: Run them and check they fail**: `DATABASE_KEY=test-key uv run pytest backend/service/test_reply_changes.py -v`.
- [ ] **Step 3: Implement** as in the interfaces above. Grep for every `UPDATE items`, `DELETE FROM items`, `UPDATE tasks` and `DELETE FROM tasks` in `db.py` and `text_items.py`, and make sure each has a drop beside it in the same transaction.
- [ ] **Step 4: Run them and check they pass**, plus `backend/service/test_turn_creates.py backend/service/test_chat_stream.py backend/service/test_stopped_drafts.py backend/service/test_db.py backend/service/test_text_items.py`.
- [ ] **Step 5: Commit** `feat(chat): a reply keeps the Undo cards of what it changed`. The body should name the new table.

### Task 3: List the cards with the messages

**Files:**
- Modify: `backend/proto/chat.proto` (`ConversationMessage` gains `repeated string change_cards_json = 8;`), then `make proto`
- Modify: `backend/service/chat_service.py` (the handler that builds `ConversationMessage` from `get_conversation_messages`)
- Modify: `backend/orchestrator/conversations.py` (~138-156: each message gains `"change_cards": [parsed JSON]`)
- Test: `tests/orchestrator/test_conversations_api.py`, a servicer test next to the existing messages test

**Interfaces:**
- Consumes: `db.list_reply_changes` (Task 2).
- Produces: in `GET /api/conversations/{id}/messages`, every message has `change_cards: [{tool, result}]`. The list is empty for user messages and for replies without changes.

- [ ] **Step 1: Write the failing tests:**
  - `test_messages_include_change_cards`.
  - `test_another_users_conversation_lists_no_cards`, which keeps today's 404 for another user's conversation.
- [ ] **Step 2: Run them and check they fail.**
- [ ] **Step 3: Implement.** Parse the JSON in the router, and give a fixed error for a row that fails to parse, as other routers do. Never pass a raw exception message to the browser.
- [ ] **Step 4: Run them and check they pass**: `DATABASE_KEY=test-key uv run pytest tests/orchestrator/test_conversations_api.py -q`, and check that `make proto` leaves no diff.
- [ ] **Step 5: Commit** `feat(api): messages carry the cards of their changes`.

### Task 4: The browser shows lasting change cards under their reply

**Files:**
- Modify: `frontend/src/chatStore.js` (`loadMessages`, the undo action behind `UndoCard`, `handleServerEvent` `complete`)
- Modify: `frontend/src/components/Thread.jsx` (render under each assistant message), `frontend/src/components/UndoCard.jsx` only if it needs a new way to address its item
- Test: `frontend/src/App.test.jsx`

**Interfaces:**
- Consumes: `message.change_cards` (Task 3).
- Produces: under every assistant message, one `UndoCard` per entry in `change_cards`. Undo uses the same PUT write-back as the live card. On success it marks the card done (struck through, as now), and the next reload no longer lists it.
- Produces: after `complete`, once the messages reload, the live `chat.toolResults` entries that are undoable are dropped, because the saved message now carries them. That way no change shows twice. Saved, done and bulk-add cards stay live-only, as today.

- [ ] **Step 1: Write the failing tests:**
  - `"a reply's change card is still there after a reload"`.
  - `"undoing a lasting card writes the old values back"`, which checks the PUT body.
  - `"a change shows once after the reply completes"`.
  - `"a reply that finished while the page was closed shows its change card"` (boot with messages whose last reply has `change_cards`).
- [ ] **Step 2: Run them and check they fail**: `cd frontend && npx vitest run -t "change card"`.
- [ ] **Step 3: Implement.** Store logic goes in `chatStore.js`, and components only render.
- [ ] **Step 4: Run them and check they pass**: `cd frontend && npm test && npm run build`. Then run the app (`make service`, `make back`, `cd frontend && npm run dev`), make a reply that updates a note, reload, and screenshot the card.
- [ ] **Step 5: Commit** `feat(chat): a change's Undo card survives a reload`.

### Task 5: Update CLAUDE.md

- [ ] **Step 1:** Update CLAUDE.md:
  - "Cards under a reply": changes with Undo are kept with the reply (`reply_changes`), dropped when the item changes again, and moved on regenerate.
  - "Tool result shown in UI": the new `change_cards` path.
  - Persistence: the table.
  - The Create keys bullet: a repeat of a changed item returns its current values with `changed_since` and no Undo.
- [ ] **Step 2:** In "Known defects and debt", delete the two lines this plan fixes. Add what remains:
  - Saved, done and bulk-add cards are still live-only.
  - An edit removes later replies and their cards.
- [ ] **Step 3:** Run the full checks from Global Constraints.
- [ ] **Step 4: Commit** `docs: lasting change cards and safe repeats`.
