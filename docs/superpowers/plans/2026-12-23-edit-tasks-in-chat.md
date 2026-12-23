# Edit Tasks in Chat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** "Rename the gym task to Swimming" works in the chat, alone or with a new deadline, with an Undo card.

**Architecture:** The model's `update_task` gets an optional `title`, and `due_at_local` becomes optional. Records already edits both fields in one transaction (`tasks.edit_in_transaction`, used by the sidebar), so the model's path only stops dropping the title. The Undo data (`_TASK_UNDO_FIELDS`), the change line (`_text_edit`) and the Undo route already carry the title.

**Tech Stack:** FastAPI, gRPC, SQLCipher, Gemini tools, React.

**Spec:** the user's request of 2026-12-23 ("add editing by the chat") and the table below; there is no separate spec.

| Asked in chat | Today | After |
|---|---|---|
| Change or clear a deadline | works | same |
| Rename a task | adds a new task and asks to delete the old one (reported by the user 2026-12-23) | done at once on the same task, Undo card |
| Rename and move together | only the deadline | one change, one Undo card |
| Tick done / delete | works / asks with a card | same |

## Global Constraints

- One tool, `update_task`; no new tool, RPC, field number, table or setting.
- **A rename never clears a deadline.** Gemini may send `due_at_local: ""` beside a title, so with a `title` a blank deadline means "keep it". Clearing is a call with `task_id` and `due_at_local: ""` only.
- Status: `📅 Task updated` if the title changed, else the existing `📅 Task deadline updated`. The browser accepts both, so stored cards still show.
- Titles: trimmed, not blank, at most 200 characters (`MAX_TASK_TITLE`).
- Regenerate still cannot edit (`WRITE_TOOLS`); an id must come from a list in the same turn (`_CHANGES_BY_ID`).
- Never log titles. Commit to `main`, do not push. No live call without the user's OK.

## Review Focus

1. A rename with `due_at_local: ""` keeps the deadline and its reminder (Tasks 1, 2).
2. The reminder of a renamed task shows the new name (Task 1).
3. Renaming to the same name says nothing changed and shows no card (Task 2).
4. A rename's card shows no "No deadline → No deadline" line (Task 3).
5. Undo of a rename is refused if the user edited the task since (Task 1).

Known limit, unchanged: Undo on a task that is already done is refused, for a rename as for a deadline.

---

### Task 1: Records and the port accept a title

**Files:** Modify `backend/records/tasks.py`, `backend/records/server.py` (`UpdateTask`), `backend/proto/records.proto` (comment only), `backend/llm/ports.py`, `backend/orchestrator/llm_ports.py`. Test: `tests/records/test_tasks.py`.

**Interfaces (produces):**
- `tasks.update(user_id, task_id, title: str | None, due_at_local: str | None, timezone_name, key) -> dict`, replacing `update_deadline`; `None` keeps that part.
- Port: `update_task_idempotent(user_id, task_id, title: str | None, due_at_local: str | None, idempotency_key) -> dict`, replacing `update_task_deadline_idempotent`.

- [ ] **Step 1: Failing tests**

```python
def test_model_update_renames_and_keeps_deadline_and_reminder(records_db):
    task = tasks.create(USER, "Gym", _local_in(60), ZONE, "c")
    changed = tasks.update(USER, task["id"], "Swimming", None, ZONE, "u")
    assert changed["title"] == "Swimming" and changed["due_at_utc"] == task["due_at_utc"]
    assert changed["before"]["title"] == "Gym"
    assert _reminder(task["id"])["status"] == "pending"

def test_model_update_changes_both_at_once(records_db):
    task = tasks.create(USER, "Gym", "2030-01-15", ZONE, "c")
    changed = tasks.update(USER, task["id"], "Swimming", "2030-01-16", ZONE, "u")
    assert (changed["title"], changed["due_at_utc"]) == ("Swimming", "2030-01-16T03:15:00Z")
```

  Also: `test_renamed_task_is_reminded_by_its_new_name` (claim a due reminder with `claim_due_task_reminders`, its `title` is the new one); `test_undo_of_a_rename_is_refused_after_a_user_edit` (`StaleVersion`); an `UpdateTask` RPC test with `deadline_only=True, title="Swimming", keep_deadline=True`; a blank and a 201-character title raise `InvalidInput`.
- [ ] **Step 2:** `DATABASE_KEY=test-key uv run pytest tests/records/test_tasks.py -n 0 -q`. Expected: FAIL, no `tasks.update`.
- [ ] **Step 3: Implement.** Keep the operation name `update_task`. The idempotency payload stays `{task_id, due_at_local}` when there is no title and gains `title` when there is one, so a retry begun before the deploy still matches. `UpdateTask` with `deadline_only` passes `request.title or None` and `None if request.keep_deadline else request.due_at_local`. The proto comment on `deadline_only` becomes "the model's update_task". Rename the port's callers and test doubles (`test_intent_handler.py`, `backend/llm/test_task_snapshot.py`).
- [ ] **Step 4:** `make proto`, then the same tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(tasks): let the model's task update carry a title`.

### Task 2: The tool, its result and the prompt

**Files:** Modify `backend/llm/gemini_chat.py` (declaration, `_TOOL_FIELDS`, `_validate_arguments`, `dispatch_tool_call`, `_create_tasks` status), `backend/orchestrator/turns.py` (`change_cards`), `backend/llm/prompts/agents/tasks.txt`. Test: `tests/chat/test_intent_handler.py`, `tests/chat/test_defect_fixes.py`, `tests/chat/test_change_lines_in_results.py`, `backend/chat/test_turn_creates.py`, `backend/chat/test_bulk_tasks.py`.

**Interfaces:** Consumes `update_task_idempotent`. Produces the statuses in Global Constraints.

- [ ] **Step 1: Failing tests**, through `dispatch_tool_call` on a real records store:
  - `test_rename_keeps_the_deadline_even_with_a_blank_one`: `{"task_id", "title": "Swimming", "due_at_local": ""}` → title changed, `due_at_utc` unchanged, status `📅 Task updated`, `browser["undo"]["before"]["title"] == "Gym"`, `changes == ['Task "Swimming": title "Gym" → "Swimming"']`.
  - `test_rename_and_move_is_one_change`: one line naming both title and deadline.
  - `test_deadline_only_keeps_its_status` and `test_blank_deadline_alone_still_clears`.
  - `test_same_name_changes_nothing`: no `undo`, no `changes`, `message == "The task already had these values, so nothing changed."` and no `status`.
  - Invalid: `{"task_id": 3}` → "Give a new title, a new deadline, or both."; `title` of `"  "` or `5` → error; 201 characters → records' message.
  - `test_a_task_revision_reads_as_an_update_with_before` now expects `📅 Task updated` (its title changed); add the bulk equivalent, also through `change_cards`.
- [ ] **Step 2:** Run those files. Expected: FAIL (`title` is an unknown argument).
- [ ] **Step 3: Implement.** `_TOOL_FIELDS["update_task"] = ({"task_id"}, {"task_id", "title", "due_at_local"})`. Add `_task_status(undo) -> str`, used by the single update, a revised `create_task`, the bulk status and `change_cards`. Leave out the past-deadline warning when the deadline was kept. Declaration: "Rename a task, change its deadline, or both. Send only what changes. To clear a deadline, send only task_id and an empty due_at_local."
- [ ] **Step 4: Prompt.** In `tasks.txt`, Scope says "create, rename, update…"; Rules gain "To rename or reword a task, use update_task with the whole new title; never delete it and create it again. Send due_at_local only if the user gives a new deadline."; one example:

```text
Example: a new name
User: change the dentist task to "Dentist with Maya"
Calls: list_tasks() -> id 12 "Dentist"; update_task(task_id=12, title="Dentist with Maya")
Reply: <status label>.
```
- [ ] **Step 5:** Run the files again. Expected: PASS. Commit `feat(tasks): rename a task from the chat`.

### Task 3: The card

**Files:** Modify `frontend/src/chatStore.js` (`UNDO_TOOLS`, `isUndoableResult`), `frontend/src/components/UndoCard.jsx`. Test: `frontend/src/App.test.jsx`.

- [ ] **Step 1: Failing tests:** a rename event with `📅 Task updated` shows a card labelled "Task updated", "Was Gym", "Swimming", and no `.pending-was`; Undo sends the old title and the old deadline; a rename with a move shows both; a stored card with the old status still shows "Task deadline updated".
- [ ] **Step 2:** `cd frontend && npx vitest run -t "renam"`. Expected: FAIL, no card.
- [ ] **Step 3: Implement.** `update_task` accepts a list of two statuses; the label is the result's status without its emoji. `DeadlineChange` shows the struck old deadline only if `due(before) !== due(after)`; otherwise the plain deadline, or nothing if there is none. Existing classes only.
- [ ] **Step 4:** `npm test` and `npm run build`. Expected: PASS. Commit `feat(tasks): show a rename on the Undo card`.

### Task 4: Checks and docs

- [ ] **Step 1: Evaluation cases.** `agent_cases.json`: `task-rename` ("Rename my gym task to Swimming"; the deadline is kept, still one task, and `no_tools` lists `create_task`, `create_tasks` and `delete_task`: the add-and-delete workaround the user saw), `task-rename-and-move`, `task-rename-unclear` (two email tasks: asks which, no `update_task`). `routing_cases.json`: `tasks-rename` and `tasks-reword` expect `tasks`. The router prompt already says "update", so change it only if these fail.
- [ ] **Step 2:** All backend tests, `make evals`, frontend tests and build. The prompt and tool change make the recorded task cases stale; stale does not fail the build.
- [ ] **Step 3:** Update CLAUDE.md: `update_task` changes the title and/or deadline, the two statuses, the blank-deadline rule. Commit.
- [ ] **Step 4 (ask first, about 20 Gemini calls):** the five new cases plus `lines-task-deadline`, once each.
- [ ] **Step 5:** Rebuild Docker. In the browser: rename, rename and move, Undo, and the sidebar list after each, narrow and wide.
