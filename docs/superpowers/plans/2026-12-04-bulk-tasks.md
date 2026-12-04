# Bulk Task Creation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Save a whole list of tasks from one message and show one accurate summary of what was and was not added.

**Architecture:** A new `create_tasks` tool takes a list and saves each item through the existing `db.create_task_idempotent`. Its structured result is streamed as the usual `tool_result` event, and the browser renders a card from it. No proto, schema or websocket changes.

**Tech Stack:** Python 3.12, google-genai declarations, LangGraph, React, pytest, vitest.

**Spec:** `docs/superpowers/specs/2026-12-04-bulk-tasks-design.md`

## Global Constraints
- At most 50 tasks per call (`MAX_BULK_TASKS = 50`); a longer list saves nothing.
- Tool calls take `user_id` from server context only.
- Limits of 5 tool rounds and 8 calls per round stay unchanged.
- Task titles and reasons render as plain text, never HTML or Markdown.
- Tests first. Commits use `type(scope): summary` plus a short body. Do not push.

## Review Focus
- Model sends many single `create_task` calls anyway: the prompt must direct it to `create_tasks` (Task 2 pins the prompt; only a live run shows the model obeys).
- Malformed list items (string, null, unknown field, numeric title): reported per item, others saved (Task 1).
- The database fails part way: saved tasks are still reported (Task 1).
- Every item fails: Stop and error notices must not claim a change (Task 3).
- Two `create_tasks` calls in one reply: still one card (Task 3).

---

### Task 1: `create_tasks` in the dispatcher

**Files:**
- Modify: `backend/service/gemini_chat.py` (declarations, `_TOOL_FIELDS`, `WRITE_TOOLS`, `_validate_arguments`, `dispatch_tool_call`)
- Modify: `backend/service/gemini/tools/tasks.py` (add `"create_tasks"` to `TASK_TOOL_NAMES`)
- Modify: `backend/service/gemini/agent/supervisor.py` (add to the `tasks` set in `AGENTS`)
- Test: create `backend/service/test_bulk_tasks.py`

The registry refuses a declaration without a registered name, so these change together.

**Interfaces:**
- Produces: tool `create_tasks(tasks: [{title: str, due_at_local?: str}])`. Response:
```python
{
  "added": [{"task_id", "title", "due_at_utc", "due_at_local_display", "timezone", "warning"?}],
  "failed": [{"position": int, "title": str, "reason": str}],   # position is 1-based
  "repeated": [{"position": int, "title": str}],
  "added_count": int, "failed_count": int,
  "status": str,  # "📌 Tasks added" | "⚠️ Some tasks were not added" | "⚠️ No tasks were added"
}
```
- Over the cap: `{"error": "Too many tasks: at most 50 can be added at once. Nothing was saved. Ask the user to send a shorter list.", "not_added_count": n}`

- [ ] **Step 1: Write the failing tests.** Reuse the `user` fixture and `call` helper pattern from `test_retried_writes.py`.

| Test | Setup | Assertions |
|---|---|---|
| `test_saves_every_task` | 3 items, one with `due_at_local="2099-01-01"` | `added_count == 3`, `failed == []`, status `📌 Tasks added`, `len(db.get_tasks(user)) == 3` |
| `test_long_list` | 50 items | `added_count == 50`, titles in input order, 50 stored |
| `test_over_the_cap_saves_nothing` | 51 items | `not_added_count == 51`, `"Nothing was saved" in error`, 0 stored |
| `test_bad_items_do_not_stop_good_ones` | good, `{"title": "  "}`, `{"title": "x", "due_at_local": "someday"}`, `"text"`, `None`, `{"title": 5}`, `{"title": "y", "color": "red"}`, good | `added_count == 2`; failed positions `[2,3,4,5,6,7]`, each with a non-empty reason; status `⚠️ Some tasks were not added` |
| `test_all_bad` | 2 blank titles | `added_count == 0`, status `⚠️ No tasks were added`, 0 stored |
| `test_empty_or_non_list_is_an_error` (parametrized `[]`, `"a"`, `None`) | | `"error" in result`, 0 stored |
| `test_repeats_are_saved_once` | `A`, ` A `, `A` with a deadline | `added_count == 2`, `repeated == [{"position": 2, "title": "A"}]` |
| `test_past_deadline_warns` | `due_at_local="2000-01-01"` | `"warning" in added[0]` |
| `test_resend_creates_nothing_new` | same list twice, `anchor=4`, different request ids | 2 stored |
| `test_resend_after_single_create_task` | `create_task` A, then `create_tasks` [A, B], same anchor | 2 stored |
| `test_deleted_task_is_created_again` | create, delete, repeat | 1 stored |
| `test_database_failure_part_way` | monkeypatch `db.create_task_idempotent` to raise `sqlite3.OperationalError("secret detail")` on the 2nd of 3 | `added_count == 2`, `failed[0]["reason"] == "Could not be saved."`, `"secret detail"` not in the JSON of the result |
| `test_blocked_while_regenerating` | `TurnControl(allow_writes=False)` | `"error" in result`, 0 stored |
| `test_users_are_separate` | second registered user | the other user has 0 tasks |

- [ ] **Step 2:** Run `DATABASE_KEY=test-key uv run pytest backend/service/test_bulk_tasks.py -q`. Expected: FAIL, `Unknown Gemini tool: 'create_tasks'`.
- [ ] **Step 3: Implement.**
  - Declaration: `tasks` is a required `types.Schema(type="ARRAY", items=<object with title (required) and due_at_local>)`. Description: use for two or more tasks, put the whole list in one call, at most 50; same date rules as `create_task`.
  - `_TOOL_FIELDS["create_tasks"] = ({"tasks"}, {"tasks"})`; add to `WRITE_TOOLS`. `_validate_arguments` only requires a non-empty list.
  - `_create_tasks(user_id: int, items: list, idempotency_key: str | None, control: TurnControl | None) -> ToolExecutionResult`, called from `dispatch_tool_call`.
  - Per item: validate with `_validate_arguments("create_task", item)`; `ValueError` text is the reason. Repeat detection is on the normalised `(title, due_at_local)`.
  - Retry key: `_create_key("create_task", args, control)` when `control.turn_anchor` is set, so it matches single creates. Otherwise a sha256 hex of `f"{idempotency_key}:{position}"`, or a random key if there is none.
  - `ValueError` from the write gives its message (as `create_task` does). Any other exception is logged with `logger.exception` and gives `"Could not be saved."`.
  - Do not add the name to `CREATE_TOOLS` (that keys a whole call); comment why next to it.
- [ ] **Step 4:** Run the new file, then `DATABASE_KEY=test-key make test`. Expected: PASS. Update any test that lists the tool names exactly.
- [ ] **Step 5: Commit** `feat(tasks): add a tool that creates a list of tasks`

### Task 2: Prompt and agent path

**Files:**
- Modify: `backend/service/prompts/system_prompt.txt` (`# Tasks` section)
- Test: `backend/service/test_bulk_tasks.py`, `tests/service/test_supervisor.py`

**Interfaces:** Consumes the tool and response from Task 1.

- [ ] **Step 1: Write the failing tests.**
  - `test_prompt_directs_lists_to_create_tasks`: `"create_tasks" in agent_prompt("tasks")` and in `gemini_chat.SYSTEM_INSTRUCTION`.
  - `test_long_list_through_the_agent`: use `run`, `part_call`, `response`, `part_text` as in `tests/service/test_defect_fixes.py`; one `create_tasks` call with 30 items. Assert one `tool_result` event, `added_count == 30`, 30 stored.
  - In `test_supervisor.py`: a `transfer_to_tasks` turn whose specialist calls `create_tasks` with 12 items stores 12.
- [ ] **Step 2:** Run both files. Expected: the prompt test FAILS (the other two may already pass).
- [ ] **Step 3: Add to `# Tasks`:** "When the user lists two or more tasks, add them all with one create_tasks call, never one create_task call each. Then give one short summary: what was added, and each task that was not added with its reason. Never say a task was added unless it is in the added list. If the list is too long, say nothing was saved; do not split it yourself."
- [ ] **Step 4:** `DATABASE_KEY=test-key make test`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(agent): add listed tasks with one call`

### Task 3: Summary card in the browser

**Files:**
- Modify: `frontend/src/chatStore.js` (`WRITE_TOOLS`, `describeChanges`, new `summarizeBulkTasks`)
- Modify: `frontend/src/components/Thread.jsx` (new `TaskSummary`, rendered after the reply beside `ToolResults`)
- Modify: `frontend/src/index.css` (reuse `.tool-result` styles)
- Test: `frontend/src/App.test.jsx`

**Interfaces:**
- Produces: `summarizeBulkTasks(toolResults) -> null | {added: [], failed: [], repeated: [], refused: number, refusal: string}`. Merges every `create_tasks` result; `refused` sums `not_added_count`. Results with only `error` (e.g. regenerate blocked) are ignored.

- [ ] **Step 1: Write the failing tests** with a `bulkEvent(request_id, index, result)` helper like `memoryEvent`.
  - `the task summary lists added, failed and repeated tasks`: one card, heading `2 tasks added, 1 not added`, each title, the deadline and the reason are shown.
  - `a long task list is shown in full`: 50 added gives 50 list items.
  - `two task calls make one summary`: exactly one `.task-summary`, counts summed.
  - `a refused long list says nothing was saved`: `not_added_count: 60` shows `No tasks added` and `Nothing was saved`.
  - `a blocked task call shows no summary`: `{error}` only gives no `.task-summary`.
  - `task titles are shown as plain text`: title `<img src=x>` creates no `img`.
  - `the task summary stays below the reply after it finishes`: as the memory card test.
  - `describeChanges counts bulk tasks and skips an empty result`: 3 added and 1 failed gives `["⚠️ Some tasks were not added: 3 added, 1 not added"]`; all added gives `["📌 Tasks added: 3 added"]`; `added_count: 0` gives `[]`.
- [ ] **Step 2:** `cd frontend && npm test`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Headings: `N task(s) added`, then `, M not added` when M > 0; `No tasks added` when N is 0. Sections `Added`, `Not added` (title, or `Task <position>` if blank, then reason) and `Listed twice, saved once`. Show `due_at_local_display` and `warning` under a title. The card scrolls like `.tool-result-content`.
- [ ] **Step 4:** `cd frontend && npm test && npm run build`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(chat): summarise tasks added from a list`

### Task 4: Docs and final check

**Files:** Modify `CLAUDE.md`, `README.md` (features).

- [ ] **Step 1:** In `CLAUDE.md`: note `create_tasks` (50 cap, per-item retry keys shared with `create_task`, not in `CREATE_TOOLS`), and change the "Only saved memories render" row to include the task summary. Add one feature line to `README.md`.
- [ ] **Step 2:** Run `DATABASE_KEY=test-key make test`, `cd frontend && npm test && npm run build`. Expected: all pass.
- [ ] **Step 3:** With the user's agreement (it uses the live Gemini key), run the app and send a 20-task message in both agent modes. Expected: one `create_tasks` call, one card, 20 tasks.
- [ ] **Step 4: Commit** `docs: describe adding several tasks at once`
