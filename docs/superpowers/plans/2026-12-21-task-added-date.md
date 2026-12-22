# Task "Added" date Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every task row shows when it was added ("Added Mon 21 Dec"), also tasks with no deadline, which today show no date at all.

**Architecture:** Frontend only. `created_at` already reaches the browser: records stores it (`tasks.created_at`), `GET /api/tasks` returns it (`_task_json` in `backend/orchestrator/tasks.py`), and tasks have `timezone`. A new `Added` component next to `Due` in `TaskList.jsx` formats it; the sidebar row and the chat's tasks card both draw their meta line from it, so both change together. No proto, schema, route, prompt or agent change.

**Tech Stack:** React, Vitest (`frontend/src/App.test.jsx`), `Intl.DateTimeFormat`.

**Decision (user, 2026-12-21):** the date to add is the date the task was **added**. Not a deadline default, not a completed date (that would need a new column).

## Global Constraints

- Copy the closest existing pattern: the notes list shows `<span className="library-date">…</span>` (`TextItemList.jsx:39`); reuse that class and `formatDay` ("Tue 8 Dec", year only when not this year, `draftParts.jsx`). No new colours or CSS tokens (`.library-date` and `.due` already share one rule in `index.css`).
- Store logic stays in `chatStore.js` and components only render: this task needs no store change.
- Keep `Due` exactly as it is: wording, "Overdue:" prefix and sort order do not change.
- `created_at` is SQLite `CURRENT_TIMESTAMP`: UTC, `"YYYY-MM-DD HH:MM:SS"`, no zone mark. Read it as UTC.
- Do not change what the model sees (no prompt or tool-result change), so no live evaluation is needed.

## Review Focus

- **Task added late in the evening:** the stored UTC day can differ from the user's day. Use the task's own `timezone` (falling back to the browser's) to pick the day, not the first 10 characters. (The notes list slices the UTC prefix; do not copy that part.)
- **Old or odd rows:** `created_at` empty, `"c"` (the test fixtures) or unparsable renders nothing and does not throw.
- **Task with a deadline too:** both show, "Added ..." then "Due ...", and neither pushes the delete button off a narrow screen.
- **Overdue and done tasks:** an overdue task keeps the red "Overdue: ..." text; "Added" stays muted. A ticked task still shows its added date.
- **Edit and Undo cards:** `SavedCard`'s "Due"/"No deadline" line is a different component and stays as it is.

---

### Task 1: The `Added` text and component

**Files:**
- Modify: `frontend/src/components/library/TaskList.jsx`
- Modify: `frontend/src/App.test.jsx`

**Interfaces:**
- Produces: `export function addedText(task): string` (empty string when `created_at` cannot be read) and `export function Added({ task })` (renders `<span className="library-date">Added {text}</span>` or `null`), both beside `dueText` / `Due`.

- [ ] **Step 1: Write the failing tests** (in `App.test.jsx`, with the other task tests near line 3227):
  - `addedText({created_at: "2026-12-21 10:00:00", timezone: "UTC"})` equals `"Mon 21 Dec"` (the year shows only when it is not this year, so pass a fixed clock with `vi.setSystemTime`).
  - `addedText({created_at: "2026-12-21 23:30:00", timezone: "Asia/Kathmandu"})` equals `"Tue 22 Dec"` (UTC 23:30 is 05:15 next day there).
  - `addedText({created_at: "c", timezone: "UTC"})` and `addedText({created_at: "", timezone: "UTC"})` equal `""`.
  - Opening the Tasks tab with a task that has no deadline shows `Added` followed by its day; a task with a deadline shows both "Added" and "Due".
- [ ] **Step 2: Run to verify they fail:** `cd frontend && npx vitest run -t "added"`. Expected: FAIL (`addedText` not exported / no "Added" text).
- [ ] **Step 3: Implement** `addedText` in `TaskList.jsx`: replace the space with `T` and append `Z` to read the stamp as UTC, return `""` if the date is invalid, otherwise format with `Intl.DateTimeFormat("en-GB", { timeZone: task.timezone || undefined, ... })` the same way `dueText` formats its day (weekday, day, short month, year only when not this year). Fall back to the browser zone if `task.timezone` is not a valid zone (catch the `RangeError`, as `dueText` already does).
- [ ] **Step 4: Run to verify they pass:** `cd frontend && npx vitest run -t "added"`. Expected: PASS.

### Task 2: Show it in the sidebar row and the chat tasks card

**Files:**
- Modify: `frontend/src/components/library/TaskList.jsx` (the `Task` row's `meta`)
- Modify: `frontend/src/components/TasksCard.jsx` (its meta span, line 33)
- Modify: `frontend/src/index.css` only if the two spans wrap badly (see Step 4)
- Test: `frontend/src/App.test.jsx`

**Interfaces:**
- Consumes: `Added` and `Due` from Task 1 / existing.

- [ ] **Step 1: Write the failing tests:** the sidebar row for "Call mum" (no deadline) contains "Added"; "Pay rent" (done) still contains its added day and its checkbox is still checked; a task with a past deadline still shows "Overdue:"; the chat's `[[tasks:pending]]` card (`TasksCard`) rows show "Added" too.
- [ ] **Step 2: Run to verify they fail:** `cd frontend && npx vitest run -t "tasks"`. Expected: FAIL on the new assertions only.
- [ ] **Step 3: Implement:** in both places render `<Added task={task} />` before `<Due task={task} />` inside the existing meta wrapper (`meta={<><Added task={task} /><Due task={task} /></>}`; `TasksCard` keeps its `library-item-meta` span).
- [ ] **Step 4: Check narrow and wide in the running app** (CLAUDE.md smoke check): `docker compose up --build -d`, open the Tasks tab with a task that has a deadline and one that does not, screenshot at about 360 px and at desktop width. If the two spans run into each other, add a small gap to `.library-item-meta` (existing token spacing), not a new style.
- [ ] **Step 5: Run everything:** `cd frontend && npm test && npm run build`; backend tests are untouched but run `DATABASE_KEY=test-key make test` once because the repo requires it before finishing. Expected: all pass.
- [ ] **Step 6: Commit:** `git add frontend && git commit -m "feat(web): task rows show the day they were added"` with the repo's body and the `Co-Authored-By` line.
- [ ] **Step 7: CLAUDE.md:** in the Sidebar library paragraph add one clause: "a task row shows `Added <day>` (from `created_at`, read as UTC, shown in the task's timezone) and, if it has one, `Due …`."

## What this does not do

- **No deadline for tasks that have none:** a task made without a date still shows "No date" under the group heading. Making the assistant ask for or pick a deadline is a separate prompt and reminders change.
- **No completed date:** it is not stored; adding it needs a column, a migration and a records change.
- **Reply text and the model:** unchanged, so it still says "(no time given)" only when a day was given without a time.

## Self-review

- Coverage: the one decision (date added) is Task 1; showing it everywhere a task row is drawn (sidebar, chat card) is Task 2; the edit and Undo cards are deliberately left alone.
- Types: `addedText(task) -> string`, `Added({task})`: same names in both tasks.
- Proportion: two small frontend tasks, no backend change; the plan is a few paragraphs of decisions, not code.
