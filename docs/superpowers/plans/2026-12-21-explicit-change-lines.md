# Replies Say What Changed, for Every Kind of Item Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** After any reply that adds, changes, completes or deletes a note, memory, task, journal entry, tracker record or book (or drafts one for a card), the text of the reply names the item and says what is new or what changed (old value to new value), so the reply is useful without looking at the card.

**Architecture:** Code, not the model, writes the details. Each write tool puts a `changes` list (one plain line per item) in the result the model reads; code appends those lines under the model's one sentence, the way it already appends the news source note (`nodes._source_note`) and the closing notes (`TurnControl.closing_text`). The model keeps one short sentence and cannot drop or reword the facts.

**Tech Stack:** Python 3.12, LangGraph agent, pytest, React (cards stay as they are).

**Spec:** none written; the finding comes from the live tracker chat of 2026-12-21 ("Updated both records to Monday; check the cards" said nothing about what moved) and the survey below.

## What each agent can see today

The model reads only a tool's result, never the card. Checked in the code:

| Kind | What the result gives the model | Gap |
|---|---|---|
| Trackers | since `2d71650` a `changes` line per corrected record | proposals of new records and deletes name nothing but the status |
| Journal | proposal fields plus `before` for an update (`journal_tools._journal_result`) | the prompt says "do not repeat the card", so replies stay vague |
| Books | new fields only; no old values for `update_book` | cannot say what changes |
| Notes, memories, tasks | result of an update carries `before`; the browser gets it as the Undo card | the prompts say "one or two sentences, with the status label"; tasks say "a card lists added tasks, do not repeat them" |
| Deletes and clears (all kinds) | status plus the title for books; others vary | reply need not name what will be deleted |

The prompts also tell the model *not* to repeat the card, which is the opposite of what is wanted here.

## Decision for the user (recommended: B)

- **A. The model words it.** Put `changes` in every result and tell each prompt to state them. Small, but the model can still drop or garble them (it did "Updated both records").
- **B. Code appends the lines (recommended).** Same `changes` in the results, but code adds them under the reply as a short list, so every reply carries them whatever the model writes. Fits the repo's pattern of code writing facts the model must not reword. Cost: the sentence and the list can say the same thing twice, so the prompts shrink the model's sentence to the button instruction.

Tasks below are written for B; A is Tasks 1 to 3 plus a prompt rule.

## Global Constraints

- The model never sees or writes a link or raw card data it did not get from a tool result (existing rule); `changes` lines are plain text.
- Never log message text, titles, notes or tool arguments (CLAUDE.md). The appended lines are part of the reply, not of any log line; add the new path to the marker tests in `test_turn_logging.py` and `test_request_trace.py`.
- Regenerate changes nothing but adds (`REGENERATE_ADDS`): lines are written only for writes that happened or cards that were made this turn.
- Long content is cut: a line never holds more than 200 characters of a note or entry's text.
- Commit as `type(scope): summary`, one logical change each, on `main`; ask before pushing.

## Review Focus

- A turn that fails or is stopped appends no lines for writes that did not happen.
- A write that changed nothing ("Nothing to change") appends nothing.
- Two changes in one reply (a task and a note) get one block each, in order, with no repeats.
- A 2,000-character note edited: the line shows the title and "text changed", not the text.
- A regenerated reply does not claim a change it cannot make, and repeats of an add keep one line.
- Deletes and delete-all name what the card will remove ("5 notes"), not only "Delete card ready".

---

### Task 1: One helper writes the lines

**Files:**
- Create: `backend/llm/change_lines.py`
- Test: `backend/llm/test_change_lines.py`

**Interfaces:**
- Produces: `change_lines(kind: str, action: str, before: dict | None, after: dict | None) -> list[str]` where `kind` is one of `note`, `memory`, `task`, `journal`, `tracker`, `book` and `action` is `add`, `change` or `delete`. Returns `[]` when nothing changed. Line forms: `Note "Boiler" added`, `Task "Pay rent": deadline 20 December 2026 → 21 December 2026`, `Journal "Hike" (personal), 20 December 2026: draft`, `Book "Dune": rating 3 → 5`, `Note "Boiler": text changed`, `Memory "Cats" deleted`. Tracker lines reuse the existing `_what_changed` form (move it here and import it back).

- [ ] **Step 1: Write failing tests**: one test per kind and action with the exact line, one for `before == after` returning `[]`, one for a 2,000-character text (line stays under 200 characters beyond the title).
- [ ] **Step 2: Run; expect FAIL.** `DATABASE_KEY=test-key uv run pytest backend/llm/test_change_lines.py -n 0 -q`
- [ ] **Step 3: Implement** with `format_day` for dates and `format_amount` for amounts; the tracker part is moved from `tracker_tools._what_changed`.
- [ ] **Step 4: Run; expect PASS**, then the full suite.
- [ ] **Step 5: Commit** `feat(llm): one place writes what a change did`

### Task 2: Every write tool puts `changes` in its result

**Files:**
- Modify: `backend/llm/gemini_chat.py` (`dispatch_tool_call` paths for notes, memories, tasks, `create_tasks`), `backend/llm/journal_tools.py`, `backend/llm/book_tools.py`, `backend/llm/tracker_tools.py`
- Test: `backend/llm/test_tracker_tools.py`, `tests/chat/test_intent_handler.py`, new `backend/llm/test_changes_in_results.py`

**Interfaces:**
- Consumes: `change_lines` from Task 1.
- Produces: `ToolExecutionResult.response["changes"]: list[str]` for every add, change, complete, delete and draft; for `create_tasks`, one line per added task (at most 10, then `and N more`); for a clear request, one line saying how many items the card will remove. `books.update_book` reads the old book (`_book`) to make its line.

- [ ] **Step 1: Write failing tests** (one per tool, using the existing fixtures): the result of each write tool has `changes`, a no-op has none, and a regenerate-blocked write has none.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement** by adding `changes` where each tool builds its result; browser-only fields (`undo`, a note's text) stay out of it.
- [ ] **Step 4: Run; expect PASS**, then the full suite.
- [ ] **Step 5: Commit** `feat(llm): write tools tell the model what they changed`

### Task 3: Code appends the lines under the reply (decision B)

**Files:**
- Modify: `backend/llm/turn_control.py` (`TurnControl.changes: list[str]`, `closing_text`), `backend/llm/graph/nodes.py` (collect lines from tool results as they come back), `backend/llm/runner.py` if the closing text is written there
- Test: `tests/chat/test_supervisor.py`, `tests/chat/test_card_claims.py`, `tests/chat/test_turn_logging.py`

**Interfaces:**
- Consumes: Task 2's `changes`.
- Produces: `closing_text(reply)` ends with a blank line and `- <line>` per change, in the order the tools ran, after the existing notes; empty when the turn made none.

- [ ] **Step 1: Write failing tests**: a turn that updates a task and a note ends with both lines; a failed turn ends with none; a stopped turn keeps the lines of writes that ran; regenerate adds none for blocked writes; the log marker test finds no title in any log line.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement** in `closing_text` and the node that sees tool results.
- [ ] **Step 4: Run; expect PASS**, then the full suite.
- [ ] **Step 5: Commit** `feat(llm): replies list what changed, written by code`

### Task 4: Prompts stop saying "do not repeat the card"

**Files:**
- Modify: `backend/llm/prompts/system_prompt.txt` (one shared rule: "Code lists what changed under your reply; write one short sentence and do not list it yourself"), `backend/llm/prompts/agents/tasks.txt`, `journal.txt`, `notes.txt`, `books.txt`, `trackers.txt` (Reply sections and examples; keep the button instruction for cards)
- Test: `tests/chat/test_system_prompt.py`, `backend/llm/test_tracker_tools.py`

- [ ] **Step 1: Write failing tests**: the shared rule is in every agent's prompt; no agent prompt says to avoid repeating what a card shows.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Edit the prompts**; examples avoid the evaluation cases' messages.
- [ ] **Step 4: Run; expect PASS**, then the full suite.
- [ ] **Step 5: Commit** `feat(llm): prompts leave the details to the code`

### Task 5: Live checks

- [ ] **Step 1:** Add agent cases (`reply_has` words) for one change of each kind: a task deadline, a note edit, a journal edit draft, a book rating, a tracker day, a delete card. Messages unlike the prompt examples.
- [ ] **Step 2:** Run `uv run python scripts/evaluate_agents.py run --label change-lines --core --repeats 1` plus the new cases (export `NEWS_FEEDS` to the two feeds the news cases use, and use a fresh `RECORDS_DB_PATH` with a records service on 50052); `compare` with the last core run (15/15 on 2026-12-18).
- [ ] **Step 3: Browser smoke** (CLAUDE.md): `docker compose up --build -d`; change a task deadline, edit a note, edit a journal entry, change a book, correct two tracker records, delete a note; read each reply, screenshot narrow and wide, say what was not checked.
- [ ] **Step 4:** CLAUDE.md: describe `changes`, `change_lines` and where `closing_text` appends them. Commit `test(agent): change-line cases` and `docs: change lines`.

## Known gaps left open

- A change made by the user in the sidebar produces no reply, so no lines.
- Lines are English only, like the journal.
- A very long `create_tasks` list shows ten lines and a count.
