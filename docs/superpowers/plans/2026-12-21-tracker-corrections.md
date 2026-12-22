# Tracker Corrections and Honest Replies Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A tracker correction can name which saved record (or all of them) it changes, and a reply never claims a card the turn did not make.

**Architecture:** Records stays the owner of date and unit rules (`backend/records/`); the library (`backend/llm/`) owns which record a correction targets and what the reply may say. Code decides, the model only words things.

**Tech Stack:** Python 3.12, pytest, LangGraph agent, gRPC records service.

**Spec:** none written; the findings below come from the live chat of 2026-12-21 and the app log of that chat.

## What went wrong (from the log)

Five turns, in order:

| Turn | Tools | What it shows |
|---|---|---|
| "this week ... momo ... netflix" | none | asked which day (works) |
| "sunday" | `propose_tracker_record` x2 ok | two cards (works) |
| "wait it was monday" | `correct_tracker_record` ok | changed **only momo**: `tracker_newest_record_from` returns one record, so "both" and "the netflix" cannot be said |
| "also the netflix" | `correct_tracker_record` **error**, `list_tracker_records` ok, `propose_tracker_record` **error** | no card; the model then asked "Which amount was for Netflix?" |
| "5$" | `correct_tracker_record` **error**, `propose_tracker_record` **error** | no card, yet the reply said "ready to save on the card" |

Causes:
1. A correction can only target "what was logged last", one record. There is no way to say "the netflix" or "both".
2. When every tool call errors, the model still writes a success sentence. The claim check (`turn_control.closing_text`) only appends a note after the false sentence has streamed.
3. `$`, `usd`, `dollars`, `inr` and `npr` map to the same `money` unit as `rs` (`backend/records/units.py`), so `3$` is stored and shown as `Rs 3`. **Decided by the user 2026-12-21: keep this as is** (every currency word is the one `money` unit, no refusal, no conversion), so there is no task for it.

## Global Constraints

- Records keeps its own copy of the unit tables and date rules; `backend/llm/tracker_units.py` must stay equal to `backend/records/units.py` (`tests/records/test_normalize.py` checks it). Currency words stay as they are.
- The library imports nothing from `backend/records` (`tests/test_layout.py`).
- Amounts must be digits written in the user's message; values are never filled in.
- Never log message text or tool arguments.
- Commit as `type(scope): summary` with a short body; one logical change per commit; commit on `main`; ask before pushing.

## Review Focus

- "wait it was monday" right after saving two records: both change (today only the newest does).
- "also the netflix" with no amount or day: changes that record only, or asks one clear question, never a false card.
- A reply after tool errors only: no "ready to save", no "check the card", no "Updated".
- "3$" / "3 usd" / "5 inr": still accepted as `money`, unchanged by this plan (decided).
- A correction whose target word matches no record, or matches two: asks which, makes no card.

---

### Task 1: A reply never claims what the tools did not do

**Files:**
- Modify: `backend/llm/turn_control.py` (`closing_text`, `_CARD_CLAIM`)
- Modify: `backend/llm/graph/nodes.py` (hold the trackers specialist's text like `_held` does for news)
- Test: `tests/chat/test_card_claims.py`, `backend/llm/test_tracker_tools.py`

**Interfaces:**
- Produces: `TurnControl.tracker_errors: list[str]` (the user-safe text of each refused tracker call this turn) and `TurnControl.closing_text(reply)` unchanged in signature.

- [ ] **Step 1: Write failing tests**
  - `test_tracker_reply_is_replaced_when_every_call_errored`: a trackers turn whose calls all return `{"error": ...}` and whose model text is "Your Netflix record is ready to save on the card." ends with exactly the code's sentence (the last error, e.g. "Nothing was changed: <reason>"), not the model's text and not the model's text plus `NO_CARD_NOTE`.
  - `test_tracker_reply_is_kept_when_a_proposal_was_made`: same text, one touched proposal, text unchanged.
  - Extend `test_other_wordings_of_a_card_claim_are_caught` with "Updated to Monday; ready to save." and "Updated to 5, check the card."
- [ ] **Step 2: Run them; expect FAIL**: `DATABASE_KEY=test-key uv run pytest tests/chat/test_card_claims.py backend/llm/test_tracker_tools.py -n 0 -q`
- [ ] **Step 3: Implement.** First read how `nodes._held` and `render_citations` hold and then show the news agent's text. Hold the trackers specialist's text the same way; at the end, if the turn touched no tracker proposal and no clear card, replace the held text with `Nothing was changed: <first sentence of the last error in tracker_errors>`; else show it. `tracker_tools.run` appends its `InvalidInput` text to `control.tracker_errors`. Keep the existing append-note check for the other agents.
- [ ] **Step 4: Run; expect PASS**, then the full suite: `DATABASE_KEY=test-key make test`
- [ ] **Step 5: Commit** `fix(llm): trackers never claim a card the turn did not make`

### Task 2: A correction names its record

**Files:**
- Modify: `backend/llm/tracker_tools.py` (`_correct`), `backend/llm/tools/trackers.py` and `backend/llm/gemini_chat.py` (declaration, `_TOOL_FIELDS`, `_validate_arguments`), `backend/records/types.py` (published schema; `test_record_tools_come_from_list_record_types` keeps the two equal)
- Modify: `backend/llm/prompts/agents/trackers.txt`
- Test: `backend/llm/test_tracker_tools.py`

**Interfaces:**
- Consumes: `ports.records().tracker_list_records`, `tracker_newest_record_from(user_id, conversation_id)`.
- Produces: `correct_tracker_record(match: str | None, all_from_message: bool | None, category, amounts, date, note)`. `match` is a word of the record's note ("netflix"); `all_from_message=true` applies the change to every record the newest message made.

- [ ] **Step 1: Write failing tests** (saved records made from one message: momo food 500, netflix entertainment 3):
  - `test_correct_by_note_word_changes_only_that_record`: `match="netflix"`, `date="today"` returns one edit proposal for netflix; momo untouched.
  - `test_correct_all_from_message_changes_both`: `all_from_message=True`, message "wait it was monday" returns two edit proposals, both dated Monday.
  - `test_correct_match_with_no_record_asks`: `match="uber"` returns an error naming nothing matched.
  - `test_correct_match_with_two_records_asks`: two notes containing the word return "Several records match ... Ask which one."
  - `test_correct_without_match_still_targets_the_last_logged`: existing behaviour kept.
- [ ] **Step 2: Run; expect FAIL** (`correct_tracker_record` has no `match`).
- [ ] **Step 3: Implement** the two arguments in the declaration (schema, `_TOOL_FIELDS`, validation) and in `_correct`: choose targets from this chat's records by lower-cased word in `note`, or all records of the newest message's `source_hash`; the existing single-target and pending-proposal paths stay for calls with neither. Several proposals are returned the way `propose` returns several (`touch` each).
- [ ] **Step 4: Prompt.** In `trackers.txt` add one rule ("When the user says which record ('the netflix') or 'both', pass match or all_from_message; never ask for an amount the chat already shows") and one example without the live chat's wording (use a parking and a coffee record).
- [ ] **Step 5: Run the new tests and `DATABASE_KEY=test-key make test`; expect PASS.**
- [ ] **Step 6: Commit** `feat(llm): correct a named record or all of a message's records`

### Task 3: Live checks

**Files:**
- Modify: `scripts/agent_cases.json` (three trackers cases)

- [ ] **Step 1: Add cases** (messages not used in the prompt examples): vague week then a day; correct one of two saved records by name; correct both with one date. Expect `tracker_drafts` and no false card sentence.
- [ ] **Step 2: Run** `uv run python scripts/evaluate_agents.py run --label tracker-corrections --core --repeats 1` (about 30 Gemini calls, a key from another project) and `scripts/evaluate_routing.py run --label tracker-corrections --core --repeats 2`; `compare` each against the earlier run.
- [ ] **Step 3: Smoke check in the browser** per CLAUDE.md (`docker compose up --build -d`): repeat the chat of 2026-12-21 exactly, then "also the netflix" and "3$ on netflix" (it should still save as the money unit). Screenshot the cards narrow and wide. Report what was and was not checked.
- [ ] **Step 4: Commit** `test(agent): tracker correction and honest-reply cases`

## Known gaps left open

- Two different days in one new message still fall back to the model's date.
- The router sometimes names `transfer_to_trackers_correct_record`; it reroutes to trackers and is logged, so it works. Fix only if the routing evaluation shows a miss.
- CLAUDE.md needs a short note on `match` / `all_from_message`, and that `$`, `usd`, `inr` and `npr` are all the one `money` unit shown with `TRACKER_CURRENCY`, once these land.
