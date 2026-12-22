# Book change that changes nothing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Asking for a book change the book already has ("change the rating to 4 stars" when it is 4) gets a true reply ("Deadnote is already rated 4 stars; nothing was changed"), never "Book change ready" with no card.

**Architecture:** Same cure the trackers got: `book_tools` records a refused call's reason on the turn, the books specialist's text is held (like news and trackers), and if the held text claims a card while every book call was refused, code replaces it with "Nothing was changed. <reason>". The refusal for "nothing to change" is reworded so its reason is something a user can read.

**Tech Stack:** Python (`backend/llm`), pytest, the evaluation scripts (live Gemini, a few calls).

**Spec:** the pasted chat of 2026-12-21 (below), `docs/superpowers/plans/2026-12-21-tracker-corrections.md` Task 1 (the tracker version of this fix).

## What happened in the chat

1. "change the ratings to 4 stars": `update_book` made a card (5 → 4), the user pressed Apply, the book is now 4 stars.
2. The same message again: `update_book` was refused, because `book_tools._change` finds `fields == before` and raises "Nothing to change: ask the user what to change. For a draft that is not saved yet, tell them to use its Edit button." (the second sentence is wrong here: the book is saved).
3. The model ignored the refusal and copied the previous reply from the history ("📚 Book change ready. Press Apply on the card..."). The tail note "No card was made..." came from `closing_text`, after the false claim had already streamed. No change line was written, since nothing changed.

The books specialist is the one agent with cards whose text is still streamed, so nothing can take the claim back.

## Global Constraints

- The books text is held like news and trackers (`nodes.HELD_AGENTS`): a Stop during that call saves no partial text, and the reply is not streamed word by word. Say so in CLAUDE.md.
- The reason shown to the user is the refusal's text with the model-only instructions cut off (`nodes._TO_THE_MODEL`: a sentence starting `Ask`, `Make no call` or `Tell`). Put the model-only part in such a sentence.
- Regenerate, Stop, `delete_book` and `propose_book_record` behave as today.
- Replies need no live evaluation beyond the one new case (a few Gemini calls, books on).

## Review Focus

- **Same change twice, after it was applied:** replies "already rated 4 stars", makes no card, claims none (the reported bug).
- **Several fields, only some already equal:** "title Dune, rating 4" when only the rating matches still makes a card for the title change and the card's `Was` block is right.
- **A different change right after:** "make it 3 stars" still makes a card; the held text is not replaced when a card was made.
- **Refused for another reason:** a book id not listed, or the 5-card cap, also gets "Nothing was changed. <reason>" if the model claims a card; a reply that asks a question is left alone.
- **A reply with no claim:** left as the model wrote it (for example "Deadnote is already at 4 stars").
- **Regenerate of the second message:** still says nothing changed; `allow_writes` blocks do not break the held text.

---

### Task 1: A readable "nothing to change" refusal and a place to keep refusals

**Files:**
- Modify: `backend/llm/book_tools.py` (`_change`, `run`)
- Modify: `backend/llm/turn_control.py` (one field)
- Test: `tests/chat/test_books_chat_edits.py`

**Interfaces:**
- Produces: `TurnControl.book_errors: list` (the refusal texts of this turn's book calls, newest last), the book twin of `tracker_errors`.
- Produces: `_change` raises `ports.InvalidInput(f'"{title}" already has {what}. Nothing was changed. Ask the user what to change instead.')` where `what` joins the requested fields that equal the saved ones (`rating 4`, `author Gu Zhen Ren`, `title Deadnote`, `finished date ...`).

- [ ] **Step 1: Write the failing tests** in `tests/chat/test_books_chat_edits.py`: (a) `update_book` with the saved rating returns `error` starting `"Dune" already has rating 5.` (use the file's `DUNE` book) and `control.book_errors` holds it; (b) asking for title and rating when only the rating is unchanged still makes an edit card; (c) a refused `delete_book` of an unknown id appends to `book_errors` too.
- [ ] **Step 2: Run to verify they fail:** `DATABASE_KEY=test-key uv run pytest tests/chat/test_books_chat_edits.py -q -n 0`. Expected: FAIL (`book_errors` missing, old wording).
- [ ] **Step 3: Implement:** add the field to `TurnControl`; in `run`'s `except` branch append `message` to `control.book_errors` when `control` is not `None`; reword the `_change` refusal as above, the model-only advice in a sentence starting `Ask`.
- [ ] **Step 4: Run to verify they pass:** same command. Expected: PASS.

### Task 2: Hold the books text and never let it claim a missing card

**Files:**
- Modify: `backend/llm/graph/nodes.py` (`HELD_AGENTS`, `_release_tracker_text` → generic, `_release_held`)
- Test: `tests/chat/test_supervisor.py`

**Interfaces:**
- Consumes: `TurnControl.book_errors`, `control.touched_proposals("book")`, `claims_a_card` (Task 1; existing).
- Produces: `_release_card_text(kind: str, errors: list, held, separator, control, writer) -> str`, which `_release_held` calls for `trackers` (errors `tracker_errors`, kind `tracker`) and `books` (`book_errors`, `book`); behaviour for trackers must not change.

- [ ] **Step 1: Write the failing tests** with a `_book_turn` helper modelled on `_tracker_turn` in `tests/chat/test_supervisor.py`: (a) a saved book at rating 4, the model calls `update_book(rating=4)` then writes "📚 Book change ready. Press Apply on the card to change it.": the reply starts `Nothing was changed. "Dune" already has rating 4.` and contains neither "ready" nor "Press Apply"; (b) a real change (rating 3) keeps the model's sentence and has a card; (c) a refused call followed by a reply that makes no claim ("It is already at 4 stars.") is unchanged. Keep the existing tracker tests green.
- [ ] **Step 2: Run to verify they fail:** `DATABASE_KEY=test-key uv run pytest tests/chat/test_supervisor.py -q -n 0 -k "book_turn or books"`. Expected: FAIL (the claim passes through).
- [ ] **Step 3: Implement** the generalisation: add `"books"` to `HELD_AGENTS`, parametrise the release function as in Interfaces, reuse `_TO_THE_MODEL` to cut the model-only sentence.
- [ ] **Step 4: Run to verify they pass:** same command plus `tests/chat/test_card_claims.py`. Expected: PASS.

### Task 3: Prompt, live check, docs

**Files:**
- Modify: `backend/llm/prompts/agents/books.txt` (Reply section: after a refused call, never write "ready" or "press Apply"; say what the refusal says)
- Modify: `scripts/agent_cases.json` (one case), `CLAUDE.md` (Books paragraph: text held, refusals replace a false card claim)
- Test: `tests/chat/test_system_prompt.py` (books prompt contains the new rule)

- [ ] **Step 1: Write the failing prompt test** (the books prompt says that after a refused book call the reply must not mention a card), run it, expect FAIL.
- [ ] **Step 2: Add the rule** to `books.txt`; run the test, expect PASS.
- [ ] **Step 3: Add the case** `books-change-same-rating` (setup: Babel, rating 4; message "change the rating of Babel to 4 stars"; expect `book_drafts: []`, `no_tools: ["delete_book"]`, `reply_lacks: ["ready"]`, `reply_has: ["4"]`).
- [ ] **Step 4: Verify live, with a small budget:** throwaway records service with `RECORDS_BOOKS_ENABLED=1` and a fresh `RECORDS_DB_PATH`, then `uv run python scripts/evaluate_agents.py run --label books-no-op --only books- --repeats 1 --max-calls 15`. Expected: the new case and the other three `books-` cases pass (about 10 calls).
- [ ] **Step 5: Run everything and commit:** `DATABASE_KEY=test-key make test` (all pass), `docker compose up --build -d`, then commits `fix(llm): a book change that changes nothing says so` (Tasks 1 and 2) and `docs`/`test` for the rest, with the repo's body and `Co-Authored-By` line.

## What this does not do

- **The journal has the same hole.** `journal_tools.py` also refuses "Nothing to change" and its text is also streamed. It is left alone here, because holding journal text touches the typed yes/no offer; a follow-up plan can reuse `_release_card_text`.
- **No fix for the model copying old replies from the history.** The hold makes it harmless for books and trackers, not impossible.

## Self-review

- Coverage: the false claim (Task 2), the misleading reason (Task 1), the prompt, a live case and docs (Task 3). The Review Focus lines map to tests in Tasks 1 and 2.
- Types: `book_errors`, `_release_card_text` and the refusal wording are the same names in all three tasks.
- Proportion: three small tasks, no schema, route or frontend change.
