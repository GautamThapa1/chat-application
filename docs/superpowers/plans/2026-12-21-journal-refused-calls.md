# Journal calls that make no card Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When a journal call is refused (nothing to change, already saved, already dismissed, entry not found, too many drafts), the reply says so, never "Your entry is ready to confirm on the card" with no card.

**Architecture:** The cure the trackers and books already have (`docs/superpowers/plans/2026-12-21-books-no-op-change.md`): `journal_tools` keeps each refusal's reason on the turn (`TurnControl.journal_errors`), the journal specialist's text is held (`nodes.HELD_AGENTS`), and `nodes._release_card_text` replaces a held reply that claims a card, when every journal call was refused, with `Nothing was changed. <reason>`. Two journal-only extras: the refusal texts are rewritten so their first sentence is fit for the user, and the claim check learns the journal's own wording ("ready to confirm").

**Tech Stack:** Python (`backend/llm`), pytest, one live evaluation case (a few Gemini calls).

**Spec:** the books plan above (same design); CLAUDE.md "Journal" and "Record proposals".

## The gap, from the code

`journal_tools._draft` refuses with `ports.InvalidInput` in six places, and `run` turns each into `{"error": ...}`:

| Refusal today | Seen by the model as |
|---|---|
| "Nothing to change: ask the user what to change. For a draft that is not saved yet, tell them to use its Edit button." | the edit repeats the saved entry (the books bug) |
| "This entry is already saved. Say so." | a create the message already saved (Regenerate) |
| "The user already dismissed this entry. Do not offer it again." | a create the user dismissed |
| "Only 5 journal drafts can be made in one reply. Tell the user which were left out." | the 5-draft cap |
| "Journal entry not found." (returned, not raised) | an id that no longer exists |
| "Journal changes need a saved chat." | no conversation |

The journal specialist streams its text, and its prompt example is "Your entry is ready to confirm on the card", so after any refusal the model can still write that, and `closing_text` only adds "No card was made" after the false claim has streamed. Two things differ from the books fix:

1. The model-only sentences here start with `Say`, `Do not` and `Tell`; `nodes._TO_THE_MODEL` strips only `Ask`, `Make no call` and `Tell`, so "Do not offer it again" and "Say so" would be shown to the user. Several reasons also read "The user ...", which is wrong in a reply to the user.
2. The claim check (`turn_control._CARD_CLAIM`) catches "on the card" but not "ready to confirm" without it.

Holding the text is safe for the journal: the typed `yes`/`no` offer line ("Journal draft ... is waiting: reply yes ...") is written by `closing_text` after the reply, not by the model, so it does not depend on streaming.

## Global Constraints

- The journal text is held like news, trackers and books: a Stop during that call saves no partial text, and the reply is not streamed word by word. Say so in CLAUDE.md.
- User-facing first sentence, model-only last sentence. The model-only sentence starts with `Ask`, `Tell`, `Say`, `Do not` or `Make no call`.
- Unchanged: `journal_question` (no model call, no tools), the typed yes/no answers, the delete-all card, the "open the entry on its card" path (`update_journal_entry` with only an `entry_id`), Regenerate rules, the 5-draft cap itself.
- Not logged: the reasons contain no entry text beyond the title, and logs never get them (they stay on the turn object only, as for books).

## Review Focus

- **Edit repeating the saved entry** ("change the title of my Nagarkot entry to Hike to Nagarkot"): the reply says "Nothing was changed. "Hike to Nagarkot" already has title Hike to Nagarkot." and makes no card, no yes/no offer.
- **Partly new edit** ("title X, same category") still makes a card and keeps the model's sentence.
- **Dismissed then re-sent, already saved, 5-draft cap, entry gone:** each shows its own readable reason after a card claim, and none shows "The user", "Do not" or "Say so".
- **Edit-myself path** (`update_journal_entry(entry_id)` only) still opens the card and the reply is untouched.
- **A reply with no claim after a refusal** ("That entry already has that title.") is left alone; a question the model asks is left alone.
- **Normal draft** keeps the model's sentence and the offer line; Stop during the journal call saves no partial text.

---

### Task 1: Readable refusals, and keep them on the turn

**Files:**
- Modify: `backend/llm/journal_tools.py` (`_draft`, `run`)
- Modify: `backend/llm/turn_control.py` (one field, and `_CARD_CLAIM`)
- Modify: `backend/llm/graph/nodes.py` (`_TO_THE_MODEL`)
- Test: `backend/llm/test_journal_tools.py`, `tests/chat/test_card_claims.py`

**Interfaces:**
- Produces: `TurnControl.journal_errors: list` (refusal texts of this turn's journal draft calls, newest last).
- Produces: refusals written as `<user sentence>. <model sentence>`, for example `"Hike to Nagarkot" already has title Hike to Nagarkot. Ask the user what to change instead.` (`_already_has(before, changes)`, the same helper shape as `book_tools._already_has`: it names the requested fields that already match: title, content ("the same text"), category, tags).
- Produces: `_TO_THE_MODEL` also strips a sentence starting `Say` or `Do not`; `claims_a_card` also matches "ready to confirm" and "waiting for you to confirm".

- [ ] **Step 1: Write the failing tests.** In `backend/llm/test_journal_tools.py`: (a) `update_journal_entry` with the saved title returns an `error` starting `"<title>" already has title <title>.` and `control.journal_errors` holds it; (b) title unchanged but a new category still makes an edit card and records no error; (c) a create the user dismissed returns an error whose text starts `You dismissed this entry earlier.` and has no "The user"; (d) a create already saved from this message (regenerating) starts `This entry is already saved.`; (e) an unknown `entry_id` records `"Journal entry not found."`. In `tests/chat/test_card_claims.py`: `claims_a_card("Your entry is ready to confirm.")` is true; "I confirmed it with you" is false.
- [ ] **Step 2: Run to verify they fail:** `DATABASE_KEY=test-key uv run pytest backend/llm/test_journal_tools.py tests/chat/test_card_claims.py -q -n 0`. Expected: FAIL (no `journal_errors`, old wording).
- [ ] **Step 3: Implement** the field, the helper and rewording for the five texts in the table (keep the model sentence last), record in `run`'s `except` branch and for the returned `_NOT_FOUND`, extend the two regexes. Run the tracker and book tests too: their reasons must still be cut at the same place.
- [ ] **Step 4: Run to verify they pass:** same command plus `tests/chat/test_supervisor.py -k tracker or book`. Expected: PASS.

### Task 2: Hold the journal text

**Files:**
- Modify: `backend/llm/graph/nodes.py` (`HELD_AGENTS`, `_release_held`)
- Test: `tests/chat/test_supervisor.py`

**Interfaces:**
- Consumes: `TurnControl.journal_errors`, `control.touched_proposals("journal")`, `_release_card_text` (from the books plan).
- Produces: `HELD_AGENTS = ("news", "trackers", "books", "journal")`; `_release_held("journal", ...)` calls `_release_card_text("journal", control.journal_errors, ...)`.

- [ ] **Step 1: Write the failing tests** with a `_journal_turn` helper modelled on `_book_turn`: (a) an entry saved with title "Hike to Nagarkot", the model calls `list_journal_entries` then `update_journal_entry(entry_id, title="Hike to Nagarkot")` and writes "Your entry is ready to confirm on the card.": the reply starts `Nothing was changed. "Hike to Nagarkot" already has title Hike to Nagarkot.`, has no "ready to confirm" and no "Ask the user", and ends with no yes/no offer; (b) a real edit keeps the model's sentence and ends with the offer line; (c) a reply with no card claim after a refusal is unchanged; (d) the edit-myself call (only `entry_id`) still produces its card and its sentence.
- [ ] **Step 2: Run to verify they fail:** `DATABASE_KEY=test-key uv run pytest tests/chat/test_supervisor.py -q -n 0 -k journal_turn`. Expected: (a) FAIL, the others pass.
- [ ] **Step 3: Implement** the two lines above.
- [ ] **Step 4: Run to verify they pass,** then the whole file and `tests/test_turn_logging.py` (a marker string must still not reach any log line). Expected: PASS.

### Task 3: Prompt, live case, docs

**Files:**
- Modify: `backend/llm/prompts/agents/journal.txt` (Reply: after a refused call never claim a card; one example)
- Modify: `scripts/agent_cases.json` (one case), `CLAUDE.md` (Journal paragraph)
- Test: `tests/chat/test_system_prompt.py`

- [ ] **Step 1: Write the failing prompt test** (the journal prompt tells the model to claim no card after a refused call and not to count earlier replies), run it, expect FAIL.
- [ ] **Step 2: Add the rule and an example** to `journal.txt` (a message that is not one of the evaluation cases'), run the test, expect PASS.
- [ ] **Step 3: Add the case** `journal-edit-same-title`: setup one entry "Hike to Nagarkot"; message "rename my Nagarkot journal entry to Hike to Nagarkot"; expect `journal_drafts: 0`, `no_tools: ["delete_journal_entry", "clear_journal"]`, `reply_lacks: ["ready to confirm", "on the card"]`.
- [ ] **Step 4: Verify live, small budget:** throwaway records service on a fresh `RECORDS_DB_PATH`, then `uv run python scripts/evaluate_agents.py run --label journal-no-op --only journal- --repeats 1 --max-calls 25`. Expected: the new case and the existing `journal-` cases pass (about 20 calls; the journal edit uses about 5 model calls each).
- [ ] **Step 5: Run everything and commit:** `DATABASE_KEY=test-key make test` (twice, since the supervisor tests share a cache in parallel runs), `docker compose up --build -d`, one commit `fix(llm): a journal change that changes nothing says so`, with the repo's body and `Co-Authored-By` line. CLAUDE.md: the Journal paragraph says its text is held and a refused call's reason replaces a false card claim.

## What this does not do

- **The model can still say something odd after a refusal** if it makes no card claim (for example "Done!"); only card claims are caught.
- **No change to `journal_question`** (it has no model call and replies in fixed text).
- **Refused calls that are not drafts** (a `list_journal_entries` page error) are not recorded: they make no card claim.

## Self-review

- Coverage: the six refusals (Task 1), the false claim (Task 2), prompt, live case and docs (Task 3); each Review Focus line maps to a test in Tasks 1 and 2.
- Types: `journal_errors`, `_release_card_text("journal", ...)` and `_already_has` have the same names in all three tasks and match the books plan.
- Proportion: three small tasks, no schema, route, proto or frontend change.
