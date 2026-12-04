# Journal logging and retrieval: design

## Intent
A user mentions something from their life; Luma offers a journal draft with the date it
happened and saves it only after confirmation. Later the user finds entries by date or topic
and asks questions answered only from entries, with sources. Work and personal journals.

## Goals and non-goals
- Goals: draft then confirm; task and journal from one message; answers from entries only;
  explicit no-match reply; entries private to their owner; edit and delete.
- **English only:** journal detection, the memory guard, typed confirmations, periods, paging
  words and retrieval are designed and tested for English. A life event written in another
  language gets no draft offer; the card buttons work regardless.
- Not in this version: other languages, a Journal panel (chat and draft card only), attachments on entries,
  reminders about journaling, export.

## Approaches
- Saving: **stored draft with a card (chosen)**; typed "yes" only; prompt only.
- Answering: **a separate reading call that sees only the question and selected entries
  (chosen)**; a normal search tool plus prompt rules, which can blend in memories or guess.

## Rules
**Entry:** title, content, event date, created time, category (`work` | `personal`), up to
5 lowercase tags.

**Drafts:** nothing is an entry until confirmed. Card buttons Save, Edit, Dismiss. Typing
"yes" or "no" works only right after a reply that offered exactly one draft. Drafts survive
reload, expire after 24 hours, at most 5 per reply. A dismissed title and date is not
offered again in that chat. Offer only for things that happened, not plans or questions.

**Dates:** the model passes `today`, `yesterday`, `last <weekday>` or `YYYY-MM-DD`; code
resolves it in the user's timezone. None given means today. Vague wording: ask. No future dates.

**Typed replies (English, case and final punctuation ignored):** `yes`, `yes please` or `no`
answer a draft; `more`, `show more` or `next page` ask for the next page.

**Periods:** `today`, `yesterday`, `this_week`, `last_week` (Monday to Sunday), `this_month`,
`last_month`, `this_year`, `all`, `custom` with start and end. Code computes the range.

**Answers:** code selects the user's entries by period and category, ranked by topic when one
is given, and reads them a page of 50 at a time (content cut to 2,000 characters). The reading call gets only the user's
message and those entries, and returns an answer and the IDs used. Code drops unknown IDs.
No valid ID: "I found no journal entries about that for <range>." Otherwise the answer is
followed by "Sources: <title> (<date>)". A completed task counts only if it was also logged.

**Pagination:** newest first, or best topic match first. The matching entry IDs are fixed when
the question is asked, so pages neither repeat nor skip entries; deleted ones drop out. With
more than 50, the reply ends "Read entries 1–50 of 120. Reply \"more\" for the next page."
Each answer covers only its page and says so; it is not a summary of all pages. A page with
nothing relevant says that for that range of entries, and still offers the next one.
`list_journal_entries` pages the same way.

**Follow-ups:** "which of those was at work?", "tell me more about the second one", "and the
week before?". The router, which sees the chat, sets the new period, category and topic and
marks the question as a follow-up. The reading call gets the new message, up to 3 earlier
journal questions and the entries cited last time, in citation order, re-read from the
database. It never gets earlier answers, other chat or memories, so facts still come only
from entries. A follow-up that changes the period or topic selects entries afresh. This state
is kept per conversation and deleted with it; a new journal question resets it.

**Journal, not memory:** there is no tool that saves an entry directly. When a turn is routed
to the journal, `save_memory` is refused unless the message asks to remember. A life event
saved as a memory with no journal route remains possible; check it in the live run.

**Edit and delete:** by chat, and nothing changes until confirmed. Either makes a card (or
"yes"): an edit shows old and new values, a delete shows the entry. A confirmation is refused
if the entry changed or was deleted after the card was made. Dismissing leaves it as it was.
Regenerate changes no entry; it may offer a draft
again, including a dismissed one.

**Privacy:** every query filters by `user_id`; entry text goes to Gemini (reading and
embeddings), never to web search or logs. Deleting an entry removes it, its vector, drafts and
stored copies. Earlier chat replies that quoted it remain until the chat is deleted.

## How
- `items.kind` gains `journal`; new `journal_details`, `journal_drafts` and `journal_questions` tables. Existing
  databases rebuild `items` without losing rows, IDs or vectors.
- Embeddings use the existing queue, worker and vector table.
- Router gains `transfer_to_journal` (specialist: draft, list, update, delete) and
  `transfer_to_journal_question` (a node with no tool loop, like web search).
- Known limits: the router sees the chat, so a prompt rule keeps it from answering journal
  questions itself. Code checks which entries were cited, not that each sentence reads them
  correctly.
