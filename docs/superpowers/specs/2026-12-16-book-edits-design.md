# Books: edit like the journal and trackers

**Why.** Every saved-record type should feel the same. Books, behind
`RECORDS_BOOKS_ENABLED`, can only be listed and deleted in the sidebar, and a
book card in chat has no Edit, so books feel unfinished next to journal entries
and tracker records.

**Goals**
- Sidebar: an open book has Edit (title, author, finished date, rating 1–5 or
  none), then Save changes / Cancel, like the journal and trackers.
- Edit and delete send the version the list loaded. A stale one is refused
  with 409 and the shared "changed since you opened it" notice, and the list
  reloads (the `versioned` path in `chatStore.js`).
- Chat: a book card gets Edit, which opens the same form, like tracker cards.

**Non-goals.** The assistant still cannot edit or delete books (no new tools or
prompts). No delete-all for books.

**Anti-goals.** No new UI pattern: reuse `ItemRow`, `EditForm`, `ItemActions`,
`journal-form` and the card's Edit flow. No write while books are switched off:
every book route still answers "Books are turned off."

**Constraints**
- Records owns the data and the rules. `UpdateBook` uses the same checks as
  `CreateBook` (`books.validate`: length limits, no future date in the user's
  timezone).
- A book's version is a hash of its fields, made like a tracker record's
  (`trackers.version_of`). No schema change.
- An edit already applied succeeds (safe retry); a missing book is 404; a
  stale version is `FAILED_PRECONDITION`, which becomes HTTP 409.
- The books-off refusal is also `FAILED_PRECONDITION`. That is fine: the 409
  makes the browser reload, and the reload hides Books.
- A card's edits go through records' `Normalize` before `CreateBook`, which
  takes normalised fields only.

**Approaches**
1. *Version from a field hash (picked).* The same as trackers, with no
   migration and no new column.
2. *A version counter column.* Needs an `ALTER TABLE` and gains nothing over
   the hash, since a write that changes nothing changes no meaning.
3. *Last write wins, like notes.* Simpler, but books would then behave like
   notes rather than the journal and trackers, the very thing this fixes.

**Left to the builder.** The form's component layout. Exact field order: title,
author, finished date, rating, matching the card.
