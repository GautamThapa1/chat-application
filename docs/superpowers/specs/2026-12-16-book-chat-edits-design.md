# Changing books from the chat, and no duplicate on Regenerate

Date: 2026-12-16. Follows `2026-12-16-book-edits-design.md` (sidebar edits).

## Why

Books can be edited and deleted from the sidebar and the card, but not by
asking in chat, unlike journal entries and tracker records. Regenerating a
reply whose book card was saved offers the same book again, and saving it
makes a second copy.

## Goals

- "Dune was actually a 5" / "delete Emma from my books" works in chat, through
  a card, like trackers: nothing changes until the user presses the card's
  button, and a book changed since the card was made is refused.
- Regenerate makes no new card for a book already saved from this chat.

## Non-goals and anti-goals

- The model never writes a book itself: edit and delete are cards (the
  "Design consistency" rule: deletes and composed content wait for the user).
- No duplicate check on a new message: re-reading a book is real, so a new
  message that names it again still drafts it.
- Regenerate never makes edit or delete cards (as with journal and trackers).

## Approaches

1. **Cards like trackers (picked).** `list_books`, `update_book` and
   `delete_book` tools only make proposals; Save/Delete applies them in the
   web app with the version the card was made from. Reuses the proposal
   machinery, the sidebar's versioned `UpdateBook`/`DeleteBook`, and the
   card's look.
2. Let the model call `UpdateBook` directly with an Undo card, like notes.
   Rejected: books are composed records, which wait for Save in this app, and
   deletes always wait for a card.
3. Block duplicates in records (unique title per user). Rejected: re-reading is
   real, and it would also block the user's own sidebar and card saves.

## Design

- **Records:** `GetBook(id)` returns the book (with its version) or
  `NOT_FOUND`; off, `FAILED_PRECONDITION` like the other book RPCs.
- **Ports:** `RecordsPort.book_get(user_id, book_id) -> dict | None`;
  `book_list` rows carry `version` and `conversation_id`.
- **Tools** (books specialist, `gemini_chat.py`, `AGENTS`):
  - `list_books()`: newest 50, `book_id`, title, author, finished_on, rating.
  - `update_book(book_id, title?, author?, date?, rating?)`: an edit proposal
    with the book's current values plus the changes, through `Normalize`;
    nothing to change is an error for the model. Status "📚 Book change ready".
  - `delete_book(book_id)`: a delete proposal. Status "🗑️ Delete card ready".
  - Both need a `book_id` a result gave this turn (`_CHANGES_BY_ID`), are
    `WRITE_TOOLS` (so blocked on Regenerate) and reload the Books section.
- **Saving** (`record_logic._apply_book`): edit → `UpdateBook` with the
  card's `base_version` (card edits through `Normalize` first); delete →
  `DeleteBook` with it. Stale or missing → "This record changed after the card
  was made. Ask again."; books off → "Books are turned off.". Key
  `proposal:<id>` as before.
- **Card** (`BookCard.jsx`, like `TrackerCard`): label "Book read" / "Change
  book" / "Delete book"; buttons Save/Dismiss, Apply/Keep as is, Delete
  book/Keep (red); Edit on create and edit cards; an edit shows old values
  struck out (`before`, from `GetBook`); a delete is struck through once done.
  Done labels "Saved", "Book updated", "Book deleted".
- **Regenerate:** `propose_book_record` while regenerating looks for a saved
  book from this chat with the same title (case-insensitive) among the newest
  100; if found it returns "Already saved" and makes no card.
- **Prompts:** the books agent learns list/update/delete (list first, a
  numbered list when the book is unclear); the router's book lines send
  "change/delete a book" to books.
- Evaluations: routing and agent runs before and after; new routing cases for
  changing and deleting a book.

## Left to the builder

Exact prompt wording, test names, and where helpers live.
