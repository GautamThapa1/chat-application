import { useState } from "react";
import { useStore } from "../StoreContext.js";
import { CardActions, CardLabel, Day } from "./draftParts.jsx";

/** "★★★★☆" for a rating of 1 to 5; nothing for 0. */
export const stars = (rating) => (rating ? "★".repeat(rating) + "☆".repeat(5 - rating) : "");

/** The editable fields of a book, as form values. */
export const bookFormOf = (book) => ({
  title: book.title, author: book.author || "", finished_on: book.finished_on,
  rating: String(book.rating || 0),
});

/** Form values back to book fields. */
export const bookFieldsOf = (form) => ({
  title: form.title, author: form.author, finished_on: form.finished_on, rating: Number(form.rating),
});

/** Title, author, finished date and rating: the card's Edit and the sidebar's. */
export function BookEditor({ form, setForm }) {
  const set = (name) => (event) => setForm({ ...form, [name]: event.target.value });
  return (
    <div className="journal-form">
      <label>Title<input name="title" maxLength={200} value={form.title} onChange={set("title")} /></label>
      <label>Author<input name="author" maxLength={120} value={form.author} onChange={set("author")} /></label>
      <label>Finished
        <input name="finished_on" type="date" value={form.finished_on} onChange={set("finished_on")} />
      </label>
      <label>Rating
        <select name="rating" value={form.rating} onChange={set("rating")}>
          <option value="0">No rating</option>
          {[1, 2, 3, 4, 5].map((n) => <option key={n} value={String(n)}>{n} of 5</option>)}
        </select>
      </label>
    </div>
  );
}

const HEADINGS = { create: "Book read", edit: "Change book", delete: "Delete book" };
const YES = { create: "Save", edit: "Apply", delete: "Delete book" };
const NO = { create: "Dismiss", edit: "Keep as is", delete: "Keep" };

/** The book; an edit card strikes out the old value of each field it changes. */
function Book({ book, before }) {
  const changed = (name) => before && String(before[name] ?? "") !== String(book[name] ?? "");
  return (
    <>
      <h3 className="pending-title">
        {changed("title") && <><s className="pending-was">{before.title}</s> </>}
        {book.title}
      </h3>
      <div className="pending-meta">
        {changed("author") && before.author && <s className="pending-was">{before.author}</s>}
        {book.author && <span>{book.author}</span>}
        <span>
          finished {changed("finished_on") && <s className="pending-was"><Day iso={before.finished_on} /></s>}
          <Day iso={book.finished_on} />
        </span>
        {changed("rating") && <s className="pending-was">{stars(before.rating) || "No rating"}</s>}
        {book.rating > 0 && <span aria-label={`${book.rating} out of 5`}>{stars(book.rating)}</span>}
      </div>
    </>
  );
}

/** A book to save, change or delete from the chat: nothing happens until the
 * user presses the card's button. */
export default function BookCard({ chat, draft }) {
  const { actions } = useStore();
  const [form, setForm] = useState(null); // set while editing
  const action = draft.action || "create";
  const removing = action === "delete";
  const before = action === "edit" ? draft.before : null;
  return (
    <article className={`pending-card book-card${draft.done ? " is-done" : ""}${removing ? " is-removal" : ""}`}>
      <CardLabel done={Boolean(draft.done)}>{draft.done || HEADINGS[action]}</CardLabel>
      {form && !draft.done ? <BookEditor form={form} setForm={setForm} /> : <Book book={draft} before={before} />}
      {draft.error && <p className="pending-error" role="alert">{draft.error}</p>}
      {!draft.done && (
        <CardActions
          busy={draft.busy}
          yes={YES[action]}
          yesKind={removing ? "danger" : "primary"}
          onYes={() => void actions.answerBookDraft(chat, draft, true, form && bookFieldsOf(form))}
          edit="Edit"
          onEdit={!form && !removing ? () => setForm(bookFormOf(draft)) : null}
          no={NO[action]}
          onNo={() => void actions.answerBookDraft(chat, draft, false)}
        />
      )}
    </article>
  );
}
