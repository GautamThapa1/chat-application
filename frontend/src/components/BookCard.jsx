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
      <label>Author<input name="author" maxLength={200} value={form.author} onChange={set("author")} /></label>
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

/** A book the user finished, saved only when they press Save. */
export default function BookCard({ chat, draft }) {
  const { actions } = useStore();
  const [form, setForm] = useState(null); // set while editing
  return (
    <article className={`pending-card book-card${draft.done ? " is-done" : ""}`}>
      <CardLabel done={Boolean(draft.done)}>{draft.done || "Book read"}</CardLabel>
      {form && !draft.done ? <BookEditor form={form} setForm={setForm} /> : (
        <>
          <h3 className="pending-title">{draft.title}</h3>
          <div className="pending-meta">
            {draft.author && <span>{draft.author}</span>}
            <span>finished <Day iso={draft.finished_on} /></span>
            {draft.rating > 0 && <span aria-label={`${draft.rating} out of 5`}>{stars(draft.rating)}</span>}
          </div>
        </>
      )}
      {draft.error && <p className="pending-error" role="alert">{draft.error}</p>}
      {!draft.done && (
        <CardActions
          busy={draft.busy}
          yes="Save"
          onYes={() => void actions.answerBookDraft(chat, draft, true, form && bookFieldsOf(form))}
          edit="Edit"
          onEdit={!form ? () => setForm(bookFormOf(draft)) : null}
          no="Dismiss"
          onNo={() => void actions.answerBookDraft(chat, draft, false)}
        />
      )}
    </article>
  );
}
