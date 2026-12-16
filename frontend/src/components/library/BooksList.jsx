import { useState } from "react";
import { useStore } from "../../StoreContext.js";
import { BookEditor, bookFieldsOf, bookFormOf, stars } from "../BookCard.jsx";
import { formatDay } from "../draftParts.jsx";
import { EditForm, ItemActions, ItemRow } from "./parts.jsx";

function Editing({ book }) {
  const { actions } = useStore();
  const [form, setForm] = useState(() => bookFormOf(book));
  return (
    <EditForm section="books" id={book.id}
      onSave={() => void actions.saveLibraryEdit("books", book.id, bookFieldsOf(form))}>
      <BookEditor form={form} setForm={setForm} />
    </EditForm>
  );
}

function Book({ book }) {
  const { state, actions } = useStore();
  const editing = state.library.books.editing === book.id;
  return (
    <ItemRow
      section="books"
      item={book}
      title={book.title}
      onDelete={() => void actions.deleteLibraryItem("books", book.id)}
      meta={
        <>
          <span className="library-preview">
            {[book.author, book.rating > 0 ? stars(book.rating) : ""].filter(Boolean).join(" · ")}
          </span>
          <span className="library-date">{formatDay(book.finished_on)}</span>
        </>
      }
    >
      {editing ? <Editing book={book} /> : (
        <>
          {book.author && <p className="library-note">{book.author}</p>}
          {book.rating > 0 && <p className="library-note" aria-label={`${book.rating} out of 5`}>{stars(book.rating)}</p>}
          <ItemActions section="books" id={book.id} />
        </>
      )}
    </ItemRow>
  );
}

export default function BooksList() {
  const { state } = useStore();
  return (
    <ul className="library-list">
      {state.library.books.items.map((book) => <Book key={book.id} book={book} />)}
    </ul>
  );
}
