import { useStore } from "../../StoreContext.js";
import { stars } from "../BookCard.jsx";
import { formatDay } from "../draftParts.jsx";
import { ItemRow } from "./parts.jsx";

function Book({ book }) {
  const { actions } = useStore();
  return (
    <ItemRow
      section="books"
      item={book}
      title={book.title}
      onDelete={() => void actions.deleteLibraryItem("books", book.id)}
      meta={<span className="library-date">{formatDay(book.finished_on)}</span>}
    >
      {book.author && <p className="library-note">{book.author}</p>}
      {book.rating > 0 && <p className="library-note" aria-label={`${book.rating} out of 5`}>{stars(book.rating)}</p>}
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
