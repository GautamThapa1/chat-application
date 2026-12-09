// Pieces shared by the sidebar's library lists.
import { libraryId } from "../../chatStore.js";
import { useStore } from "../../StoreContext.js";
import Icon from "../Icon.jsx";

/** Markdown as one line of plain text, for a preview. */
export const plainPreview = (text) => String(text || "")
  .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
  .replace(/[*_`#>~|]+/g, "")
  .replace(/\s+/g, " ")
  .trim();

/** "2026-12-07 10:00:00" or "2026-12-07" -> "2026-12-07". */
export const isoDay = (value) => String(value || "").slice(0, 10);

/** A row whose title opens it. `children` is what shows when it is open. */
export function ItemRow({ section, item, title, meta, lead, onDelete, children }) {
  const { state, actions } = useStore();
  const id = libraryId(section, item);
  const list = state.library[section];
  const open = list.expanded === id;
  const bodyId = `library-${section}-${id}`;
  return (
    <li className={`library-item${open ? " open" : ""}`}>
      <div className="library-item-row">
        {lead}
        <button
          type="button"
          className="library-item-toggle"
          aria-expanded={open}
          aria-controls={bodyId}
          onClick={() => actions.toggleLibraryItem(section, id)}
        >
          <span className="library-item-title">{title}</span>
          {meta && <span className="library-item-meta">{meta}</span>}
        </button>
        {onDelete && (
          <button
            type="button"
            className="library-item-delete"
            title="Delete"
            aria-label={`Delete ${typeof title === "string" ? title : ""}`.trim()}
            disabled={list.busyId === id}
            onClick={onDelete}
          >
            <Icon name="trash" />
          </button>
        )}
      </div>
      {open && <div id={bodyId} className="library-item-body">{children}</div>}
    </li>
  );
}

/** Edit, and Delete unless the row has its own trash button, under an open library item. */
export function ItemActions({ section, id, withDelete = true }) {
  const { state, actions } = useStore();
  const busy = state.library[section].busyId === id;
  return (
    <div className="library-actions">
      <button type="button" className="button secondary" disabled={busy}
        onClick={() => actions.editLibraryItem(section, id)}>Edit</button>
      {withDelete && (
        <button type="button" className="button ghost danger-text" disabled={busy}
          onClick={() => void actions.deleteLibraryItem(section, id)}>Delete</button>
      )}
    </div>
  );
}

/** An editor with Save changes and Cancel, and the server's answer if it refused. */
export function EditForm({ section, id, onSave, children }) {
  const { state, actions } = useStore();
  const list = state.library[section];
  const busy = list.busyId === id;
  return (
    <form
      className="library-edit"
      onSubmit={(event) => {
        event.preventDefault();
        onSave();
      }}
    >
      {children}
      {list.editError && <p className="pending-error" role="alert">{list.editError}</p>}
      <div className="library-actions">
        <button type="submit" className="button primary" disabled={busy}>Save changes</button>
        <button type="button" className="button secondary" disabled={busy}
          onClick={() => actions.editLibraryItem(section, null)}>Cancel</button>
      </div>
    </form>
  );
}
