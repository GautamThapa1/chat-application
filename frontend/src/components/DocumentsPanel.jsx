import { useRef, useState } from "react";
import { DOCUMENT_TYPES, documentStatus } from "../documentsStore.js";
import { useStore } from "../StoreContext.js";
import Icon from "./Icon.jsx";
import Notice from "./Notice.jsx";
import Spinner from "./Spinner.jsx";
import { formatDay } from "./draftParts.jsx";
import { isoDay } from "./library/parts.jsx";

const NO_TEXT = "No text was found in this file, so Luma cannot search it. A scanned PDF holds only pictures.";
const FAILED = "This document could not be indexed.";

function Rename({ doc, busy }) {
  const { actions } = useStore();
  const [title, setTitle] = useState(doc.title);
  return (
    <form className="library-edit" onSubmit={(event) => {
      event.preventDefault();
      void actions.renameDocument(doc.id, title);
    }}>
      <div className="journal-form">
        <label className="form-wide">
          Title
          <input name="title" value={title} maxLength={200} autoFocus
            onChange={(event) => setTitle(event.target.value)} />
        </label>
      </div>
      <div className="library-actions">
        <button type="submit" className="button primary" disabled={busy || !title.trim()}>Save changes</button>
        <button type="button" className="button secondary" disabled={busy}
          onClick={() => actions.editDocument(null)}>Cancel</button>
      </div>
    </form>
  );
}

/** Looks like the sidebar's ItemRow, for a list that is not in the sidebar. */
function Row({ doc }) {
  const { state, actions } = useStore();
  const { expanded, renaming, busyId } = state.documents;
  const open = expanded === doc.id;
  const busy = busyId === doc.id;
  const bodyId = `document-${doc.id}`;
  return (
    <li className={`library-item${open ? " open" : ""}`} aria-busy={busy}>
      <div className="library-item-row">
        <button type="button" className="library-item-toggle" aria-expanded={open} aria-controls={bodyId}
          onClick={() => actions.toggleDocument(doc.id)}>
          <span className="library-item-title">{doc.title}</span>
          <span className="library-date">
            {doc.pages > 0 ? `${doc.pages} page${doc.pages === 1 ? "" : "s"}, added ` : "Added "}
            {formatDay(isoDay(doc.created_at))}
          </span>
          <span className={`document-status is-${doc.status}`}>{documentStatus(doc)}</span>
        </button>
        <button type="button" className="library-item-delete" title="Delete" aria-label={`Delete ${doc.title}`}
          disabled={busy} onClick={() => void actions.deleteDocument(doc.id)}>
          <Icon name="trash" />
        </button>
      </div>
      {open && (
        <div id={bodyId} className="library-item-body">
          {doc.status === "no_text" && <p className="library-note">{NO_TEXT}</p>}
          {doc.status === "failed" && <p className="library-note">{FAILED}</p>}
          {renaming === doc.id ? <Rename doc={doc} busy={busy} /> : (
            <div className="library-actions">
              {doc.status === "failed" && (
                <button type="button" className="button secondary" disabled={busy}
                  onClick={() => void actions.retryDocument(doc.id)}>Retry</button>
              )}
              <button type="button" className="button secondary" disabled={busy}
                onClick={() => actions.editDocument(doc.id)}>Rename</button>
            </div>
          )}
        </div>
      )}
    </li>
  );
}

/** The file on its way, in the place its row will take. */
function UploadingRow({ name }) {
  return (
    <li className="library-item" role="status">
      <div className="library-item-row">
        <div className="library-item-toggle">
          <span className="library-item-title">{name}</span>
          <span className="document-status"><Spinner /> Uploading…</span>
        </div>
      </div>
    </li>
  );
}

/** The user's uploaded documents: upload, search by title, rename and delete. */
export default function DocumentsPanel() {
  const { state, actions } = useStore();
  const fileRef = useRef(null);
  const { items, total, query, loading, loaded, error, notice, uploading } = state.documents;
  const listed = total > 0 || Boolean(query) || Boolean(uploading);
  const upload = (
    <button type="button" className="button primary" disabled={Boolean(uploading)}
      onClick={() => fileRef.current?.click()}>Upload</button>
  );
  return (
    <div className="documents-panel" aria-busy={loading}>
      <div className="documents-column">
        <input id="document-file" ref={fileRef} type="file" className="visually-hidden"
          accept={DOCUMENT_TYPES} tabIndex={-1} aria-label="Document to upload"
          onChange={(event) => {
            const [file] = event.target.files;
            event.target.value = "";
            void actions.uploadDocument(file);
          }} />
        {listed && (
          <div className="documents-upload">
            <input id="document-search" type="search" placeholder="Search document titles"
              aria-label="Search document titles" maxLength={200} autoComplete="off" value={query}
              onChange={(event) => actions.searchDocuments(event.target.value)} />
            {upload}
          </div>
        )}
        {notice && <Notice error>{notice}</Notice>}
        {error && <Notice error onRetry={() => void actions.loadDocuments()}>{error}</Notice>}
        {loading && !loaded && <p className="library-empty" role="status"><Spinner /> Loading…</p>}
        {loaded && listed && !items.length && !uploading && <p className="library-empty">No matching documents</p>}
        {loaded && !listed && (
          <div className="library-empty">
            <p>No documents yet. Upload a lease, a manual or your notes, then ask Luma about it in any chat.</p>
            {upload}
          </div>
        )}
        <ul className="library-list">
          {uploading && <UploadingRow name={uploading} />}
          {items.map((doc) => <Row key={doc.id} doc={doc} />)}
        </ul>
        {items.length > 0 && items.length < total && (
          <button type="button" className="button ghost library-more" disabled={loading}
            onClick={() => void actions.loadDocuments({ more: true })}>Show more</button>
        )}
        <p className="documents-about">
          PDF, text or Markdown, up to 4 MB. Passages are sent to Google Gemini, which may use them to
          improve its products.
        </p>
      </div>
    </div>
  );
}
