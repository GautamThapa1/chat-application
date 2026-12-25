import { useRef, useState } from "react";
import { DOCUMENT_TYPES, documentStatus, isWorking } from "../documentsStore.js";
import { useStore } from "../StoreContext.js";
import Icon from "./Icon.jsx";
import Notice from "./Notice.jsx";
import Spinner from "./Spinner.jsx";
import { formatDay } from "./draftParts.jsx";
import { isoDay } from "./library/parts.jsx";

const NO_TEXT = "No text was found in this file, so Luma cannot search it. A scanned PDF holds only pictures.";
const FAILED = "This document could not be indexed.";
const NOT_READ = "Luma cannot read text or charts inside pictures, so its answers leave these pages out.";
const UPDATE_FAILED = "The new version could not be indexed. The current one is still used.";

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

const size = (bytes) => (bytes < 1_000_000
  ? `${Math.max(1, Math.round(bytes / 1000))} KB` : `${(bytes / 1_000_000).toFixed(1)} MB`);

const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

// [heading, class]: a narrow screen keeps the name, the status and the trash button.
const COLUMNS = [
  ["Name", ""], ["Pages", "number"], ["Passages", "number"], ["Size", "number"], ["Added", "number"],
  ["Embedding calls", "number"], ["Status", "document-status"],
];
const NUMBERS = COLUMNS.filter(([, kind]) => kind === "number").map(([heading]) => heading);

function Status({ doc }) {
  return (
    <td className={`document-status is-${doc.replacement?.status || doc.status}`}>
      {isWorking(doc) && <Spinner />}{documentStatus(doc)}
    </td>
  );
}

/** One document; its name opens a second row with what can be done to it. */
function Row({ doc }) {
  const { state, actions } = useStore();
  const { expanded, renaming, busyId, replacing } = state.documents;
  const fileRef = useRef(null);
  const open = expanded === doc.id;
  const busy = busyId === doc.id;
  const updateFailed = doc.replacement?.status === "failed";
  const someUnread = doc.picture_pages > 0 && doc.status !== "no_text"; // that one says it all
  const bodyId = `document-${doc.id}`;
  return (
    <tbody className={`document-row${open ? " open" : ""}`} aria-busy={busy}>
      <tr>
        <th scope="row">
          <button type="button" className="document-name" aria-expanded={open} aria-controls={bodyId}
            title={doc.title} onClick={() => actions.toggleDocument(doc.id)}>
            <span className="document-title">{doc.title}</span>
            <span className="document-brief">
              {[doc.pages > 0 && count(doc.pages, "page"), count(doc.embed_calls, "embedding call")]
                .filter(Boolean).join(", ")}
            </span>
            {someUnread && (
              <span className="document-unread">
                {doc.picture_pages} of {count(doc.pages, "page")} not read: {doc.picture_pages === 1 ? "a picture" : "pictures"}
              </span>
            )}
          </button>
        </th>
        <td className="number">{doc.pages || "–"}</td>
        <td className="number">{doc.chunks}</td>
        <td className="number">{size(doc.size_bytes)}</td>
        <td className="number">{formatDay(isoDay(doc.created_at))}</td>
        <td className="number">{doc.embed_calls}</td>
        <Status doc={replacing === doc.id ? { status: "uploading" } : doc} />
        <td className="document-delete">
          <button type="button" className="library-item-delete" title="Delete" aria-label={`Delete ${doc.title}`}
            disabled={busy} onClick={() => void actions.deleteDocument(doc.id)}>
            <Icon name="trash" />
          </button>
        </td>
      </tr>
      {open && (
        <tr id={bodyId} className="document-body">
          <td colSpan={COLUMNS.length + 1}>
            {doc.status === "no_text" && <p className="library-note">{NO_TEXT}</p>}
            {someUnread && <p className="library-note">{NOT_READ}</p>}
            {doc.status === "failed" && <p className="library-note">{FAILED}</p>}
            {updateFailed && <p className="library-note">{UPDATE_FAILED}</p>}
            {renaming === doc.id ? <Rename doc={doc} busy={busy} /> : (
              <div className="library-actions">
                {(doc.status === "failed" || updateFailed) && (
                  <button type="button" className="button secondary" disabled={busy}
                    onClick={() => void actions.retryDocument(doc.id)}>Retry</button>
                )}
                {updateFailed && (
                  <button type="button" className="button secondary" disabled={busy}
                    onClick={() => void actions.keepCurrent(doc.id)}>Keep current version</button>
                )}
                {doc.has_file && (
                  <button type="button" className="button secondary"
                    onClick={() => void actions.viewDocument(doc.id, doc.title)}>View</button>
                )}
                <input ref={fileRef} type="file" className="document-replace visually-hidden" accept={DOCUMENT_TYPES}
                  tabIndex={-1} aria-label={`New version of ${doc.title}`}
                  onChange={(event) => {
                    const [file] = event.target.files;
                    event.target.value = "";
                    void actions.replaceDocument(doc.id, file);
                  }} />
                <button type="button" className="button secondary" disabled={busy}
                  onClick={() => fileRef.current?.click()}>Replace</button>
                <button type="button" className="button secondary" disabled={busy}
                  onClick={() => actions.editDocument(doc.id)}>Rename</button>
              </div>
            )}
          </td>
        </tr>
      )}
    </tbody>
  );
}

/** The file on its way, in the place its row will take. */
function UploadingRow({ name }) {
  return (
    <tbody className="document-row" role="status">
      <tr>
        <th scope="row"><span className="document-name"><span className="document-title">{name}</span></span></th>
        {NUMBERS.map((heading) => <td key={heading} className="number" />)}
        <Status doc={{ status: "uploading" }} />
        <td />
      </tr>
    </tbody>
  );
}

/** Grey bars where the values will be, until the first answer. */
function Placeholders() {
  return [1, 2, 3].map((row) => (
    <tbody key={row} className="document-placeholder" aria-hidden="true">
      <tr>
        <th><span className="bar" /></th>
        {NUMBERS.map((heading) => <td key={heading} className="number"><span className="bar" /></td>)}
        <td className="document-status"><span className="bar" /></td>
        <td />
      </tr>
    </tbody>
  ));
}

function Table({ children }) {
  return (
    <div className="document-box">
      <table className="document-table">
        <thead>
          <tr>
            {COLUMNS.map(([heading, kind]) => (
              <th key={heading} scope="col" className={kind || undefined}>{heading}</th>
            ))}
            <th scope="col"><span className="visually-hidden">Delete</span></th>
          </tr>
        </thead>
        {children}
      </table>
    </div>
  );
}

/** The user's uploaded documents: upload, search by title, rename and delete. */
export default function DocumentsPanel() {
  const { state, actions } = useStore();
  const fileRef = useRef(null);
  const { items, total, query, loading, loaded, error, notice, uploading } = state.documents;
  const waiting = loading && !loaded;
  const listed = waiting || total > 0 || Boolean(query) || Boolean(uploading);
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
        {waiting && <p className="visually-hidden" role="status">Loading documents…</p>}
        {loaded && listed && !items.length && !uploading && <p className="library-empty">No matching documents</p>}
        {loaded && !listed && (
          <div className="library-empty">
            <p>No documents yet. Upload a lease, a manual or your notes, then ask Luma about it in any chat.</p>
            {upload}
          </div>
        )}
        {(waiting || uploading || items.length > 0) && (
          <Table>
            {uploading && <UploadingRow name={uploading} />}
            {waiting ? <Placeholders /> : items.map((doc) => <Row key={doc.id} doc={doc} />)}
          </Table>
        )}
        {items.length > 0 && items.length < total && (
          <button type="button" className="button ghost library-more" disabled={loading}
            onClick={() => void actions.loadDocuments({ more: true })}>Show more</button>
        )}
        <p className="documents-about">
          PDF, text or Markdown, up to 4 MB. Luma keeps a copy of each PDF so you can open it. Passages are sent to Google Gemini, which may use them to
          improve its products.
        </p>
      </div>
    </div>
  );
}
