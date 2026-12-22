// The Documents screen's state and actions. chatStore.js only wires them in.

const PAGE = 20;
const ALL = 100; // the longest page the server gives; a user holds fewer
const INDEXING_POLL_MS = 5_000;
const WAITING_POLL_MS = 30_000; // may wait for the next day's quota
const SEARCH_DELAY_MS = 300;
const MAX_BYTES = 4_000_000; // as DOCUMENT_MAX_BYTES on the server
export const DOCUMENT_TYPES = ".pdf,.txt,.md";

export function emptyDocuments() {
  return {
    enabled: false, open: false, items: [], total: 0, query: "",
    loading: false, loaded: false, error: "", // `error`: the list did not load
    notice: "", // an upload or a change was refused
    uploading: "", // the name of the file on its way
    expanded: null, renaming: null, busyId: null, seq: 0,
    replacing: null, // the id of the document whose new file is on its way
    added: null, // {id, title, status, ...} or {title, error}: added from the chat
    passage: null, // the open source: {loading}, {title, page, text} or {error}
    viewer: null, // the open PDF: {id, title, page, loading, error, file (a Blob)}
  };
}

const STATUS = { uploaded: "Uploaded", ready: "Ready", failed: "Failed", no_text: "No text" };

/** What is being done: to the document, or to the version that will replace it. */
const stage = (doc) => doc.replacement?.status || doc.status;

/** Is something still being done to it, so that its status will change by itself? */
export const isWorking = (doc) => ["uploading", "uploaded", "indexing"].includes(stage(doc));

/** A document's status in words. */
export function documentStatus(doc) {
  const next = doc.replacement;
  if (next) return next.status === "failed" ? "Update failed" : `Updating ${next.chunks_done} of ${next.chunks}`;
  if (doc.status === "uploading") return "Uploading…";
  if (doc.status === "indexing") return `Indexing ${doc.chunks_done} of ${doc.chunks}`;
  return STATUS[doc.status] || doc.status;
}

export function createDocuments({
  state, emit, api, errorMessage, closePanels, generation, confirm, signedOut,
}) {
  let pollTimer = null;
  let searchTimer = null;
  let unavailable = false; // the last load got no answer from the service

  function stop() {
    clearTimeout(pollTimer);
    clearTimeout(searchTimer);
  }

  function reset() {
    stop();
    unavailable = false;
    state.documents = emptyDocuments();
  }

  // The one reload timer: while something shown is still being worked on, or the
  // service did not answer (it may start after the app).
  function schedule() {
    clearTimeout(pollTimer);
    const docs = state.documents;
    const shown = docs.open ? docs.items.map(stage) : [];
    if (docs.added?.id) shown.push(stage(docs.added));
    let delay = 0;
    if (unavailable) delay = WAITING_POLL_MS;
    else if (shown.includes("indexing")) delay = INDEXING_POLL_MS;
    else if (shown.includes("uploaded")) delay = WAITING_POLL_MS;
    if (delay) pollTimer = setTimeout(() => void load({ quiet: true }), delay);
  }

  /** The list as far as it is shown, or with `more` the next page. `quiet`: no busy state. */
  async function load({ more = false, quiet = false } = {}) {
    clearTimeout(pollTimer);
    const docs = state.documents;
    const seq = ++docs.seq;
    const started = generation();
    const current = () => started === generation() && seq === docs.seq;
    const offset = more ? docs.items.length : 0;
    // Behind the chat, ask for all of them: the one added there may be an old one.
    const reach = docs.added?.id && !docs.open ? ALL : Math.max(PAGE, docs.items.length);
    const limit = more ? PAGE : Math.min(reach, ALL);
    if (!quiet) {
      docs.loading = true;
      docs.error = "";
      emit();
    }
    try {
      const query = docs.query.trim() ? `&query=${encodeURIComponent(docs.query.trim())}` : "";
      const response = await api(`/api/documents?limit=${limit}&offset=${offset}${query}`);
      if (!current()) return;
      if (response.status === 401) {
        signedOut();
        return;
      }
      unavailable = response.status >= 500;
      if (response.ok) {
        const found = response.data.documents || [];
        docs.enabled = Boolean(response.data.enabled);
        // A new version that took over has its own id: the open row stays open.
        const next = docs.items.find((doc) => doc.id === docs.expanded)?.replacement?.id;
        if (next && found.some((doc) => doc.id === next)) docs.expanded = next;
        docs.items = more ? [...docs.items, ...found] : found;
        docs.total = response.data.total || 0;
        docs.loaded = true;
        if (docs.added?.id) {
          const now = docs.items.find((doc) => doc.id === docs.added.id);
          if (now) docs.added = now;
          else if (!query && docs.items.length === docs.total) docs.added = null; // deleted
        }
        docs.error = "";
      } else {
        if (!quiet) docs.error = errorMessage(response.data);
      }
    } catch {
      if (!current()) return;
      unavailable = true;
      if (!quiet) docs.error = "Could not reach the server.";
    }
    docs.loading = false;
    emit();
    schedule();
  }

  function openDocuments() {
    closePanels();
    // The list read at sign-in only told whether documents are on; it may be old.
    Object.assign(state.documents, { open: true, items: [], total: 0, loaded: false });
    state.sidebarOpen = false;
    emit();
    return load();
  }

  // Called with every other panel's closing; the caller emits.
  function close() {
    const docs = state.documents;
    clearTimeout(searchTimer);
    if (docs.query) Object.assign(docs, { query: "", items: [], loaded: false });
    Object.assign(docs, { open: false, notice: "", expanded: null, renaming: null, passage: null, viewer: null });
    schedule();
  }

  function searchDocuments(query) {
    state.documents.query = query;
    emit();
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => void load(), SEARCH_DELAY_MS);
  }

  /** One request: {data}, {error} to show, or null if the answer no longer matters. */
  async function request(path, method, body, as) {
    const started = generation();
    try {
      const response = await api(path, method, body, as);
      if (started !== generation()) return null;
      if (response.status === 401) {
        signedOut();
        return null;
      }
      return response.ok ? { data: response.data } : { error: errorMessage(response.data) };
    } catch {
      return started === generation() ? { error: "Could not reach the server." } : null;
    }
  }

  /** Send one file; one at a time. Answers as `request` does. */
  async function send(file) {
    if (file.size > MAX_BYTES) return { error: "Files can be up to 4 MB." };
    if (state.documents.uploading) return { error: "Wait for the other upload to finish." };
    state.documents.uploading = file.name;
    emit();
    const body = new FormData();
    body.append("file", file, file.name);
    const answer = await request("/api/documents", "POST", body);
    if (answer) state.documents.uploading = "";
    return answer;
  }

  async function uploadDocument(file) {
    if (!file) return;
    state.documents.notice = "";
    const answer = await send(file);
    if (!answer) return;
    if (answer.error) state.documents.notice = answer.error;
    emit();
    if (answer.data) await load({ quiet: true });
  }

  /** Dropped files, one after the other; a refused one is named and the rest go on. */
  async function uploadDocuments(files) {
    if (files.length < 2) return uploadDocument(files[0]);
    const started = generation();
    const refused = [];
    for (const file of files) {
      await uploadDocument(file);
      if (started !== generation()) return undefined;
      if (state.documents.notice) refused.push(`${file.name}: ${state.documents.notice}`);
    }
    if (refused.length && state.documents.open) {
      state.documents.notice = refused.join(" ");
      emit();
    }
    return undefined;
  }

  /** From the chat's attach button: the line above the input follows it. */
  async function addDocumentFromChat(file) {
    if (!file) return;
    const line = { title: file.name, status: "uploading" };
    state.documents.added = line;
    const answer = await send(file);
    if (!answer) return;
    // Dismissed meanwhile: the file is saved, but the line stays away.
    if (state.documents.added === line) {
      state.documents.added = answer.data || { title: file.name, error: answer.error };
    }
    emit();
    if (answer.data) await load({ quiet: true });
  }

  function dismissAdded() {
    state.documents.added = null;
    emit();
    schedule();
  }

  /** Change one document, then reload the list. Resolves to true if it worked.
   * `target`: the id to send, if it is the waiting version's. */
  async function change(id, path, method, body, target = id) {
    const docs = state.documents;
    if (docs.busyId !== null) return false;
    Object.assign(docs, { busyId: id, notice: "" });
    emit();
    const answer = await request(`/api/documents/${target}${path}`, method, body);
    if (!answer) return false;
    Object.assign(docs, { busyId: null, replacing: null });
    // Replaced at once: the row goes on under the new id.
    if (target === id && docs.expanded === id && answer.data?.id) docs.expanded = answer.data.id;
    if (answer.error) docs.notice = answer.error;
    emit();
    await load({ quiet: true }); // after a refusal too: the row may be gone
    return !answer.error;
  }

  async function renameDocument(id, title) {
    if (await change(id, "", "PATCH", { title: title.trim() })) editDocument(null);
  }

  async function deleteDocument(id) {
    const doc = state.documents.items.find((item) => item.id === id);
    if (!doc) return;
    const agreed = await confirm(
      `Delete “${doc.title}”? Replies that quoted it keep what they quoted.`, "Delete");
    if (agreed) await change(id, "", "DELETE");
  }

  /** Show one passage of a document (a source in a reply). */
  async function openPassage(id, chunkNo) {
    const passage = { loading: true };
    state.documents.passage = passage;
    emit();
    const answer = await request(`/api/documents/${id}/passages/${chunkNo}`);
    if (!answer || state.documents.passage !== passage) return; // closed meanwhile
    state.documents.passage = answer.data ? { ...answer.data, id } : {
      error: answer.error === "Document not found." ? "This document was deleted." : answer.error,
    };
    emit();
  }

  function closePassage() {
    state.documents.passage = null;
    emit();
  }

  /** Open the document's PDF, at a page (a source names one). */
  async function viewDocument(id, title, page = 1) {
    const viewer = { id, title, page, loading: true };
    Object.assign(state.documents, { viewer, passage: null });
    emit();
    const answer = await request(`/api/documents/${id}/file`, "GET", undefined, "blob");
    if (!answer || state.documents.viewer !== viewer) return; // closed meanwhile
    let error = answer.error || (answer.data ? "" : "Could not reach the server.");
    if (error === "Document not found.") error = "This document was deleted.";
    state.documents.viewer = { ...viewer, loading: false, error, file: answer.data };
    emit();
  }

  function closeViewer() {
    state.documents.viewer = null;
    emit();
  }

  const waitingOf = (id) => state.documents.items.find((doc) => doc.id === id)?.replacement?.id;

  /** Index a failed document, or its failed new version, again. */
  const retryDocument = (id) => change(id, "/retry", "POST", undefined, waitingOf(id));

  /** Drop the new version that failed. */
  const keepCurrent = (id) => change(id, "", "DELETE", undefined, waitingOf(id));

  /** Send a newer version; the current one answers until that is ready. */
  async function replaceDocument(id, file) {
    const docs = state.documents;
    if (!file || docs.busyId !== null) return;
    if (file.size > MAX_BYTES) {
      docs.notice = "Files can be up to 4 MB.";
      emit();
      return;
    }
    docs.replacing = id;
    const body = new FormData();
    body.append("file", file, file.name);
    await change(id, "/file", "PUT", body);
  }

  function toggleDocument(id) {
    const docs = state.documents;
    docs.expanded = docs.expanded === id ? null : id;
    docs.renaming = null;
    emit();
  }

  function editDocument(id) {
    state.documents.renaming = id;
    emit();
  }

  return {
    load, close, reset, stop,
    actions: {
      openDocuments, searchDocuments, uploadDocument, uploadDocuments, renameDocument, deleteDocument,
      addDocumentFromChat, dismissAdded, openPassage, closePassage,
      viewDocument, closeViewer,
      retryDocument, replaceDocument, keepCurrent, toggleDocument, editDocument,
      loadDocuments: load,
    },
  };
}
