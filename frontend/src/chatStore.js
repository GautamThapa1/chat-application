// ===========================================================================
// All app logic lives here, independent of React. Components subscribe with
// useSyncExternalStore and re-render on every emit().
//
//  * ONE WebSocket for the whole signed-in session. Switching conversations
//    never touches it, so it can never cancel a running reply.
//  * `chats` holds one state object per conversation id (its messages and its
//    own generation status). The screen is just a view of the active one.
//  * Every server event carries conversation_id + request_id, so events are
//    routed to the right conversation and stale ones are ignored.
//  * The database is the source of truth: when a reply finishes (or when you
//    come back to a chat) messages are re-loaded from the server.
// ===========================================================================

import { createDocuments, emptyDocuments } from "./documentsStore.js";

const HEARTBEAT_INTERVAL_MS = 25000; // how often we ask "are you alive?"
const PONG_TIMEOUT_MS = 10000; // how long we wait for the answer
const CONVERSATION_PAGE_SIZE = 20;
export const DEFAULT_TITLE = "New chat";

const ATTACHMENT_TYPES = ["image/png", "image/jpeg", "application/pdf"]; // as on the server
const MAX_FILE_BYTES = 4_000_000;
const MAX_FILES_PER_MESSAGE = 3;
const NOT_CONNECTED = "Not connected — try again in a moment.";
const WAIT_FOR_REPLY = "Wait for the reply to finish, or press Stop.";
const STOPPED = "Stopped.";
// Waits between session checks while the server wakes up (about a minute in all).
const SESSION_RETRY_DELAYS_MS = [1000, 2000, 4000, 8000, 15000, 30000];

export const PROMPT_HINTS = [
  ["Save a note: the spare key is with Dana", "Save note"],
  ["Show my notes", "Retrieve notes"],
  ["Remind me to call the bank tomorrow at 5pm", "Create task"],
  ["Show my tasks", "List tasks"],
  ["I ran 5 km in 28 min", "Track a number"],
  ["Hello", "General chat"],
];

// ---------- Pure helpers ----------

// Request ids must be unique forever: the server ignores a second save that
// reuses an id, so a counter that restarts at 1 after a page reload would make
// new answers silently disappear.
function newRequestId() {
  if (globalThis.crypto?.randomUUID) return crypto.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function shortTitle(text) {
  const firstLine = text.trim().split(/\r?\n/)[0].replace(/\s+/g, " ");
  return firstLine.length > 48 ? `${firstLine.slice(0, 47).trimEnd()}…` : firstLine;
}

// SQLite stores "YYYY-MM-DD HH:MM:SS" in UTC without a zone marker.
export const MAX_RECENT_SEARCHES = 5;
export const MIN_SEARCH_LENGTH = 4; // the server rejects shorter title searches
const SEARCH_DELAY_MS = 300;

function recentSearchesKey(username) {
  return `luma.recentSearches.${username}`;
}

function readRecentSearches(username) {
  if (!username) return [];
  try {
    const saved = JSON.parse(localStorage.getItem(recentSearchesKey(username)) || "[]");
    return Array.isArray(saved)
      ? saved.filter((q) => typeof q === "string" && q).slice(0, MAX_RECENT_SEARCHES)
      : [];
  } catch {
    return [];
  }
}

export function parseTime(value) {
  if (!value) return 0;
  const iso = value.includes("T") ? value : value.replace(" ", "T");
  const time = Date.parse(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`);
  return Number.isNaN(time) ? 0 : time;
}

export function groupLabel(value) {
  const day = 24 * 60 * 60 * 1000;
  const startOfToday = new Date().setHours(0, 0, 0, 0);
  const time = parseTime(value);
  if (time >= startOfToday) return "Today";
  if (time >= startOfToday - day) return "Yesterday";
  if (time >= startOfToday - 7 * day) return "Previous 7 days";
  return "Older";
}

// One validation error from the server, in plain words.
function fieldError(item) {
  const field = String(item.loc?.[item.loc.length - 1] ?? "input");
  const name = field.charAt(0).toUpperCase() + field.slice(1);
  if (field === "username" && item.type === "string_pattern_mismatch") {
    return "Username can only use letters, numbers and underscores.";
  }
  if (item.msg?.startsWith("String should ")) {
    return `${item.msg.replace("String should", `${name} should`)}.`;
  }
  return `${field}: ${item.msg}`;
}

export function errorMessage(data) {
  const detail = data && data.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map(fieldError).join(" · ");
  return "Something went wrong. Please try again.";
}

// The assistant's updates whose card offers Undo, by tool. The server adds
// `undo` ({ before, after }) to the browser's copy of the result only.
export const UNDO_TOOLS = {
  update_note: { status: "📝 Note updated", id: "note_id", section: "notes" },
  update_memory: { status: "🧠 Memory updated", id: "memory_id", section: "memories" },
  update_task: { status: "📅 Task deadline updated", renamed: "📅 Task updated", id: "task_id", section: "tasks" },
};

// A rerun of a turn (resend, edit, regenerate) may revise an item that turn
// had added: the add tool's result then reads as its update tool's.
const REVISED_BY = { save_note: "update_note", save_memory: "update_memory", create_task: "update_task" };

/** The update tool whose card shows this result: its own, or the one it revised as. */
export const undoKind = (item) => (UNDO_TOOLS[item?.tool] ? item.tool : REVISED_BY[item?.tool]);

export function isUndoableResult(item) {
  const spec = UNDO_TOOLS[undoKind(item)];
  const undo = item?.result?.undo;
  return Boolean(spec)
    && [spec.status, spec.renamed].includes(item.result.status)
    && Number.isSafeInteger(item.result[spec.id])
    && Boolean(undo?.before) && Boolean(undo?.after);
}

// What the assistant added, by tool: its card offers Edit and Undo (a delete).
// A note's text reaches the browser's copy of the result only.
export const SAVED_TOOLS = {
  save_memory: { status: "🧠 Memory saved", id: "memory_id", section: "memories", noun: "memory" },
  save_note: { status: "📝 Note added", id: "note_id", section: "notes", noun: "note", needs: "content" },
  create_task: { status: "📌 Task added", id: "task_id", section: "tasks", noun: "task" },
};

export function isSavedResult(item) {
  const spec = SAVED_TOOLS[item?.tool];
  return Boolean(spec)
    && item.result?.status === spec.status
    && Number.isSafeInteger(item.result[spec.id])
    && item.result[spec.id] > 0
    && (!spec.needs || typeof item.result[spec.needs] === "string");
}

export const isVisibleMemoryResult = (item) => item?.tool === "save_memory" && isSavedResult(item);

/** A task the assistant marked done (the browser gets its title only when it was open). */
export const isDoneResult = (item) => item?.tool === "complete_task"
  && item.result?.status === "✅ Task completed"
  && Number.isSafeInteger(item.result.task_id)
  && typeof item.result.title === "string";

/** A tool result that renders as a card under the reply. */
export const isCardResult = (item) => isSavedResult(item) || isUndoableResult(item) || isDoneResult(item);

// Tools that change stored data (WRITE_TOOLS in backend/llm/gemini_chat.py).
const WRITE_TOOLS = new Set([
  "save_note", "save_memory", "update_note", "update_memory", "delete_memory",
  "delete_note",
  "clear_notes", "create_task", "create_tasks", "update_task", "complete_task",
  "delete_task", "clear_tasks", "propose_journal_entry", "update_journal_entry",
  "delete_journal_entry", "propose_tracker_record", "correct_tracker_record",
  "delete_tracker_record", "clear_tracker_records", "clear_memories", "clear_journal",
  "propose_book_record", "update_book", "delete_book",
]);

// ---------- The sidebar library ----------
// "books" and "news" show only while the server has them switched on
// (library.booksEnabled, library.newsEnabled).
export const LIBRARY_SECTIONS = ["chats", "notes", "tasks", "journal", "trackers", "books", "news", "memories"];
export const LIBRARY_PAGE = 20;

// The library section each data-changing tool (and delete-all card) touches.
export const SECTION_FOR_TOOL = {
  save_note: "notes", update_note: "notes", delete_note: "notes", clear_notes: "notes",
  save_memory: "memories", update_memory: "memories", delete_memory: "memories",
  clear_memories: "memories",
  create_task: "tasks", create_tasks: "tasks", update_task: "tasks", complete_task: "tasks",
  delete_task: "tasks", clear_tasks: "tasks",
  propose_journal_entry: "journal", update_journal_entry: "journal", delete_journal_entry: "journal",
  clear_journal: "journal",
  propose_tracker_record: "trackers", correct_tracker_record: "trackers",
  delete_tracker_record: "trackers", clear_tracker_records: "trackers",
  propose_book_record: "books", update_book: "books", delete_book: "books",
};

// The library section each delete-all card empties (its `action`, not a tool name).
const SECTION_FOR_CLEAR_CARD = {
  clear_notes: "notes", clear_tasks: "tasks", clear_trackers: "trackers",
  clear_memories: "memories", clear_journal: "journal",
  delete_note: "notes", delete_task: "tasks", delete_memory: "memories",
};

// How each section is fetched and changed. `paged` lists take limit/offset.
// `versioned` sections send the version they were listed with (a stale edit is
// refused); the others are saved as they are, the last write winning, and their
// PUT answers `{ [item]: saved }`.
const LIBRARY = {
  notes: { id: "note_id", list: "/api/notes", key: "notes", paged: true, item: "note" },
  memories: { id: "memory_id", list: "/api/memories", key: "memories", paged: true, item: "memory" },
  journal: { id: "entry_id", list: "/api/journal", key: "entries", paged: true, versioned: true },
  trackers: { id: "record_id", list: "/api/trackers", key: "records", paged: true, versioned: true },
  tasks: { id: "task_id", list: "/api/tasks", key: "tasks", item: "task" },
  books: { id: "id", list: "/api/books", key: "books", paged: true, versioned: true },
  // Read-only: the stored articles are shared by every user.
  news: { id: "id", list: "/api/news", key: "articles", paged: true },
};

export const libraryId = (section, item) => item[LIBRARY[section].id];

// The usage page, for accounts the server marks as admin.
function emptyAdmin() {
  // reset: { username, temporary } while a temporary password is on screen.
  return { open: false, days: 7, loading: false, error: "", data: null, seq: 0, reset: null };
}

function emptyPassword() {
  return { open: false, busy: false, error: "", done: false };
}

function emptySection() {
  return {
    items: [], total: 0, loading: false, error: "", notice: "", loaded: false, seq: 0,
    expanded: null, editing: null, editError: "", busyId: null,
    month: "", monthTotals: [], // trackers only
    status: null, // news only: { feeds, indexed, lastRun }
    sources: [], source: "", // news only: [{ name, count }] and the chosen one
  };
}

function emptyLibrary() {
  const library = { section: "chats", booksEnabled: false, newsEnabled: false };
  for (const name of Object.keys(LIBRARY)) library[name] = emptySection();
  return library;
}

/** One short line for each reported tool result that changed something. */
export function describeChanges(toolResults) {
  return toolResults
    .filter((item) => item && WRITE_TOOLS.has(item.tool))
    .map((item) => item.result)
    .filter((result) => result?.status && !result.error && result.success !== false
      && result.deleted_count !== 0 && result.added_count !== 0)
    .map((result) => {
      if (result.added_count > 0) {
        const missed = result.failed_count ? `, ${result.failed_count} not added` : "";
        return `${result.status}: ${result.added_count} added${missed}`;
      }
      return result.title ? `${result.status}: ${result.title}` : result.status;
    });
}

/** Identifies one change: its update tool, item id and what it wrote (`undo.after`). */
function changeKey(kind, id, after) {
  if (!kind || !Number.isSafeInteger(id) || !after) return null;
  const fields = Object.keys(after).sort();
  return JSON.stringify([kind, id, fields.map((field) => [field, after[field] ?? ""])]);
}

const resultChangeKey = (item) => (isUndoableResult(item)
  ? changeKey(undoKind(item), item.result[UNDO_TOOLS[undoKind(item)].id], item.result.undo.after)
  : null);

/**
 * The live tool results minus the changes the reloaded messages now carry as
 * lasting cards (`change_cards`): undoable cards and bulk `updated` rows whose
 * tool kind, item id and `undo.after` match one. Anything the server did not
 * store (a stopped reply, a task ticked since, ...) stays live. A bulk result
 * left with nothing to show goes.
 */
export function withoutStoredChanges(toolResults, messages) {
  const stored = new Set(messages
    .flatMap((message) => message.change_cards || [])
    .map(resultChangeKey)
    .filter(Boolean));
  if (!stored.size) return toolResults;
  const kept = [];
  for (const item of toolResults) {
    if (stored.has(resultChangeKey(item))) continue;
    const result = item?.tool === "create_tasks" ? item.result : null;
    if (Array.isArray(result?.updated)) {
      const updated = result.updated.filter(
        (entry) => !stored.has(changeKey("update_task", entry?.task_id, entry?.undo?.after)));
      if (updated.length !== result.updated.length) {
        result.updated = updated;
        const empty = !updated.length && !result.added?.length && !result.failed?.length
          && !result.repeated?.length && !(result.not_added_count > 0);
        if (empty) continue;
      }
    }
    kept.push(item);
  }
  return kept;
}

/** One summary of every create_tasks result of a reply, or null if there is none. */
export function summarizeBulkTasks(toolResults) {
  const results = toolResults
    .filter((item) => item?.tool === "create_tasks")
    .map((item) => item.result)
    .filter((result) => Array.isArray(result?.added) || result?.not_added_count > 0);
  if (!results.length) return null;
  return {
    added: results.flatMap((result) => result.added || []),
    failed: results.flatMap((result) => result.failed || []),
    repeated: results.flatMap((result) => result.repeated || []),
    // Tasks a rerun of the turn revised: their Undo writes `undo.before` back.
    updated: results.flatMap((result) => result.updated || []),
    refused: results.reduce((total, result) => total + (result.not_added_count || 0), 0),
    refusal: results.find((result) => result.not_added_count > 0)?.error || "",
  };
}

/** The line shown after Stop. `returned`: the message went back into the box. */
// What happened to the partial answer of a stopped edit or regeneration.
const DRAFT_NOTICES = {
  saved: "The partial answer was saved as a draft.",
  failed: "The partial answer could not be saved.",
  completed: "The reply had already finished and was saved.",
};

export function stopNotice(changes, returned) {
  const parts = [STOPPED];
  if (returned) parts.push("Your message is back in the box.");
  if (changes.length) {
    parts.push(`Done before stopping: ${changes.join("; ")}. Other changes may also have completed.`);
  } else if (returned) {
    parts.push("Some changes may already have been made.");
  }
  return parts.join(" ");
}

function decodeBase64Url(value) {
  const padding = "=".repeat((4 - value.length % 4) % 4);
  const base64 = (value + padding).replace(/-/g, "+").replace(/_/g, "/");
  return Uint8Array.from(atob(base64), (character) => character.charCodeAt(0));
}

// Where the backend lives. Empty = same origin as the page (local dev, Docker).
// In production set VITE_API_URL (e.g. https://api.example.com) at build time.
const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

// Where the browser loads an attachment's image from.
export const attachmentUrl = (id, base = API_BASE) => `${base}/api/attachments/${id}`;

// A PDF is shown as a file chip with a download link, not as a picture.
export const isPdf = (item) => item?.mime === "application/pdf";
export const pagesLabel = (pages) => (pages > 0 ? `${pages} page${pages === 1 ? "" : "s"}` : "");
// Set when the WebSocket host is on another site than the page (e.g. page on
// *.vercel.app with /api proxied, socket straight to wss://*.onrender.com/ws).
// The browser will not send the cookie there, so we first fetch a single-use
// ticket through the proxied API and pass it in the URL.
const WS_URL = (import.meta.env.VITE_WS_URL || "").replace(/\/+$/, "");

/** One request. `as` "blob": the answer is a file (an error is still JSON). */
async function api(path, method = "GET", body, as = "json") {
  // "include" sends the session cookie to the API subdomain as well.
  // "no-store": never answer from the browser's cache (a restored tab once
  // replayed a cached 401 from /api/me and showed the login form).
  const options = { method, headers: {}, credentials: "include", cache: "no-store" };
  if (body instanceof FormData) {
    options.body = body; // the browser sets the multipart Content-Type
  } else if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(`${API_BASE}${path}`, options);
  let data = null;
  try {
    data = await (as === "blob" && response.ok ? response.blob() : response.json());
  } catch {
    // Non-JSON response bodies have no structured error details.
  }
  // The sign-in limiter answers {"error": ...}, not the usual {"detail": ...}.
  if (response.status === 429 && !data?.detail) {
    data = { detail: "Too many attempts. Please wait a few minutes and try again." };
  }
  return { ok: response.ok, status: response.status, data };
}

// ---------- The store ----------
export function createChatStore() {
  // The API host (or the page's host when API_BASE is empty), so the browser
  // sends the session cookie. https -> wss automatically.
  const wsUrl = () => {
    if (WS_URL) return WS_URL;
    const base = new URL(API_BASE || location.origin);
    return `${base.protocol === "https:" ? "wss" : "ws"}://${base.host}/ws`;
  };

  const listeners = new Set();
  let version = 0;
  function emit() {
    version += 1;
    syncAddress();
    for (const listener of listeners) listener();
  }

  // The address names the open chat (?chat=<id>), so a reload, a bookmark or
  // Back returns to it. Only the user's own move to another chat adds a
  // history entry; anything else (a chat created by the first message, a
  // deleted one) replaces the current one.
  let pushAddress = false;
  // The chat the address asked for before sign-in; startSession opens it.
  let addressChat = readAddressChat();

  function readAddressChat() {
    if (typeof window === "undefined") return null;
    const id = Number(new URLSearchParams(window.location.search).get("chat"));
    return Number.isSafeInteger(id) && id > 0 ? id : null;
  }

  function syncAddress() {
    if (typeof window === "undefined" || state.view !== "chat" || addressChat !== null) return;
    const push = pushAddress;
    pushAddress = false;
    const url = new URL(window.location.href);
    const id = state.activeConversationId;
    const wanted = id === null ? null : String(id);
    if (url.searchParams.get("chat") === wanted) return;
    if (wanted === null) url.searchParams.delete("chat");
    else url.searchParams.set("chat", wanted);
    window.history[push ? "pushState" : "replaceState"](null, "", url);
  }

  // Back or Forward: show the chat the address now names.
  function followAddress() {
    if (state.view !== "chat") return;
    closePanels(); // Usage and Change password have no address of their own
    const id = readAddressChat();
    if (id === state.activeConversationId) {
      emit();
      return;
    }
    closeSidebar();
    resetSearch();
    saveDraft();
    navigation += 1;
    if (id !== null) {
      showConversation(id);
      return;
    }
    state.activeConversationId = null;
    state.blankError = "";
    restoreDraft();
    emit();
  }

  // Everything the UI renders. Mutated in place; `version` signals changes.
  const state = {
    view: "loading", // "loading" | "auth" | "chat"
    loadingLabel: "Loading…", // shown while view is "loading"
    loadingFailed: false, // the server never answered: offer Retry
    authMode: "login",
    authError: "",
    authSubmitting: false,
    authFocusSeq: 0,
    username: "",
    connection: { label: "Disconnected", state: "" },
    conversations: [], // sidebar list (newest first)
    conversationOffset: 0,
    conversationTotalCount: 0,
    conversationsLoading: false,
    searchQuery: "",
    searchActive: false,
    searchResults: [],
    searchStatus: "",
    searchPending: false,
    searchFailed: false,
    recentSearches: [],
    listError: "", // the chat list could not be loaded
    sidebarError: "", // a sidebar action failed (not a connection problem)
    blankDraft: "", // unsent text of the blank "new chat" screen
    activeConversationId: null, // null = the blank "new chat" screen
    chats: new Map(),
    input: "", // composer text
    inputFocusSeq: 0,
    blankError: "", // an error shown on the blank "new chat" screen
    sidebarOpen: false,
    isAdmin: false,
    admin: emptyAdmin(),
    password: emptyPassword(), // the Change password screen
    confirm: null, // {message, action} while a dialog is open
    reminders: { visible: false, enabled: false, busy: false, status: "" },
    library: emptyLibrary(),
    documents: emptyDocuments(), // the Documents screen (documentsStore.js)
  };

  // Not rendered directly.
  let ws = null; // the one socket (null while disconnected)
  let checkSocket = null; // checks `ws` now: pings it, or handles it as closed
  let reconnectAttempt = 0; // consecutive failed reconnects; 0 when connected
  let reconnectTimer = null;
  let sessionTimer = null;
  let sessionCheck = 0; // only the newest session check may change the screen
  let pingTimer = null;
  let pongTimer = null;
  let signedIn = false;
  let pushRegistration = null;
  let pushSubscription = null;
  const shownFailures = new Set(); // request ids of failures already shown in this page
  let userStateGeneration = 0; // bumped on login/logout so late responses are dropped
  let conversationSearchSequence = 0;
  let searchTimer = null;
  let creatingConversation = false;
  let refreshingConversations = false;
  let navigation = 0; // bumped whenever the user moves to another chat
  const scroll = { stickToBottom: true }; // auto-scroll only while at the bottom

  /**
   * Per-conversation state. Nothing here is shared between conversations.
   *   messages   : saved messages [{message_id, role, content}]
   *   generation : null, or the reply being produced right now:
   *                {requestId, mode, prompt, assistantMessageId, text, finishing}
   *   loaded     : true once messages were fetched at least once
   *   notice     : a small status/error line shown at the end of the thread
   *   draft      : unsent text in the composer for this conversation
   */
  function chatState(conversationId) {
    let chat = state.chats.get(conversationId);
    if (!chat) {
      chat = {
        messages: [],
        drafts: [], // stopped edits/regenerations, kept apart from messages
        journalDrafts: [], // journal changes waiting for confirmation
        journalSeq: 0,
        trackerDrafts: [], // tracker records waiting for confirmation
        bookDrafts: [], // books waiting for confirmation
        clearCards: [], // delete-alls waiting for the user's "Delete all"
        clearSeq: 0,
        conversationId, // the delete-all routes are per conversation
        generation: null,
        toolResults: [],
        // A message whose reply failed after its tools ran: its cards show under
        // the error, naming it, since no saved reply is there to hold them.
        failedPrompt: "",
        // Finished cards of earlier replies, each kept under its reply (pastCards).
        pastCards: [],
        loaded: false,
        notice: "",
        noticeIsError: false,
        loadError: "", // the last reload failed; offers Retry
        draft: "",
        pending: [], // files attached to the next message
        editingId: null,
        editDraft: "",
        loadSeq: 0,
      };
      state.chats.set(conversationId, chat);
    }
    return chat;
  }

  function activeChat() {
    return state.activeConversationId === null ? null : chatState(state.activeConversationId);
  }

  function setConnection(label, connState) {
    state.connection = { label, state: connState };
    emit();
  }

  function setNotice(chat, text, isError = false) {
    chat.notice = text;
    chat.noticeIsError = isError;
  }

  function focusInput() {
    state.inputFocusSeq += 1;
  }

  // ---------- Confirmation dialog ----------
  let resolveConfirm = null;

  /** Resolves to true only if the user presses the `action` button. */
  function askConfirm(message, action) {
    answerConfirm(false); // never leave an earlier question waiting
    return new Promise((resolve) => {
      resolveConfirm = resolve;
      state.confirm = { message, action };
      emit();
    });
  }

  function answerConfirm(answer) {
    if (!resolveConfirm) return;
    const resolve = resolveConfirm;
    resolveConfirm = null;
    state.confirm = null;
    emit();
    resolve(answer);
  }

  // ---------- The admin usage page ----------
  async function openAdmin(days = state.admin.days) {
    const admin = state.admin;
    const seq = ++admin.seq;
    const generation = userStateGeneration;
    Object.assign(admin, { open: true, days, loading: true, error: "" });
    documents.close();
    state.password = emptyPassword();
    state.sidebarOpen = false;
    emit();
    try {
      const response = await api(`/api/admin/usage?days=${days}`);
      if (generation !== userStateGeneration || seq !== admin.seq) return;
      if (response.status === 401) {
        showAuth("Your session has ended. Please log in again.");
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
      admin.data = response.data;
    } catch (error) {
      if (generation !== userStateGeneration || seq !== admin.seq) return;
      admin.error = error instanceof Error ? error.message : "The request failed.";
    }
    admin.loading = false;
    emit();
  }

  async function setUserBlocked(userId, blocked) {
    const generation = userStateGeneration;
    let failure = "";
    try {
      const response = await api(`/api/admin/users/${userId}/block`, "POST", { blocked });
      if (response.status === 401) {
        showAuth("Your session has ended. Please log in again.");
        return;
      }
      if (!response.ok) failure = errorMessage(response.data);
    } catch {
      failure = "Could not reach the server.";
    }
    if (generation !== userStateGeneration || !state.admin.open) return;
    if (!failure) {
      await openAdmin();
      return;
    }
    state.admin.error = failure;
    emit();
  }

  // Back to the chat: a temporary password never stays in memory behind it.
  function closePanels() {
    state.admin.open = false;
    state.admin.reset = null;
    state.password = emptyPassword();
    documents.close();
  }

  async function resetPassword(userId, username) {
    const generation = userStateGeneration;
    if (!await askConfirm(`Reset the password for ${username}? They will be signed out.`,
      "Reset password")) return;
    let failure = "";
    let temporary = "";
    try {
      const response = await api(`/api/admin/users/${userId}/password`, "POST");
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        showAuth("Your session has ended. Please log in again.");
        return;
      }
      if (response.ok) temporary = response.data.temporary_password;
      else failure = errorMessage(response.data);
    } catch {
      failure = "Could not reach the server.";
    }
    if (generation !== userStateGeneration || !state.admin.open) return;
    state.admin.reset = temporary ? { username, temporary } : null;
    state.admin.error = failure;
    emit();
  }

  function dismissReset() {
    state.admin.reset = null;
    emit();
  }

  // ---------- Change password ----------
  function openPassword() {
    closePanels();
    state.password.open = true;
    state.sidebarOpen = false;
    emit();
  }

  function closePassword() {
    closePanels();
    emit();
  }

  /** Resolves to true once the password has changed. */
  async function changePassword(current, next, repeat) {
    const form = state.password;
    if (form.busy) return false;
    Object.assign(form, { error: "", done: false });
    if (next !== repeat) {
      form.error = "The new passwords do not match.";
      emit();
      return false;
    }
    const generation = userStateGeneration;
    form.busy = true;
    emit();
    try {
      const response = await api("/api/password", "POST",
        { current_password: current, new_password: next });
      if (generation !== userStateGeneration) return false;
      if (response.status === 401) {
        showAuth("Your session has ended. Please log in again.");
        return false;
      }
      if (response.ok) form.done = true;
      else form.error = errorMessage(response.data);
    } catch {
      form.error = "Could not reach the server.";
    }
    form.busy = false;
    emit();
    return form.done;
  }

  // ---------- The sidebar library ----------
  const sessionEnded = () => showAuth("Your session has ended. Please log in again.");
  const failureText = (error) => (error instanceof Error ? error.message : "The request failed.");

  const documents = createDocuments({
    state, emit, api, errorMessage, closePanels,
    generation: () => userStateGeneration,
    confirm: askConfirm,
    signedOut: sessionEnded,
  });

  function openSection(name) {
    if (!LIBRARY_SECTIONS.includes(name)) return undefined;
    state.library.section = name;
    emit();
    if (name === "chats" || state.library[name].loaded || state.library[name].loading) return undefined;
    return loadSection(name);
  }

  /** Close News: the sidebar goes back to the chats, on a new one. */
  function closeNews() {
    state.library.section = "chats";
    startNewChat();
  }

  /** Load a section's first page, or with `more` the next page after it. */
  async function loadSection(name, { more = false } = {}) {
    const spec = LIBRARY[name];
    const section = state.library[name];
    const seq = ++section.seq;
    const generation = userStateGeneration;
    const offset = more ? section.items.length : 0;
    section.loading = true;
    section.error = "";
    emit();
    try {
      let query = spec.paged ? `?limit=${LIBRARY_PAGE}&offset=${offset}` : "";
      if (section.source) query += `&source=${encodeURIComponent(section.source)}`;
      const response = await api(spec.list + query);
      if (generation !== userStateGeneration || seq !== section.seq) return;
      if (response.status === 401) {
        sessionEnded();
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
      const items = response.data[spec.key] || [];
      section.items = more ? [...section.items, ...items] : items;
      section.total = response.data.pagination?.total_count ?? response.data.total ?? items.length;
      if (name === "books") state.library.booksEnabled = Boolean(response.data.enabled);
      if (name === "news") {
        state.library.newsEnabled = Boolean(response.data.enabled);
        section.sources = response.data.sources || [];
        // The chosen source was purged: show everything again.
        if (section.source && !section.sources.some((s) => s.name === section.source)) {
          void chooseNewsSource("");
          return;
        }
        section.status = {
          // The sources' names; an older server sends only the joined `feed`.
          feeds: response.data.feeds?.length ? response.data.feeds
            : (response.data.feed ? [response.data.feed] : []),
          indexed: response.data.indexed || 0,
          lastRun: response.data.last_run || "",
        };
      }
      if (name === "trackers") {
        section.month = response.data.month || "";
        section.monthTotals = response.data.month_totals || [];
      }
      section.loaded = true;
    } catch (error) {
      if (generation !== userStateGeneration || seq !== section.seq) return;
      section.error = failureText(error);
    } finally {
      if (generation === userStateGeneration && seq === section.seq) {
        section.loading = false;
        emit();
      }
    }
  }

  /** Show the news of one source, or of all with "". */
  function chooseNewsSource(source) {
    const section = state.library.news;
    Object.assign(section, { source, items: [], total: 0, loaded: false, expanded: null });
    return loadSection("news");
  }

  /** The sections' lists are out of date: reload the open one, the rest when opened. */
  function markLibraryStale(names) {
    for (const name of new Set(names)) {
      if (!LIBRARY[name]) continue;
      state.library[name].loaded = false;
      if (state.library.section === name) void loadSection(name);
    }
  }

  function refreshLibraryAfter(toolResults, generation) {
    const names = (toolResults || []).map((item) => item && SECTION_FOR_TOOL[item.tool]);
    if (generation?.journalPending) names.push("journal");
    markLibraryStale(names.filter(Boolean));
  }

  function toggleLibraryItem(name, id) {
    const section = state.library[name];
    section.expanded = section.expanded === id ? null : id;
    if (section.editing !== null && section.editing !== section.expanded) section.editing = null;
    emit();
  }

  function editLibraryItem(name, id) {
    const section = state.library[name];
    section.editing = id;
    section.editError = "";
    if (id !== null) section.expanded = id;
    emit();
  }

  const findItem = (name, id) => state.library[name].items.find((item) => libraryId(name, item) === id);

  function dropItem(name, id) {
    const section = state.library[name];
    const before = section.items.length;
    section.items = section.items.filter((item) => libraryId(name, item) !== id);
    section.total = Math.max(0, section.total - (before - section.items.length));
    if (section.expanded === id) section.expanded = null;
    if (section.editing === id) section.editing = null;
  }

  /** One write to a section's item; `apply` gets the response on success. */
  async function libraryWrite(name, id, path, method, body, apply) {
    const section = state.library[name];
    if (section.busyId !== null) return;
    const generation = userStateGeneration;
    section.busyId = id;
    section.error = "";
    section.notice = "";
    section.editError = "";
    emit();
    try {
      const response = await api(path, method, body);
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        sessionEnded();
        return;
      }
      if (response.status === 404) {
        dropItem(name, id); // already gone: show what is really there
        return;
      }
      if (response.status === 409) { // changed since it was listed: show the latest
        section.editing = null;
        section.notice = errorMessage(response.data);
        void loadSection(name);
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
      apply(response.data);
    } catch (error) {
      if (generation !== userStateGeneration) return;
      if (section.editing === id) section.editError = failureText(error);
      else section.error = failureText(error);
    } finally {
      if (generation === userStateGeneration) {
        section.busyId = null;
        emit();
      }
    }
  }

  const DELETE_QUESTIONS = {
    notes: "Delete this note? This cannot be undone.",
    memories: "Forget this memory? This cannot be undone.",
    journal: "Delete this journal entry? This cannot be undone.",
    trackers: "Delete this record? This cannot be undone.",
    tasks: "Delete this task? This cannot be undone.",
    books: "Delete this book? This cannot be undone.",
  };

  async function deleteLibraryItem(name, id) {
    const item = findItem(name, id);
    if (!item || !await askConfirm(DELETE_QUESTIONS[name], "Delete")) return;
    let path = `${LIBRARY[name].list}/${id}`;
    if (LIBRARY[name].versioned) path += `?version=${encodeURIComponent(item.version)}`;
    if (name === "tasks") path += `?idempotency_key=${encodeURIComponent(newRequestId())}`;
    await libraryWrite(name, id, path, "DELETE", undefined, () => {
      dropItem(name, id);
      if (name === "trackers") markLibraryStale(["trackers"]); // the month's totals
    });
  }

  /** The PUT body for an edit, or a message saying why it cannot be sent. */
  function editBody(name, item, fields) {
    if (LIBRARY[name].versioned) return { body: { fields, version: item.version } };
    if (name === "tasks") {
      const title = String(fields.title || "").trim();
      if (!title) return { error: "Task title cannot be blank." };
      const body = { title, idempotency_key: newRequestId() };
      // Left out, the deadline stays as it is; "" clears it.
      if (fields.due_at_local !== undefined) body.due_at_local = String(fields.due_at_local).trim();
      return { body };
    }
    const title = String(fields.title || "").trim();
    const content = String(fields.content || "").trim();
    if (!title || !content) return { error: "Title and text cannot be blank." };
    return { body: { title, content } };
  }

  /** Save the user's own edit of a library item. */
  async function saveLibraryEdit(name, id, fields) {
    const item = findItem(name, id);
    const spec = LIBRARY[name];
    if (!item || !spec || (!spec.versioned && !spec.item)) return;
    const { body, error } = editBody(name, item, fields);
    if (error) {
      state.library[name].editError = error;
      emit();
      return;
    }
    await libraryWrite(name, id, `${spec.list}/${id}`, "PUT", body, (data) => {
      const saved = spec.versioned ? data : { ...item, ...data[spec.item] };
      const section = state.library[name];
      section.items = section.items.map((row) => (libraryId(name, row) === id ? saved : row));
      section.editing = null;
      // A tracker edit changes the month's totals.
      if (name === "trackers") markLibraryStale(["trackers"]);
    });
  }

  const savingTasks = new Set();

  function setTaskCompleted(id, completed) {
    const section = state.library.tasks;
    section.items = section.items.map((task) => (task.task_id === id ? { ...task, completed } : task));
  }

  /**
   * Tick or untick a sidebar task. The row changes at once and goes back only if the
   * server refuses, so a tick feels instant; other tasks stay clickable meanwhile.
   */
  async function setTaskDone(id, done) {
    const section = state.library.tasks;
    const task = section.items.find((item) => item.task_id === id);
    if (savingTasks.has(id) || (task && task.completed === done)) return;
    const generation = userStateGeneration;
    savingTasks.add(id);
    section.error = "";
    section.notice = "";
    if (task) setTaskCompleted(id, done);
    emit();
    try {
      const response = await api(`/api/tasks/${id}/${done ? "complete" : "reopen"}`, "POST",
        { idempotency_key: newRequestId() });
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        sessionEnded();
        return;
      }
      if (response.status === 404) {
        dropItem("tasks", id); // already gone: show what is really there
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
    } catch (error) {
      if (generation !== userStateGeneration) return;
      if (task) setTaskCompleted(id, !done);
      section.error = failureText(error);
    } finally {
      savingTasks.delete(id);
      if (generation === userStateGeneration) emit();
    }
  }

  async function completeTask(id) {
    await setTaskDone(id, true);
  }

  /** Undo a completion: the task is open again. */
  async function reopenTask(id) {
    await setTaskDone(id, false);
  }

  async function deleteTask(id) {
    await deleteLibraryItem("tasks", id);
  }

  // ---------- Task reminders (Web Push) ----------
  function setReminders(patch) {
    state.reminders = { ...state.reminders, ...patch };
    emit();
  }

  async function savePushSubscription(subscription) {
    const serialized = subscription.toJSON();
    if (!serialized.endpoint || !serialized.keys?.p256dh || !serialized.keys?.auth) {
      throw new Error("The browser returned an incomplete push subscription.");
    }
    const result = await api("/api/push/subscription", "POST", serialized);
    if (!result.ok) throw new Error(errorMessage(result.data));
  }

  async function syncTaskReminderSettings() {
    const generation = userStateGeneration;
    const stale = () => generation !== userStateGeneration;
    setReminders({ visible: false, status: "" });
    try {
      const timezone = Intl.DateTimeFormat().resolvedOptions().timeZone;
      if (timezone) {
        const result = await api("/api/timezone", "POST", { timezone });
        if (stale()) return;
        if (!result.ok) {
          setReminders({ status: `Timezone was not saved: ${errorMessage(result.data)}` });
        }
      }

      if (!("serviceWorker" in navigator) || !("PushManager" in window)) {
        setReminders({ status: "Web Push is not supported in this browser." });
        return;
      }

      const config = await api("/api/push/config");
      if (stale()) return;
      if (!config.ok) throw new Error(errorMessage(config.data));
      if (!config.data?.enabled || !config.data.publicKey) {
        setReminders({ status: "Task reminders are not configured on this server." });
        return;
      }

      pushRegistration = await navigator.serviceWorker.register("/service-worker.js");
      const subscription = await pushRegistration.pushManager.getSubscription();
      if (stale()) return;
      pushSubscription = subscription;
      if (pushSubscription) {
        await savePushSubscription(pushSubscription);
        if (stale()) return;
        setReminders({
          visible: true, enabled: true, status: "Task reminders are enabled on this device.",
        });
      } else {
        setReminders({ visible: true, enabled: false });
      }
    } catch {
      if (stale()) return;
      setReminders({
        status: "Task reminders are unavailable right now. Reload the page to try again.",
      });
    }
  }

  async function toggleTaskReminders() {
    setReminders({ busy: true, status: "" });
    try {
      if (pushSubscription) {
        const result = await api(
          "/api/push/subscription",
          "DELETE",
          { endpoint: pushSubscription.endpoint },
        );
        if (!result.ok) throw new Error(errorMessage(result.data));
        await pushSubscription.unsubscribe();
        pushSubscription = null;
        setReminders({ enabled: false, status: "Task reminders are disabled on this device." });
        return;
      }

      const permission = await Notification.requestPermission();
      if (permission !== "granted") {
        setReminders({ status: "Allow notifications in your browser to enable reminders." });
        return;
      }

      const config = await api("/api/push/config");
      if (!config.ok || !config.data?.publicKey) {
        throw new Error(errorMessage(config.data));
      }
      pushRegistration ??= await navigator.serviceWorker.register("/service-worker.js");
      pushSubscription = await pushRegistration.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: decodeBase64Url(config.data.publicKey),
      });
      await savePushSubscription(pushSubscription);
      setReminders({ enabled: true, status: "Task reminders are enabled on this device." });
    } catch (error) {
      // Chromium raises AbortError when its push service (FCM) is unreachable or
      // disabled, e.g. Brave's default "Use Google services for push messaging" = off.
      const status = error.name === "AbortError" && /push service/i.test(error.message)
        ? "Your browser's push service is unavailable. In Brave, enable "
          + "\"Use Google services for push messaging\" in brave://settings/privacy "
          + "and restart the browser, or try another browser."
        : `Could not update task reminders: ${error.message}`;
      setReminders({ status });
    } finally {
      setReminders({ busy: false });
    }
  }

  // ---------- Sign in / out ----------
  function setAuthMode(mode) {
    state.authMode = mode;
    state.authError = "";
    emit();
  }

  function toggleAuthMode() {
    setAuthMode(state.authMode === "login" ? "register" : "login");
  }

  function setCurrentUser(name) {
    state.username = name || "";
    state.recentSearches = readRecentSearches(state.username);
  }

  function clearUserState() {
    userStateGeneration += 1;
    state.isAdmin = false;
    state.admin = emptyAdmin();
    state.password = emptyPassword();
    documents.reset();
    shownFailures.clear();
    answerConfirm(false);
    closeSocket();
    state.chats.clear();
    state.conversations = [];
    state.conversationOffset = 0;
    state.conversationTotalCount = 0;
    state.conversationsLoading = false;
    clearSearchResults("");
    state.searchQuery = "";
    state.listError = "";
    state.sidebarError = "";
    state.blankDraft = "";
    state.activeConversationId = null;
    state.blankError = "";
    signedIn = false;
    ticketGeneration = null;
    pushSubscription = null;
    state.reminders = { visible: false, enabled: false, busy: false, status: "" };
    state.sidebarOpen = false;
    state.library = emptyLibrary();
    setCurrentUser("");
    state.input = "";
    emit();
  }

  function showAuth(message = "") {
    clearUserState();
    addressChat = readAddressChat(); // signing in again returns to that chat
    state.loadingFailed = false;
    state.view = "auth";
    state.authError = message;
    state.authFocusSeq += 1;
    emit();
  }

  function showChat() {
    state.view = "chat";
    signedIn = true;
    focusInput();
    emit();
  }

  // Independent of each other, so none waits for another: reminder setup can be
  // slow and must not hold back the chats or the live connection.
  function startSession() {
    if (addressChat !== null) {
      // A chat that is gone answers 404, which drops it and leaves the blank screen.
      const id = addressChat;
      addressChat = null;
      navigation += 1;
      showConversation(id);
    }
    void connectWebSocket();
    void loadConversations();
    void syncTaskReminderSettings();
    void loadSection("books"); // also tells whether books are switched on
    void loadSection("news"); // and whether news is
    void documents.load(); // and whether documents are
  }

  /** Returns true when the user is now signed in. */
  async function submitAuth(rawName, password) {
    const name = rawName.trim();
    if (!name || !password) {
      state.authError = "Enter a username and password.";
      emit();
      return false;
    }

    state.authSubmitting = true;
    state.authError = "";
    emit();
    try {
      if (state.authMode === "register") {
        const registered = await api("/api/register", "POST", { username: name, password });
        if (!registered.ok) {
          state.authError = errorMessage(registered.data);
          return false;
        }
      }

      const login = await api("/api/login", "POST", { username: name, password });
      if (!login.ok) {
        const created = state.authMode === "register";
        if (created) state.authMode = "login"; // registering again would fail
        state.authError = created
          ? `Your account was created. Log in to continue. (${errorMessage(login.data)})`
          : errorMessage(login.data);
        return false;
      }

      clearUserState();
      state.authMode = "login";
      state.authError = "";
      state.isAdmin = Boolean(login.data.is_admin);
      setCurrentUser(name);
      showChat();
      startSession();
      return true;
    } catch {
      state.authError = "Could not reach the server.";
      return false;
    } finally {
      state.authSubmitting = false;
      emit();
    }
  }

  async function logout() {
    if (state.view !== "chat") return;
    // Leave the chat first, so an emptied chat screen is never shown. The login
    // screen waits for the server: a late logout reply would delete the cookie
    // of a session started in the meantime.
    const endpoint = pushSubscription?.endpoint;
    state.view = "loading";
    state.loadingLabel = "Signing out…";
    clearUserState();
    setConnection("Disconnected", "error");
    let message = "";
    if (endpoint) {
      // Stop reminders for this account on this device while still signed in.
      // The browser keeps its subscription, so the next login restores them.
      try {
        await api("/api/push/subscription", "DELETE", { endpoint });
      } catch {
        // Logging out matters more; the logout call reports an unreachable server.
      }
    }
    try {
      const result = await api("/api/logout", "POST");
      if (!result.ok) {
        message = `Could not end the server session: ${errorMessage(result.data)}`;
      }
    } catch {
      message = "Could not reach the server to end your session.";
    }
    showAuth(message);
  }

  // A sleeping server (free hosting) takes a while to answer. That is not the
  // same as being logged out, so keep asking before giving up.
  async function checkSession() {
    const check = ++sessionCheck;
    state.view = "loading";
    state.loadingLabel = "Loading…";
    state.loadingFailed = false;
    emit();
    for (let attempt = 0; ; attempt += 1) {
      let me = null;
      try {
        me = await api("/api/me");
      } catch {
        // Unreachable: retry below.
      }
      if (check !== sessionCheck) return;
      if (me?.ok) {
        clearUserState();
        state.isAdmin = Boolean(me.data.is_admin);
        setCurrentUser(me.data.username);
        showChat();
        startSession();
        return;
      }
      if (me && me.status < 500) {
        showAuth(me.status === 401 ? "" : errorMessage(me.data));
        return;
      }
      if (attempt >= SESSION_RETRY_DELAYS_MS.length) break;
      state.loadingLabel = "Waking up the server…";
      emit();
      await new Promise((resolve) => {
        sessionTimer = setTimeout(resolve, SESSION_RETRY_DELAYS_MS[attempt]);
      });
    }
    state.loadingLabel = "Could not reach the server.";
    state.loadingFailed = true;
    emit();
  }

  // ---------- WebSocket (one per session) ----------
  // Exponential backoff with jitter: ~1s, 2s, 4s ... capped at 30s. The random
  // half stops every client retrying at the same instant after a server restart.
  function reconnectDelayMs(attempt) {
    const ceiling = Math.min(30000, 1000 * 2 ** attempt);
    return ceiling / 2 + Math.random() * (ceiling / 2);
  }

  function stopHeartbeat() {
    clearInterval(pingTimer);
    clearTimeout(pongTimer);
  }

  function closeSocket() {
    clearTimeout(reconnectTimer);
    stopHeartbeat();
    const socket = ws;
    ws = null; // set first: the onclose handler ignores sockets that are not current
    checkSocket = null;
    reconnectAttempt = 0;
    socket?.close();
  }

  function socketIsOpen() {
    return ws !== null && ws.readyState === WebSocket.OPEN;
  }

  function wsSend(payload) {
    if (!socketIsOpen()) return false;
    ws.send(JSON.stringify(payload));
    return true;
  }

  let ticketGeneration = null; // the session that is waiting for a ticket

  function scheduleReconnect() {
    const delay = reconnectDelayMs(reconnectAttempt++);
    setConnection(`Reconnecting in ${Math.ceil(delay / 1000)}s…`, "error");
    reconnectTimer = setTimeout(connectWebSocket, delay);
  }

  async function connectWebSocket() {
    if (!signedIn || ws || ticketGeneration === userStateGeneration) return;
    const generation = userStateGeneration;
    let url = wsUrl();
    if (WS_URL) {
      ticketGeneration = generation;
      setConnection("Connecting…", "");
      let result = null;
      try {
        result = await api("/api/ws-ticket", "POST");
      } catch {
        // Server unreachable (e.g. waking up): retry below.
      } finally {
        if (ticketGeneration === generation) ticketGeneration = null;
      }
      if (generation !== userStateGeneration || !signedIn || ws) return;
      if (result?.status === 401) {
        showAuth("Your session has ended. Please log in again.");
        return;
      }
      if (!result?.ok || !result.data?.ticket) {
        scheduleReconnect();
        return;
      }
      url = `${WS_URL}?ticket=${encodeURIComponent(result.data.ticket)}`;
    }
    const socket = new WebSocket(url);
    ws = socket;
    setConnection("Connecting…", "");

    socket.onopen = () => {
      if (socket !== ws) return;
      reconnectAttempt = 0;
      forgetNotConnected();
      // Only replies that were already tracked may be ended by the answer to
      // this sync: one sent after it is not in that answer yet.
      for (const chat of state.chats.values()) {
        if (chat.generation) chat.generation.awaitingSync = true;
      }
      setConnection("Connected", "connected");
      startHeartbeat();
      // Ask which replies are still running on the server. After a reconnect
      // this is how we learn about replies that kept going while we were away.
      wsSend({ type: "sync" });
    };

    let handledClose = false; // may be reached twice (heartbeat + onclose)
    async function handleClose() {
      if (handledClose) return;
      handledClose = true;
      stopHeartbeat();
      if (socket !== ws) return; // an intentional close
      ws = null;
      setConnection("Reconnecting…", "error");
      // Running replies are NOT lost: the server keeps generating and saving.
      // We only lose the live view until we reconnect and sync.
      try {
        const me = await api("/api/me");
        if (me.status === 401) {
          showAuth("Your session has ended. Please log in again.");
          return;
        }
      } catch {
        // Server unreachable: keep retrying.
      }
      // Coming back to the page may have connected again meanwhile.
      if (generation !== userStateGeneration || ws) return;
      scheduleReconnect();
    }

    // Check this socket now. A frozen page (phone app switch, sleep, back/forward
    // cache) can come back with its socket closed and no close event, or with a
    // connection that looks open but is dead: a ping without a pong finds that.
    function check() {
      if (socket !== ws || socket.readyState === WebSocket.CONNECTING) return;
      if (socket.readyState !== WebSocket.OPEN) {
        handleClose();
        return;
      }
      socket.send(JSON.stringify({ type: "ping" }));
      clearTimeout(pongTimer);
      pongTimer = setTimeout(() => {
        socket.close();
        handleClose(); // a dead socket may never fire onclose
      }, PONG_TIMEOUT_MS);
    }
    checkSocket = check;

    socket.onclose = handleClose;
    socket.onerror = stopHeartbeat; // "close" always follows "error"
    socket.onmessage = (event) => {
      if (socket !== ws) return;
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch {
        return;
      }
      handleServerEvent(msg);
    };

    function startHeartbeat() {
      stopHeartbeat();
      pingTimer = setInterval(check, HEARTBEAT_INTERVAL_MS);
    }
  }

  // The page is shown again after being hidden or frozen, or the network is
  // back. Events sent meanwhile may be lost, so check the socket at once and
  // catch up instead of waiting for the next heartbeat.
  function resume() {
    if (!signedIn || document.visibilityState === "hidden") return;
    void refreshConversations();
    if (ws === null) {
      // Waiting to reconnect: go now rather than after the backoff delay.
      clearTimeout(reconnectTimer);
      reconnectAttempt = 0;
      void connectWebSocket();
    } else if (ws.readyState === WebSocket.OPEN) {
      checkSocket?.();
      // As on (re)connect: only replies tracked now may be ended by this answer.
      for (const chat of state.chats.values()) {
        if (chat.generation) chat.generation.awaitingSync = true;
      }
      wsSend({ type: "sync" });
    } else {
      checkSocket?.(); // closed without a close event: reconnect
    }
    // Show what was saved meanwhile (e.g. from another tab). A reply this page
    // is tracking is left to the sync answer: reloading now would draw it twice.
    const active = state.activeConversationId;
    if (active !== null && !chatState(active).generation) void loadMessages(active);
  }

  const resumeEvents = [];
  if (typeof window !== "undefined") {
    resumeEvents.push([document, "visibilitychange"], [window, "pageshow"], [window, "online"]);
    for (const [target, name] of resumeEvents) target.addEventListener(name, resume);
    window.addEventListener("focus", refreshOnFocus);
    window.addEventListener("popstate", followAddress);
  }

  function forgetNotConnected() {
    for (const chat of state.chats.values()) {
      if (chat.notice === NOT_CONNECTED) setNotice(chat, "");
    }
    if (state.blankError === NOT_CONNECTED) state.blankError = "";
  }

  // ---------- Server events -> per-conversation state ----------
  function handleServerEvent(msg) {
    if (msg.type === "pong") {
      clearTimeout(pongTimer); // the server answered in time
      return;
    }
    if (msg.type === "active") {
      reconcileActive(msg.generations || []);
      showMissedFailures(msg.failed || []);
      return;
    }

    const conversationId = msg.conversation_id;
    if (conversationId === undefined || conversationId === null) {
      // An error that belongs to no conversation (e.g. invalid payload).
      if (msg.type === "error" && activeChat()) {
        setNotice(activeChat(), msg.error, true);
        emit();
      }
      return;
    }

    if (msg.type === "title") { // a new chat was named, after its reply ended
      if (typeof msg.title === "string" && msg.title) nameConversation(conversationId, msg.title);
      return;
    }

    const chat = chatState(conversationId);
    const gen = chat.generation;
    // Stale-event guard: only the reply we are tracking may change this chat.
    const isCurrent = gen !== null && gen.requestId === msg.request_id;

    switch (msg.type) {
      case "start":
        if (!isCurrent) wsSend({ type: "sync" }); // started elsewhere (another tab)
        break;

      case "chunk":
        if (!isCurrent) {
          wsSend({ type: "sync" });
          break;
        }
        // `offset` makes chunks idempotent: a chunk that is already part of a
        // synced snapshot just overwrites the same text instead of doubling it.
        gen.text = gen.text.slice(0, msg.offset ?? gen.text.length) + msg.content;
        emit();
        break;

      case "status":
        if (!isCurrent) break; // it only describes the wait: nothing to sync
        gen.status = { step: msg.step, count: msg.count };
        emit();
        break;

      case "tool_result":
        if (!isCurrent) {
          wsSend({ type: "sync" });
          break;
        }
        if (!Number.isInteger(msg.index) || msg.index < 0 || typeof msg.tool !== "string") {
          break;
        }
        chat.toolResults = [...chat.toolResults];
        chat.toolResults[msg.index] = { tool: msg.tool, result: msg.result };
        // Its card now says it is done: "Saving…" beside it would contradict that.
        if (isCardResult(chat.toolResults[msg.index]) || msg.tool === "create_tasks") {
          gen.status = { step: "replying" };
        }
        emit();
        break;

      case "complete":
      case "cancelled": {
        if (gen !== null && !isCurrent) break; // an old reply's event: ignore
        if (msg.type === "cancelled") {
          const changes = describeChanges(chat.toolResults);
          if (gen) {
            gen.stopped = true;
            gen.changes = changes;
          }
          if (gen) gen.draft = msg.draft;
          // A reply that had already finished was not stopped after all.
          const notice = msg.draft === "completed"
            ? DRAFT_NOTICES.completed
            : [stopNotice(changes, false), DRAFT_NOTICES[msg.draft]].filter(Boolean).join(" ");
          setNotice(chat, notice, msg.draft === "failed");
        }
        finishGeneration(conversationId);
        break;
      }

      case "error":
        if (gen !== null && !isCurrent) break;
        failGeneration(conversationId, msg.error);
        if (msg.request_id) {
          shownFailures.add(msg.request_id);
          wsSend({ type: "seen_failure", request_id: msg.request_id });
        }
        break;

      default:
        break;
    }
  }

  // The server told us what is running. Bring every conversation in line.
  function reconcileActive(list) {
    const runningIds = new Set();
    for (const item of list) {
      runningIds.add(item.conversation_id);
      const chat = chatState(item.conversation_id);
      chat.toolResults = Array.isArray(item.tool_results) ? item.tool_results : [];
      const known = chat.generation?.requestId === item.request_id ? chat.generation : null;
      chat.generation = {
        afterId: known ? known.afterId : lastMessageId(chat),
        editMessageId: known?.editMessageId,
        previous: known?.previous,
        requestId: item.request_id,
        mode: item.mode,
        prompt: item.prompt,
        assistantMessageId: item.assistant_message_id,
        text: item.content || "",
        finishing: false,
        // The server does not repeat a step: without one, only that it runs is known.
        status: known?.status || { step: "" },
      };
      if (!chat.loaded) void loadMessages(item.conversation_id);
    }
    // A reply we thought was running but the server no longer has: it finished
    // (and was saved) while we were disconnected, so just reload the result.
    for (const [conversationId, chat] of state.chats) {
      const gen = chat.generation;
      if (gen?.awaitingSync && !runningIds.has(conversationId) && !gen.finishing) {
        gen.outcomeUnknown = true; // its final event was lost with the connection
        finishGeneration(conversationId);
      }
    }
    emit();
  }

  // Replies that failed while this page was closed or offline: show each once,
  // and always acknowledge, so the server forgets it.
  function showMissedFailures(failed) {
    for (const item of failed) {
      const chat = chatState(item.conversation_id);
      const gen = chat.generation;
      // Another reply runs here now: its own events decide what is shown.
      const other = gen && gen.requestId !== item.request_id;
      if (!other && !shownFailures.has(item.request_id)) {
        shownFailures.add(item.request_id);
        if (Array.isArray(item.tool_results)) chat.toolResults = item.tool_results;
        // The same reply, which reconcileActive just ended as "outcome unknown"
        // when the connection dropped: show its real error instead.
        failGeneration(item.conversation_id, item.error, gen || {
          requestId: item.request_id,
          mode: item.mode,
          prompt: item.prompt,
          attachments: [],
          editMessageId: item.message_id ?? undefined,
          assistantMessageId: item.assistant_message_id,
        });
      }
      wsSend({ type: "seen_failure", request_id: item.request_id });
    }
  }

  // A reply is over. Keep showing its text until the saved messages arrive, so
  // the screen does not flicker; then swap in the database version in one step.
  function finishGeneration(conversationId) {
    const chat = chatState(conversationId);
    refreshLibraryAfter(chat.toolResults, chat.generation);
    if (chat.generation) chat.generation.finishing = true;
    if (chat.notice === WAIT_FOR_REPLY) setNotice(chat, "");
    void loadMessages(conversationId);
    emit();
  }

  // Put text that never reached the database back where the user can resend it,
  // without throwing away anything typed since.
  // The images come back too: the server still holds them as pending uploads.
  function returnPrompt(conversationId, prompt, images = []) {
    const chat = chatState(conversationId);
    for (const image of images) {
      if (chat.pending.length >= MAX_FILES_PER_MESSAGE) break;
      if (!chat.pending.some((p) => p.id === image.id)) chat.pending.push(image);
    }
    const join = (typed) => (typed && typed !== prompt ? `${prompt}\n${typed}` : prompt);
    if (conversationId === state.activeConversationId) state.input = join(state.input);
    else chat.draft = join(chat.draft);
  }

  function failGeneration(conversationId, error, gen = chatState(conversationId).generation) {
    const chat = chatState(conversationId);
    refreshLibraryAfter(chat.toolResults, gen); // tool writes stay even when the reply fails
    chat.generation = null;
    const changes = gen ? describeChanges(chat.toolResults) : [];
    const done = changes.length ? ` Done before the error: ${changes.join("; ")}.` : "";
    // A failed regeneration changes nothing: say so, since the old answer reappears.
    const kept = gen?.mode === "regenerate" ? " The previous answer was kept." : "";
    setNotice(chat, `${error || "Something went wrong."}${done}${kept}`, true);
    const cards = chat.toolResults.some(isCardResult) || Boolean(summarizeBulkTasks(chat.toolResults));
    chat.failedPrompt = gen?.mode === "message" && cards ? gen.prompt : "";
    // A normal message is only saved when the reply succeeds. Give the text
    // back so the user can resend it with one click.
    if (gen?.mode === "message") returnPrompt(conversationId, gen.prompt, gen.attachments);
    // Reload to show what the database really holds.
    void loadMessages(conversationId).then(() => {
      if (gen?.mode === "edit") reopenRejectedEdit(chat, gen);
    });
    emit();
  }

  // The server refused an edit: offer the new text again instead of losing it.
  function reopenRejectedEdit(chat, gen) {
    const message = chat.messages.find((m) => m.message_id === gen.editMessageId);
    if (!message || message.content === gen.prompt || chat.generation) return false;
    chat.editingId = message.message_id;
    chat.editDraft = gen.prompt;
    emit();
    return true;
  }

  // ---------- Loading data ----------
  async function loadMessages(conversationId) {
    const chat = chatState(conversationId);
    const seq = ++chat.loadSeq; // a newer request makes older answers stale
    const { journalSeq, clearSeq, newName } = chat;
    const generation = userStateGeneration;
    let result = null;
    try {
      result = await api(`/api/conversations/${conversationId}`);
    } catch {
      // Handled below, like an error answer.
    }
    if (generation !== userStateGeneration) return;
    if (result?.status === 401) {
      showAuth("Your session has ended. Please log in again.");
      return;
    }
    if (result?.status === 404) {
      dropConversation(conversationId);
      return;
    }
    if (seq !== chat.loadSeq) return;

    // A finished reply is cleared in the same update that shows its messages,
    // so it is never drawn twice (once live, once saved).
    const finished = chat.generation?.finishing ? chat.generation : null;
    if (finished) chat.generation = null;

    if (result?.ok) {
      chat.messages = result.data.messages;
      chat.drafts = result.data.drafts || [];
      // The saved reply carries the changes the server stored: do not show them twice.
      if (finished) chat.toolResults = withoutStoredChanges(chat.toolResults, chat.messages);
      // The waiting cards come along, unless the server could not read them or
      // one was answered since the request: then they are asked for again.
      const { record_proposals: proposals, clear_cards: clearCards } = result.data;
      if (proposals && journalSeq === chat.journalSeq) {
        chat.journalSeq += 1; // a list requested earlier is out of date
        showRecordProposals(chat, proposals);
      } else void loadRecordProposals(conversationId);
      if (clearCards && clearSeq === chat.clearSeq) {
        chat.clearSeq += 1;
        showClearCards(chat, clearCards);
      } else void loadClearCards(conversationId);
      chat.loaded = true;
      chat.loadError = "";
      chat.conversation = result.data.conversation;
      // Named since this was asked for: the answer still has the old title.
      if (chat.newName !== newName) chat.conversation.title = chat.newName;
      updateConversationInList(chat.conversation);
      const saved = (m) => m.role === "user" && m.content === finished.prompt
        && m.message_id > finished.afterId;
      if (finished?.mode === "message" && !chat.messages.some(saved)) {
        returnPrompt(conversationId, finished.prompt, finished.attachments);
        // "failed": the stop's save of the partial answer was lost too.
        const lost = finished.stopped && finished.draft === "failed";
        setNotice(chat, finished.stopped
          ? [stopNotice(finished.changes, true), lost ? DRAFT_NOTICES.failed : ""]
            .filter(Boolean).join(" ")
          : "Your message was not saved. It is back in the box.", lost);
      }
      // A regeneration whose ending we missed may have failed: if the old
      // answer is still saved, say so instead of letting it reappear silently.
      if (finished?.outcomeUnknown && finished.previous
          && chat.messages.some((m) => m.message_id === finished.assistantMessageId
            && m.content === finished.previous.content
            && m.created_at === finished.previous.createdAt)) {
        setNotice(chat, "The regeneration did not finish. The previous answer was kept.", true);
      }
      // An edit that did not finish changed nothing: offer the new text again.
      if (finished?.mode === "edit" && reopenRejectedEdit(chat, finished) && !finished.stopped) {
        setNotice(chat, "Your edit was not saved.");
      }
    } else {
      chat.loadError = result
        ? errorMessage(result.data)
        : "Could not reach the server to load this chat.";
      // A stopped edit or regeneration replaced nothing: keep what is shown.
      const replacedNothing = finished?.stopped && finished.mode !== "message"
        && finished.draft !== "completed";
      if (finished && !replacedNothing) keepUnsaved(conversationId, chat, finished);
    }
    emit();
  }

  // The reload after a reply failed: keep what is on screen. These messages
  // have no database id, so their Edit and Regenerate stay disabled.
  function keepUnsaved(conversationId, chat, gen) {
    if (!gen.text) {
      if (gen.mode === "message") returnPrompt(conversationId, gen.prompt, gen.attachments);
      return;
    }
    const reply = { message_id: null, role: "assistant", content: gen.text };
    if (gen.mode === "regenerate") {
      const index = chat.messages.findIndex((m) => m.message_id === gen.assistantMessageId);
      if (index >= 0) chat.messages = [...chat.messages.slice(0, index), reply];
      return;
    }
    const question = gen.mode === "message"
      ? [{ message_id: null, role: "user", content: gen.prompt, attachments: gen.attachments }]
      : [];
    chat.messages = [...chat.messages, ...question, reply];
  }

  function reloadConversation(conversationId) {
    chatState(conversationId).loadError = "";
    emit();
    void loadMessages(conversationId);
  }

  function updateConversationInList(conversation) {
    const known = state.conversations.some(
      (c) => c.conversation_id === conversation.conversation_id,
    );
    if (!known) return;
    state.conversations = state.conversations.map((item) =>
      item.conversation_id === conversation.conversation_id ? conversation : item,
    );
    sortConversations();
  }

  function nameConversation(conversationId, title) {
    const chat = state.chats.get(conversationId);
    if (chat) {
      chat.newName = title;
      if (chat.conversation) chat.conversation = { ...chat.conversation, title };
    }
    state.conversations = state.conversations.map((item) => (
      item.conversation_id === conversationId ? { ...item, title } : item));
    emit();
  }

  function sortConversations() {
    state.conversations = [...state.conversations].sort(
      (a, b) => parseTime(b.updated_at) - parseTime(a.updated_at),
    );
  }

  function appendConversations(items) {
    const known = new Set(state.conversations.map((c) => c.conversation_id));
    state.conversations = [
      ...state.conversations,
      ...items.filter((item) => !known.has(item.conversation_id)),
    ];
    sortConversations(); // out-of-order rows would repeat date headings
  }

  async function loadConversations() {
    const generation = userStateGeneration;
    state.conversationsLoading = true;
    state.listError = "";
    emit();
    try {
      const result = await api(`/api/conversations?limit=${CONVERSATION_PAGE_SIZE}&offset=0`);
      if (generation !== userStateGeneration) return;
      if (!result.ok) {
        if (result.status === 401) showAuth("Your session has ended. Please log in again.");
        else state.listError = `Could not load chats: ${errorMessage(result.data)}`;
        return;
      }
      appendConversations(result.data.conversations);
      state.conversationOffset = result.data.pagination.offset + result.data.conversations.length;
      state.conversationTotalCount = result.data.pagination.total_count;
    } catch {
      if (generation === userStateGeneration) {
        state.listError = "Could not load chats: the server cannot be reached.";
      }
    } finally {
      if (generation === userStateGeneration) {
        state.conversationsLoading = false;
        emit();
      }
    }
  }

  // Catch up the sidebar with chats created or renamed in another window or on
  // another device. Quiet: on failure the list on screen simply stays.
  async function refreshConversations() {
    if (refreshingConversations || state.conversationsLoading) return;
    refreshingConversations = true;
    const generation = userStateGeneration;
    try {
      const result = await api(`/api/conversations?limit=${CONVERSATION_PAGE_SIZE}&offset=0`);
      if (generation !== userStateGeneration || !result.ok) return;
      const fresh = new Map(result.data.conversations.map((c) => [c.conversation_id, c]));
      const known = new Set(state.conversations.map((c) => c.conversation_id));
      const added = result.data.conversations.filter((c) => !known.has(c.conversation_id));
      // A chat with a running reply keeps the title shown until it is saved.
      state.conversations = state.conversations.map((c) => (
        state.chats.get(c.conversation_id)?.generation ? c : fresh.get(c.conversation_id) ?? c
      ));
      appendConversations(added);
      state.conversationOffset += added.length; // they are the newest on the server
      state.conversationTotalCount = result.data.pagination.total_count;
      state.listError = "";
      emit();
    } catch {
      // Unreachable server: the next return to the page tries again.
    } finally {
      refreshingConversations = false;
    }
  }

  // Another window can take over without this one ever being hidden.
  function refreshOnFocus() {
    if (signedIn) void refreshConversations();
  }

  async function loadMoreConversations() {
    if (state.conversationsLoading || state.conversationOffset >= state.conversationTotalCount) {
      return;
    }
    const generation = userStateGeneration;
    const offset = state.conversationOffset;
    state.conversationsLoading = true;
    emit();
    try {
      const result = await api(
        `/api/conversations?limit=${CONVERSATION_PAGE_SIZE}&offset=${offset}`,
      );
      if (generation !== userStateGeneration) return;
      if (!result.ok) {
        if (result.status === 401) showAuth("Your session has ended. Please log in again.");
        return;
      }
      appendConversations(result.data.conversations);
      state.conversationOffset = result.data.pagination.offset + result.data.conversations.length;
      state.conversationTotalCount = result.data.pagination.total_count;
    } catch {
      // Keep the list we have; the button stays available to retry.
    } finally {
      if (generation === userStateGeneration) {
        state.conversationsLoading = false;
        emit();
      }
    }
  }

  // ---------- Conversations: select / create / delete ----------
  function openSidebar() {
    state.sidebarOpen = true;
    emit();
  }

  function closeSidebar() {
    state.sidebarOpen = false;
  }

  function resetSearch() {
    clearSearchResults("");
    state.searchQuery = "";
  }

  function saveDraft() {
    const chat = activeChat();
    if (chat) chat.draft = state.input;
    else state.blankDraft = state.input;
  }

  function restoreDraft() {
    const chat = activeChat();
    state.input = chat ? chat.draft : state.blankDraft;
  }

  // Switching only changes which conversation is DISPLAYED. It does not touch
  // the socket and does not cancel anything: the other chat keeps generating.
  function selectConversation(conversationId) {
    closePanels();
    closeSidebar();
    resetSearch();
    if (conversationId === state.activeConversationId) {
      emit();
      return;
    }
    saveDraft();
    navigation += 1;
    pushAddress = true;
    showConversation(conversationId);
  }

  function showConversation(conversationId) {
    state.activeConversationId = conversationId;
    state.blankError = "";
    restoreDraft();
    scroll.stickToBottom = true;
    emit();
    // Refresh from the database (skip nothing: it is cheap, and a reply may
    // have finished while we were looking at another chat).
    void loadMessages(conversationId);
  }

  // "New chat" is lazy: it shows a blank screen and the conversation is only
  // created on the server when the first message is sent. Nothing is cleared.
  function startNewChat() {
    closePanels();
    closeSidebar();
    resetSearch();
    focusInput();
    if (state.activeConversationId === null) {
      emit();
      return;
    }
    saveDraft();
    navigation += 1;
    pushAddress = true;
    state.activeConversationId = null;
    state.blankError = "";
    restoreDraft();
    emit();
  }

  function showBlankError(text) {
    state.blankError = text;
    emit();
  }

  async function createConversation() {
    if (creatingConversation) return null;
    creatingConversation = true;
    const generation = userStateGeneration;
    const startedAt = navigation;
    try {
      const result = await api("/api/conversations", "POST", { title: DEFAULT_TITLE });
      if (generation !== userStateGeneration) return null;
      if (!result.ok) {
        if (result.status === 401) showAuth("Your session has ended. Please log in again.");
        else showBlankError(errorMessage(result.data));
        return null;
      }
      const created = result.data.conversation;
      state.conversations = [
        created,
        ...state.conversations.filter((c) => c.conversation_id !== created.conversation_id),
      ];
      state.conversationOffset += 1;
      state.conversationTotalCount += 1;
      const chat = chatState(created.conversation_id);
      chat.loaded = true; // brand new: nothing to fetch
      // Show it only if the user is still waiting for it.
      if (navigation === startedAt) {
        state.activeConversationId = created.conversation_id;
        state.blankError = "";
      }
      emit();
      return created.conversation_id;
    } catch {
      if (generation === userStateGeneration) {
        showBlankError("Could not reach the server to create a chat.");
      }
      return null;
    } finally {
      creatingConversation = false;
    }
  }

  async function deleteConversation(conversationId) {
    if (!await askConfirm("Delete this chat? This cannot be undone.", "Delete")) return;
    const generation = userStateGeneration;
    // Stop a running reply first so the server does not try to save into a
    // conversation that no longer exists.
    const running = state.chats.get(conversationId)?.generation;
    if (running) {
      wsSend({ type: "cancel", request_id: running.requestId, conversation_id: conversationId });
    }
    state.sidebarError = "";
    emit();
    try {
      const result = await api(`/api/conversations/${conversationId}`, "DELETE");
      if (generation !== userStateGeneration) return;
      if (!result.ok) {
        if (result.status === 401) showAuth("Your session has ended. Please log in again.");
        else showSidebarError(errorMessage(result.data));
        return;
      }
      dropConversation(conversationId);
    } catch {
      if (generation === userStateGeneration) {
        showSidebarError("Could not reach the server to delete this chat.");
      }
    }
  }

  function showSidebarError(text) {
    state.sidebarError = text;
    emit();
  }

  // Remove a conversation from the screen and from memory.
  function dropConversation(conversationId) {
    const wasListed = state.conversations.some((c) => c.conversation_id === conversationId);
    state.conversations = state.conversations.filter((c) => c.conversation_id !== conversationId);
    state.chats.delete(conversationId);
    state.searchResults = state.searchResults.filter((r) => r.conversation_id !== conversationId);
    if (state.searchActive) state.searchStatus = matchCount(state.searchResults.length);
    if (wasListed) {
      if (state.conversationOffset > 0) state.conversationOffset -= 1;
      state.conversationTotalCount = Math.max(0, state.conversationTotalCount - 1);
    }
    if (state.activeConversationId === conversationId) {
      navigation += 1;
      state.activeConversationId = null;
      // Not selectConversation: the drawer and search stay as they are.
      if (state.conversations.length) {
        showConversation(state.conversations[0].conversation_id);
        return;
      }
      restoreDraft();
    }
    emit();
  }

  // ---------- Sending ----------
  function notifyActive(text, isError) {
    const chat = activeChat();
    if (chat) {
      setNotice(chat, text, isError);
      emit();
    } else {
      showBlankError(text);
    }
  }

  // The newest saved message: anything saved by a reply comes after it.
  function lastMessageId(chat) {
    return Math.max(0, ...chat.messages.map((m) => m.message_id ?? 0));
  }

  // A new turn moves on from the cards under the newest reply. Finished ones
  // (saved, applied, deleted, undone) stay under that reply for this page's
  // life; ones still waiting go, as the server ends them with the new run.
  // Each frame is a small chat-like holder, so the cards' buttons keep working.
  function keepFinishedCards(chat) {
    const done = (items) => items.filter((item) => item.done);
    const frame = {
      conversationId: chat.conversationId,
      messageId: lastAssistantId(chat), // null: shown before the first message
      toolResults: chat.toolResults,
      journalDrafts: done(chat.journalDrafts),
      trackerDrafts: done(chat.trackerDrafts),
      bookDrafts: done(chat.bookDrafts || []),
      clearCards: done(chat.clearCards),
      notice: "",
      bulkUndoing: false,
      journalSeq: 0,
      clearSeq: 0,
    };
    chat.toolResults = [];
    chat.journalDrafts = chat.journalDrafts.filter((item) => !item.done);
    chat.trackerDrafts = chat.trackerDrafts.filter((item) => !item.done);
    chat.bookDrafts = (chat.bookDrafts || []).filter((item) => !item.done);
    chat.clearCards = chat.clearCards.filter((item) => !item.done);
    const shown = frame.toolResults.some(isCardResult) || summarizeBulkTasks(frame.toolResults)
      || frame.journalDrafts.length || frame.trackerDrafts.length || frame.bookDrafts.length
      || frame.clearCards.length;
    // A failed turn's cards go: the message is sent again and makes its own.
    if (shown && !chat.failedPrompt) chat.pastCards.push(frame);
  }

  function lastAssistantId(chat) {
    const replies = chat.messages.filter((m) => m.role === "assistant" && m.message_id != null);
    return replies.length ? replies[replies.length - 1].message_id : null;
  }

  function startGeneration(chat, fields) {
    keepFinishedCards(chat);
    chat.generation = {
      assistantMessageId: null, prompt: "", text: "", finishing: false,
      afterId: lastMessageId(chat), ...fields,
    };
    chat.toolResults = [];
    chat.failedPrompt = "";
    setNotice(chat, "");
    scroll.stickToBottom = true;
    emit();
  }

  /** Returns the id of the conversation the message was sent to, or null. */
  async function submitMessage(rawText, images = []) {
    const text = rawText.trim();
    if (!text && !images.length) return null;

    if (!socketIsOpen()) {
      notifyActive(NOT_CONNECTED, true);
      return null;
    }
    // Fixed now: the user may look at another chat while one is being created.
    const conversationId = state.activeConversationId ?? await createConversation();
    if (conversationId === null) return null;
    const chat = chatState(conversationId);
    if (chat.generation) {
      setNotice(chat, WAIT_FOR_REPLY);
      emit();
      return null;
    }
    chat.createdByAttach = false; // it is a real chat from now on

    const requestId = newRequestId();
    const sent = wsSend({
      type: "message",
      request_id: requestId,
      conversation_id: conversationId,
      content: text,
      ...(images.length ? { attachment_ids: images.map((image) => image.id) } : {}),
    });
    if (!sent) {
      notifyActive(NOT_CONNECTED, true);
      return null;
    }
    if (images.length) chat.pending = chat.pending.filter((p) => !images.includes(p));

    // Show a title right away; the server confirms it when the reply is saved.
    let listed = state.conversations.find((c) => c.conversation_id === conversationId);
    if (!listed && chat.conversation) { // an older chat, opened from search
      listed = { ...chat.conversation };
      state.conversations = [...state.conversations, listed];
      state.conversationOffset += 1; // it is now the newest on the server
    }
    if (listed && (!listed.title || listed.title === DEFAULT_TITLE) && chat.messages.length === 0) {
      listed.title = text ? shortTitle(text) : "Image";
    }
    if (listed) listed.updated_at = new Date().toISOString();
    sortConversations();

    // A new message moves on from earlier cards: the server drops them when
    // the reply is saved, and every end of the reply reloads what it kept
    // (a correction's card, or all of them after a failure).
    // A typed "yes" or "no" may answer a journal card without any tool call.
    const journalPending = chat.journalDrafts.some((draft) => !draft.done);
    keepFinishedCards(chat);
    chat.journalDrafts = [];
    chat.trackerDrafts = [];
    chat.bookDrafts = [];
    chat.clearCards = [];
    chat.journalSeq += 1; // lists requested earlier would bring them back
    chat.clearSeq += 1;
    startGeneration(chat, { requestId, mode: "message", prompt: text, attachments: images });
    chat.generation.journalPending = journalPending;
    return conversationId;
  }

  async function submitComposer() {
    const text = state.input;
    const source = state.activeConversationId;
    const images = readyImages(activeChat());
    if (!text.trim() && !images.length) return;
    if (uploading(activeChat())) return;
    const target = await submitMessage(text, images);
    if (target !== null) clearSent(text, [source, target]);
  }

  // ---------- Image attachments ----------
  const readyImages = (chat) => (chat ? chat.pending.filter((p) => p.id !== null) : []);
  const uploading = (chat) => Boolean(chat?.pending.some((p) => p.id === null));

  function canSubmit() {
    const chat = activeChat();
    if (uploading(chat)) return false;
    return Boolean(state.input.trim()) || readyImages(chat).length > 0;
  }

  // Best effort: a file that is not deleted here expires on the server.
  function forgetUpload(id) {
    void api(`/api/attachments/${id}`, "DELETE").catch(() => {});
  }

  async function uploadAttachments(files) {
    const list = [...files];
    if (!list.length) return;
    // Check the files BEFORE anything is created: a refused file must not
    // leave an empty chat behind. The last notice wins, and a later accepted
    // file clears an earlier refusal.
    const onBlankScreen = state.activeConversationId === null;
    const already = onBlankScreen ? 0 : chatState(state.activeConversationId).pending.length;
    const accepted = [];
    let notice = "";
    for (const file of list) {
      if (!ATTACHMENT_TYPES.includes(file.type)) {
        notice = `${file.name}: only PNG, JPEG or PDF files can be attached.`;
      } else if (file.size > MAX_FILE_BYTES) {
        notice = `${file.name}: files can be at most 4 MB.`;
      } else if (already + accepted.length >= MAX_FILES_PER_MESSAGE) {
        notice = `You can attach at most ${MAX_FILES_PER_MESSAGE} files to a message.`;
      } else {
        accepted.push(file);
        notice = "";
      }
    }
    if (!accepted.length) {
      if (onBlankScreen) showBlankError(notice);
      else {
        setNotice(chatState(state.activeConversationId), notice, true);
        emit();
      }
      return;
    }
    // A new chat has no conversation to hold the files yet.
    const conversationId = state.activeConversationId ?? await createConversation();
    if (conversationId === null) return;
    const chat = chatState(conversationId);
    // Remembered so the empty chat can be deleted again if the files fail.
    if (onBlankScreen) chat.createdByAttach = true;
    const generation = userStateGeneration;
    setNotice(chat, notice, Boolean(notice));
    for (const file of accepted) {
      const entry = { key: crypto.randomUUID(), id: null, filename: file.name, mime: file.type, size_bytes: file.size, pages: 0 };
      chat.pending.push(entry);
      emit();
      void sendUpload(chat, conversationId, entry, file, generation);
    }
    emit();
  }

  // A chat that exists only because a file was attached to it is deleted again
  // when its files fail or are all removed and nothing else was added to it.
  async function discardAttachChat(conversationId, message = "") {
    const chat = state.chats.get(conversationId);
    if (!chat?.createdByAttach || chat.pending.length || chat.messages.length || chat.generation) return;
    chat.createdByAttach = false;
    const generation = userStateGeneration;
    let result = null;
    try {
      result = await api(`/api/conversations/${conversationId}`, "DELETE");
    } catch {
      // The empty chat stays in the list, as before; nothing else to undo.
    }
    if (generation !== userStateGeneration || !result?.ok) return;
    const wasActive = state.activeConversationId === conversationId;
    const typed = state.input;
    if (wasActive) {
      navigation += 1;
      state.activeConversationId = null; // back to the blank "new chat" screen
    }
    dropConversation(conversationId);
    if (wasActive) {
      state.input = typed; // what the user typed stays in the box
      state.blankDraft = typed;
      if (message) state.blankError = message;
      emit();
    }
  }

  async function sendUpload(chat, conversationId, entry, file, generation) {
    const form = new FormData();
    form.append("file", file);
    form.append("upload_id", entry.key);
    let result = null;
    try {
      result = await api(`/api/conversations/${conversationId}/attachments`, "POST", form);
    } catch {
      // Handled below, like an error answer.
    }
    if (generation !== userStateGeneration) return;
    const kept = chat.pending.includes(entry);
    if (result?.ok) {
      if (!kept || !state.chats.has(conversationId)) { // removed meanwhile
        forgetUpload(result.data.id);
        return;
      }
      entry.id = result.data.id;
      entry.mime = result.data.mime;
      entry.filename = result.data.filename;
      entry.pages = result.data.pages ?? 0;
      emit();
      return;
    }
    if (!kept) return;
    chat.pending = chat.pending.filter((p) => p !== entry);
    if (result?.status === 401) {
      showAuth("Your session has ended. Please log in again.");
      return;
    }
    const readable = result && (result.status === 400 || result.status === 413) && result.data?.detail;
    const reason = readable ? `${file.name}: ${result.data.detail}` : `Could not attach ${file.name}. Try again.`;
    setNotice(chat, reason, true);
    emit();
    void discardAttachChat(conversationId, reason);
  }

  function removePendingAttachment(chat, entry) {
    chat.pending = chat.pending.filter((p) => p !== entry);
    if (entry.id !== null) forgetUpload(entry.id);
    emit();
    const conversationId = [...state.chats].find(([, c]) => c === chat)?.[0];
    if (conversationId !== undefined) void discardAttachChat(conversationId);
  }

  // Remove the text that was just sent, and nothing typed since.
  function clearSent(text, ids) {
    if (ids.includes(state.activeConversationId) && state.input === text) state.input = "";
    for (const id of ids) {
      if (id === null) {
        if (state.blankDraft === text) state.blankDraft = "";
      } else if (state.chats.get(id)?.draft === text) {
        state.chats.get(id).draft = "";
      }
    }
    emit();
  }

  function setInput(value) {
    state.input = value;
    emit();
  }

  // Edit: change a user message and re-answer from there (later messages go).
  function startEdit(chat, message) {
    chat.editingId = message.message_id;
    chat.editDraft = message.content;
    emit();
  }

  function setEditDraft(chat, value) {
    chat.editDraft = value;
    emit();
  }

  function cancelEdit(chat) {
    chat.editingId = null;
    emit();
  }

  function saveEdit(chat, message) {
    if (chat.generation) { // never replace a reply that is still running
      setNotice(chat, WAIT_FOR_REPLY);
      emit();
      return;
    }
    const newText = chat.editDraft.trim();
    if (!newText || newText === message.content) {
      cancelEdit(chat);
      return;
    }
    const requestId = newRequestId();
    const sent = wsSend({
      type: "message",
      mode: "edit",
      message_id: message.message_id,
      request_id: requestId,
      conversation_id: state.activeConversationId,
      content: newText,
    });
    if (!sent) {
      setNotice(chat, NOT_CONNECTED, true);
      emit();
      return;
    }
    // Mirror what the server does: keep messages up to this one, new text.
    const index = chat.messages.findIndex((m) => m.message_id === message.message_id);
    chat.messages = chat.messages.slice(0, index + 1);
    chat.messages[index] = { ...message, content: newText };
    chat.editingId = null;
    startGeneration(chat, {
      requestId, mode: "edit", prompt: newText, editMessageId: message.message_id,
    });
  }

  // Regenerate: write a new answer for an existing assistant message.
  async function regenerate(chat, message, isLast) {
    if (!isLast && !await askConfirm(
      "Regenerating replaces this answer and removes the messages after it. Continue?",
      "Regenerate",
    )) return;
    // Things may have moved on while the dialog was open.
    if (chat.generation || chat !== activeChat()) return;
    const requestId = newRequestId();
    const sent = wsSend({
      type: "message",
      mode: "regenerate",
      assistant_message_id: message.message_id,
      request_id: requestId,
      conversation_id: state.activeConversationId,
      content: "",
    });
    if (!sent) {
      setNotice(chat, NOT_CONNECTED, true);
      emit();
      return;
    }
    startGeneration(chat, {
      requestId, mode: "regenerate", assistantMessageId: message.message_id,
      // To tell later whether the saved answer was ever replaced.
      previous: { content: message.content, createdAt: message.created_at },
    });
  }

  function stopActiveGeneration() {
    const chat = activeChat();
    if (!chat?.generation || chat.generation.finishing) return;
    const sent = wsSend({
      type: "cancel",
      request_id: chat.generation.requestId,
      conversation_id: state.activeConversationId,
    });
    if (sent) {
      chat.generation.stopRequested = true; // until the server confirms with "cancelled"
    } else {
      setNotice(chat, NOT_CONNECTED, true);
    }
    emit();
  }

  // A suggestion card sends at once and leaves the composer alone.
  async function useHint(prompt) {
    const sent = await submitMessage(prompt);
    if (sent === null && !state.input) {
      state.input = prompt;
      emit();
    }
  }

  // ---------- Memory undo ----------
  const savedPath = (item) => {
    const spec = SAVED_TOOLS[item.tool];
    return `${LIBRARY[spec.section].list}/${item.result[spec.id]}`;
  };

  /** Undo something the assistant added: delete it. */
  async function undoSaved(chat, index) {
    const item = chat.toolResults[index];
    if (!isSavedResult(item) || item.undone || item.undoing || item.saving) return;
    const spec = SAVED_TOOLS[item.tool];
    const failed = `Could not undo ${spec.noun}:`;
    let path = savedPath(item);
    if (item.tool === "create_task") path += `?idempotency_key=${encodeURIComponent(newRequestId())}`;

    const generation = userStateGeneration;
    item.undoing = true;
    emit();
    try {
      const response = await api(path, "DELETE");
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        sessionEnded();
        return;
      }
      // 404: already gone, which is what Undo wanted.
      if (!response.ok && response.status !== 404) {
        throw new Error(errorMessage(response.data));
      }
      item.undone = true;
      item.editing = false;
      if (chat.notice.startsWith(failed)) setNotice(chat, "");
      markLibraryStale([spec.section]);
    } catch (error) {
      const detail = error instanceof Error ? error.message : "The request failed.";
      setNotice(chat, `${failed} ${detail}`, true);
    } finally {
      item.undoing = false;
      emit();
    }
  }

  /** A task the bulk card lists as added (state is kept on it), or undefined. */
  function bulkTask(chat, taskId) {
    return chat.toolResults
      .filter((item) => item?.tool === "create_tasks" && Array.isArray(item.result?.added))
      .flatMap((item) => item.result.added)
      .find((task) => task?.task_id === taskId);
  }

  /** Delete one task the bulk card added. Resolves to false if it failed. */
  async function removeBulkTask(chat, task, generation) {
    task.removing = true;
    emit();
    try {
      const key = encodeURIComponent(newRequestId());
      const response = await api(`/api/tasks/${task.task_id}?idempotency_key=${key}`, "DELETE");
      if (generation !== userStateGeneration) return false;
      if (response.status === 401) {
        sessionEnded();
        return false;
      }
      // 404: already gone, which is what Undo wanted.
      if (!response.ok && response.status !== 404) throw new Error(errorMessage(response.data));
      task.removed = true;
      if (chat.notice.startsWith("Could not undo task:")) setNotice(chat, "");
      return true;
    } catch (error) {
      if (generation !== userStateGeneration) return false;
      setNotice(chat, `Could not undo task: ${failureText(error)}`, true);
      return false;
    } finally {
      if (generation === userStateGeneration) {
        task.removing = false;
        emit();
      }
    }
  }

  /** Undo one task of the bulk card. */
  async function undoBulkTask(chat, taskId) {
    const task = bulkTask(chat, taskId);
    if (!task || task.removed || task.removing || chat.bulkUndoing) return;
    if (await removeBulkTask(chat, task, userStateGeneration)) markLibraryStale(["tasks"]);
  }

  /** Undo every task of the bulk card still kept, one by one, stopping at a failure. */
  async function undoBulkTasks(chat) {
    if (chat.bulkUndoing) return;
    const tasks = chat.toolResults
      .filter((item) => item?.tool === "create_tasks" && Array.isArray(item.result?.added))
      .flatMap((item) => item.result.added)
      .filter((task) => Number.isSafeInteger(task?.task_id) && !task.removed && !task.removing
        && !task.changed_since);
    if (!tasks.length) return;
    const generation = userStateGeneration;
    chat.bulkUndoing = true;
    emit();
    let removed = false;
    try {
      for (const task of tasks) {
        if (!await removeBulkTask(chat, task, generation)) break;
        removed = true;
      }
    } finally {
      if (generation === userStateGeneration) {
        chat.bulkUndoing = false;
        if (removed) markLibraryStale(["tasks"]);
        emit();
      }
    }
  }

  /** Undo the assistant marking a task done: open it again. */
  async function undoDone(chat, index) {
    const item = chat.toolResults[index];
    if (!isDoneResult(item) || item.undone || item.undoing || item.gone) return;
    const generation = userStateGeneration;
    item.undoing = true;
    item.undoError = "";
    emit();
    try {
      const response = await api(`/api/tasks/${item.result.task_id}/reopen`, "POST",
        { idempotency_key: newRequestId() });
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        sessionEnded();
        return;
      }
      if (response.status === 404) {
        item.gone = true;
        item.undoError = "It was deleted since, so there is nothing to undo.";
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
      item.undone = true;
      markLibraryStale(["tasks"]);
    } catch (error) {
      if (generation !== userStateGeneration) return;
      item.undoError = failureText(error);
    } finally {
      if (generation === userStateGeneration) {
        item.undoing = false;
        emit();
      }
    }
  }

  /**
   * The PUT body that writes back what an update replaced. `expected` is what
   * the update wrote: the server refuses (409) if the item no longer holds it.
   */
  function undoBody(kind, { before, after }) {
    return kind === "update_task"
      ? {
        title: before.title,
        // The exact old moment (an ISO time in UTC), a date-only deadline, or none.
        due_at_local: before.due_at_utc || before.legacy_due_date || "",
        idempotency_key: newRequestId(),
        expected: {
          title: after.title,
          due_at_utc: after.due_at_utc || "",
          legacy_due_date: after.legacy_due_date || "",
        },
      }
      : {
        title: before.title,
        content: before.content,
        expected: { title: after.title, content: after.content },
      };
  }

  // A 409 on an Undo: the item changed since, so the old values were not written.
  const CHANGED_SINCE = "It was changed since, so it was not undone.";

  /** Undo one task the bulk card lists as updated: write its old values back. */
  async function undoBulkUpdate(chat, taskId) {
    const task = chat.toolResults
      .filter((item) => item?.tool === "create_tasks" && Array.isArray(item.result?.updated))
      .flatMap((item) => item.result.updated)
      .find((entry) => entry?.task_id === taskId);
    if (!task?.undo?.before || !task.undo.after || task.undone || task.removing
      || task.changed_since || chat.bulkUndoing) return;
    const generation = userStateGeneration;
    task.removing = true;
    emit();
    try {
      const response = await api(`/api/tasks/${taskId}`, "PUT", undoBody("update_task", task.undo));
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        sessionEnded();
        return;
      }
      if (response.status === 409) {
        task.changed_since = true; // no Undo on the row any more
        setNotice(chat, `Could not undo task: ${CHANGED_SINCE}`, true);
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
      task.undone = true;
      markLibraryStale(["tasks"]);
    } catch (error) {
      if (generation !== userStateGeneration) return;
      setNotice(chat, `Could not undo task: ${failureText(error)}`, true);
    } finally {
      if (generation === userStateGeneration) {
        task.removing = false;
        emit();
      }
    }
  }

  /** Write back what one update replaced, marking the card's own state. Refused if changed since. */
  async function writeBackUndo(item) {
    if (!isUndoableResult(item) || item.undone || item.undoing || item.gone) return;
    const kind = undoKind(item);
    const spec = UNDO_TOOLS[kind];
    const generation = userStateGeneration;
    item.undoing = true;
    item.undoError = "";
    emit();
    try {
      const response = await api(`${LIBRARY[spec.section].list}/${item.result[spec.id]}`, "PUT",
        undoBody(kind, item.result.undo));
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        sessionEnded();
        return;
      }
      if (response.status === 404) {
        item.gone = true;
        item.undoError = "It was deleted since, so there is nothing to undo.";
        return;
      }
      if (response.status === 409) {
        item.gone = true;
        item.undoError = CHANGED_SINCE;
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
      item.undone = true;
      markLibraryStale([spec.section]);
    } catch (error) {
      if (generation !== userStateGeneration) return;
      item.undoError = failureText(error);
    } finally {
      if (generation === userStateGeneration) {
        item.undoing = false;
        emit();
      }
    }
  }

  /** Undo one of the live reply's updates. */
  async function undoChange(chat, index) {
    await writeBackUndo(chat.toolResults[index]);
  }

  /** Undo a change card kept under a saved reply. */
  async function undoLastingChange(conversationId, messageId, cardIndex) {
    const message = chatState(conversationId).messages.find((m) => m.message_id === messageId);
    await writeBackUndo(message?.change_cards?.[cardIndex]);
  }

  /** Open (true) or close (false) the editor on a saved item's card. */
  function editSaved(chat, index, open) {
    const item = chat.toolResults[index];
    if (!item || item.undone || item.saving) return;
    item.editing = Boolean(open);
    item.editError = "";
    emit();
  }

  /** The PUT body for a card's edit, or why it cannot be sent. */
  function savedEditBody(item, fields) {
    const title = String(fields.title || "").trim();
    if (item.tool === "create_task") {
      if (!title) return { error: "Task title cannot be blank." };
      const body = { title, idempotency_key: newRequestId() };
      // Left out, the deadline stays as it is; "" clears it.
      if (fields.due_at_local !== undefined) body.due_at_local = String(fields.due_at_local).trim();
      return { body };
    }
    const content = String(fields.content || "").trim();
    if (!title || !content) return { error: "Title and text cannot be blank." };
    return { body: { title, content } };
  }

  /** Save the user's change to an item shown on its card; last write wins. */
  async function saveSaved(chat, index, fields) {
    const item = chat.toolResults[index];
    if (!isSavedResult(item) || item.undone || item.saving || item.undoing) return;
    const spec = SAVED_TOOLS[item.tool];
    const { body, error } = savedEditBody(item, fields);
    if (error) {
      item.editError = error;
      emit();
      return;
    }
    const generation = userStateGeneration;
    item.saving = true;
    item.editError = "";
    emit();
    try {
      const response = await api(savedPath(item), "PUT", body);
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        sessionEnded();
        return;
      }
      if (response.status === 404) throw new Error("It was deleted since.");
      if (!response.ok) throw new Error(errorMessage(response.data));
      const saved = response.data?.[LIBRARY[spec.section].item] || body;
      const keep = item.tool === "create_task"
        ? ["title", "due_at_utc", "timezone", "legacy_due_date"] : ["title", "content"];
      const changes = Object.fromEntries(keep.filter((key) => key in saved).map((key) => [key, saved[key]]));
      item.result = { ...item.result, ...changes };
      item.editing = false;
      markLibraryStale([spec.section]);
    } catch (error) {
      if (generation !== userStateGeneration) return;
      item.editError = failureText(error);
    } finally {
      if (generation === userStateGeneration) {
        item.saving = false;
        emit();
      }
    }
  }

  // ---------- Stopped drafts ----------
  /** Show the listed proposals. The server lists only cards still waiting:
   * finished ones stay shown. */
  function showRecordProposals(chat, listed) {
    const withFinished = (shown, waiting) => [
      ...shown.filter((item) => item.done
        && !waiting.some((other) => other.proposal_id === item.proposal_id)),
      ...waiting,
    ];
    chat.journalDrafts = withFinished(chat.journalDrafts, listed.journal);
    chat.trackerDrafts = withFinished(chat.trackerDrafts, listed.trackers);
    chat.bookDrafts = withFinished(chat.bookDrafts || [], listed.books || []);
  }

  /** Show the listed delete cards, next to the finished ones. */
  function showClearCards(chat, listed) {
    const key = (card) => `${card.action}:${card.scope}`;
    chat.clearCards = [
      ...chat.clearCards.filter((card) => card.done
        && !listed.some((other) => key(other) === key(card))),
      ...listed,
    ];
  }

  /** The journal and tracker cards waiting in this chat (record proposals). */
  async function loadRecordProposals(conversationId) {
    const chat = chatState(conversationId);
    const seq = ++chat.journalSeq;
    const generation = userStateGeneration;
    try {
      const response = await api(`/api/conversations/${conversationId}/record-proposals`);
      if (generation !== userStateGeneration || seq !== chat.journalSeq || !response.ok) return;
      showRecordProposals(chat, response.data);
      emit();
    } catch {
      // The cards come back with the next load.
    }
  }

  /** Save (with the card's edits, if any) or Dismiss one record proposal. */
  function answerProposal(chat, draft, confirm, edits, editsName) {
    const body = { decision: confirm ? "save" : "dismiss" };
    if (confirm && edits) body[editsName] = edits;
    return api(
      `/api/conversations/${chat.conversationId}/record-proposals/${encodeURIComponent(draft.proposal_id)}`,
      "POST", body,
    );
  }

  async function answerJournalDraft(chat, draft, confirm, edits) {
    if (draft.busy || draft.done) return;
    const generation = userStateGeneration;
    draft.busy = true;
    draft.error = "";
    emit();
    try {
      const response = await answerProposal(chat, draft, confirm, edits, "journal_edits");
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        showAuth("Your session has ended. Please log in again.");
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
      chat.journalSeq += 1; // a list requested earlier is out of date
      if (confirm) {
        markLibraryStale(["journal"]);
        if (edits) Object.assign(draft, edits); // show the entry as saved, not as drafted
        draft.done = { create: "Saved to journal", edit: "Entry updated", delete: "Entry deleted" }[draft.action];
      } else {
        chat.journalDrafts = chat.journalDrafts.filter((item) => item.proposal_id !== draft.proposal_id);
      }
    } catch (error) {
      draft.error = error instanceof Error ? error.message : "The request failed.";
    } finally {
      draft.busy = false;
      emit();
    }
  }

  async function loadClearCards(conversationId) {
    const chat = chatState(conversationId);
    const seq = ++chat.clearSeq;
    const generation = userStateGeneration;
    try {
      const response = await api(`/api/conversations/${conversationId}/clear-cards`);
      if (generation !== userStateGeneration || seq !== chat.clearSeq || !response.ok) return;
      showClearCards(chat, response.data.cards);
      emit();
    } catch {
      // The cards come back with the next load.
    }
  }

  /** Delete all (confirm) or Keep (dismiss) on a delete-all card. */
  async function answerClearCard(chat, card, confirm) {
    if (card.busy || card.done) return;
    const generation = userStateGeneration;
    card.busy = true;
    card.error = "";
    emit();
    // A single delete's card is picked by its item id (its scope).
    const base = `/api/conversations/${chat.conversationId}/clear-cards/${card.action}`;
    const query = card.action.startsWith("delete_") ? `?scope=${encodeURIComponent(card.scope)}` : "";
    try {
      const response = confirm
        ? await api(`${base}/confirm${query}`, "POST")
        : await api(`${base}${query}`, "DELETE");
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        showAuth("Your session has ended. Please log in again.");
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
      chat.clearSeq += 1; // a list requested earlier is out of date
      if (confirm) markLibraryStale([SECTION_FOR_CLEAR_CARD[card.action]]);
      if (confirm) {
        card.deleted = response.data.deleted_count;
        card.done = true;
      } else {
        chat.clearCards = chat.clearCards.filter((item) => item !== card);
      }
    } catch (error) {
      card.error = error instanceof Error ? error.message : "The request failed.";
    } finally {
      card.busy = false;
      emit();
    }
  }

  async function answerTrackerDraft(chat, draft, confirm, edits) {
    if (draft.busy || draft.done) return;
    const generation = userStateGeneration;
    draft.busy = true;
    draft.error = "";
    emit();
    try {
      const response = await answerProposal(chat, draft, confirm, edits, "tracker_edits");
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        showAuth("Your session has ended. Please log in again.");
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
      chat.journalSeq += 1; // a list requested earlier is out of date
      if (confirm) {
        markLibraryStale(["trackers"]);
        if (edits) Object.assign(draft, edits); // show the record as saved, not as drafted
        draft.done = { create: "Saved", edit: "Record updated", delete: "Record deleted" }[draft.action];
      } else {
        chat.trackerDrafts = chat.trackerDrafts.filter((item) => item.proposal_id !== draft.proposal_id);
      }
    } catch (error) {
      draft.error = error instanceof Error ? error.message : "The request failed.";
    } finally {
      draft.busy = false;
      emit();
    }
  }

  async function answerBookDraft(chat, draft, confirm, edits) {
    if (draft.busy || draft.done) return;
    const generation = userStateGeneration;
    draft.busy = true;
    draft.error = "";
    emit();
    try {
      const response = await answerProposal(chat, draft, confirm, edits, "book_edits");
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        showAuth("Your session has ended. Please log in again.");
        return;
      }
      if (!response.ok) throw new Error(errorMessage(response.data));
      chat.journalSeq += 1; // a list requested earlier is out of date
      if (confirm) {
        markLibraryStale(["books"]);
        if (edits) Object.assign(draft, edits); // show the book as saved, not as drafted
        draft.done = { create: "Saved", edit: "Book updated", delete: "Book deleted" }[draft.action || "create"];
      } else {
        chat.bookDrafts = chat.bookDrafts.filter((item) => item.proposal_id !== draft.proposal_id);
      }
    } catch (error) {
      draft.error = error instanceof Error ? error.message : "The request failed.";
    } finally {
      draft.busy = false;
      emit();
    }
  }

  async function discardDraft(chat, draft) {
    if (draft.discarding) return;
    const generation = userStateGeneration;
    const conversationId = state.activeConversationId;
    draft.discarding = true;
    emit();
    try {
      const response = await api(
        `/api/conversations/${conversationId}/drafts/${draft.draft_id}`, "DELETE",
      );
      if (generation !== userStateGeneration) return;
      if (response.status === 401) {
        showAuth("Your session has ended. Please log in again.");
        return;
      }
      // 404: it is already gone, which is what was asked for.
      if (!response.ok && response.status !== 404) {
        throw new Error(errorMessage(response.data));
      }
      chat.drafts = chat.drafts.filter((item) => item.draft_id !== draft.draft_id);
    } catch (error) {
      const detail = error instanceof Error ? error.message : "The request failed.";
      setNotice(chat, `Could not discard the draft: ${detail}`, true);
    } finally {
      draft.discarding = false;
      emit();
    }
  }

  // ---------- Search ----------
  function clearSearchResults(status) {
    clearTimeout(searchTimer);
    conversationSearchSequence += 1;
    state.searchActive = false;
    state.searchResults = [];
    state.searchStatus = status;
    state.searchPending = false;
    state.searchFailed = false;
  }

  // Searches titles while the user types: once there are enough characters,
  // and only after a short pause so each keystroke does not send a request.
  function setSearchQuery(value) {
    state.searchQuery = value;
    const length = value.trim().length;
    if (!length) {
      clearSearchResults("");
    } else if (length < MIN_SEARCH_LENGTH) {
      clearSearchResults(`Type at least ${MIN_SEARCH_LENGTH} characters`);
    } else {
      clearTimeout(searchTimer);
      state.searchStatus = "Searching…";
      state.searchPending = true;
      state.searchFailed = false;
      searchTimer = setTimeout(() => void searchPastConversations({ remember: false }), SEARCH_DELAY_MS);
    }
    emit();
  }

  // Recent searches live only in this browser, per user. Storage may be
  // unavailable (private mode, blocked site data), so failures are ignored.
  function writeRecentSearches() {
    if (!state.username) return;
    try {
      localStorage.setItem(recentSearchesKey(state.username), JSON.stringify(state.recentSearches));
    } catch { /* storage unavailable */ }
  }

  function rememberSearch(query) {
    state.recentSearches = [query, ...state.recentSearches.filter((q) => q !== query)]
      .slice(0, MAX_RECENT_SEARCHES);
    writeRecentSearches();
  }

  function removeRecentSearch(query) {
    state.recentSearches = state.recentSearches.filter((q) => q !== query);
    writeRecentSearches();
    emit();
  }

  function openSearchResult(conversationId) {
    const query = state.searchQuery.trim();
    if (query) rememberSearch(query);
    selectConversation(conversationId);
  }

  function runRecentSearch(query) {
    state.searchQuery = query;
    return searchPastConversations();
  }

  function matchCount(count) {
    return `${count} matching ${count === 1 ? "chat" : "chats"}`;
  }

  // `remember` adds the query to recent searches: true for Enter, false
  // for a search started by typing (a click on a result remembers it then).
  async function searchPastConversations({ remember = true } = {}) {
    clearTimeout(searchTimer);
    const normalized = state.searchQuery.trim();
    if (normalized.length < MIN_SEARCH_LENGTH) {
      setSearchQuery(state.searchQuery);
      return;
    }

    const generation = userStateGeneration;
    const sequence = ++conversationSearchSequence;
    // Earlier results stay on screen (dimmed) until the new ones arrive.
    if (!state.searchActive || state.searchFailed) state.searchResults = [];
    state.searchActive = true;
    state.searchStatus = "Searching…";
    state.searchPending = true;
    state.searchFailed = false;
    if (remember) rememberSearch(normalized);
    emit();
    try {
      const result = await api("/api/conversations/search", "POST", {
        query: normalized,
        limit: 20,
      });
      if (generation !== userStateGeneration || sequence !== conversationSearchSequence) return;
      if (!result.ok) {
        if (result.status === 401) showAuth("Your session has ended. Please log in again.");
        else state.searchStatus = errorMessage(result.data);
        state.searchPending = false;
        state.searchFailed = true;
        emit();
        return;
      }
      state.searchResults = result.data.results || [];
      state.searchStatus = matchCount(state.searchResults.length);
      state.searchPending = false;
      emit();
    } catch {
      if (generation === userStateGeneration && sequence === conversationSearchSequence) {
        state.searchStatus = "Could not search past chats.";
        state.searchPending = false;
        state.searchFailed = true;
        emit();
      }
    }
  }

  function closeSidebarAndEmit() {
    closeSidebar();
    emit();
  }

  return {
    state,
    scroll,
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    getVersion: () => version,
    activeChat,
    actions: {
      checkSession,
      toggleAuthMode,
      submitAuth,
      logout,
      toggleTaskReminders,
      selectConversation,
      openAdmin,
      setUserBlocked,
      resetPassword,
      dismissReset,
      openPassword,
      closePassword,
      changePassword,
      startNewChat,
      deleteConversation,
      loadMoreConversations,
      loadConversations,
      setSearchQuery,
      searchPastConversations,
      runRecentSearch,
      openSearchResult,
      removeRecentSearch,
      openSidebar,
      closeSidebar: closeSidebarAndEmit,
      setInput,
      submitComposer,
      canSubmit,
      uploadAttachments,
      removePendingAttachment,
      stopActiveGeneration,
      useHint,
      startEdit,
      setEditDraft,
      cancelEdit,
      saveEdit,
      regenerate,
      undoSaved,
      undoChange,
      undoLastingChange,
      undoDone,
      undoBulkTask,
      undoBulkTasks,
      undoBulkUpdate,
      editSaved,
      saveSaved,
      discardDraft,
      answerJournalDraft,
      answerTrackerDraft,
      answerBookDraft,
      answerClearCard,
      answerConfirm,
      reloadConversation,
      openSection,
      closeNews,
      loadSection,
      chooseNewsSource,
      toggleLibraryItem,
      editLibraryItem,
      deleteLibraryItem,
      saveLibraryEdit,
      completeTask,
      reopenTask,
      deleteTask,
      ...documents.actions,
    },
    // Exposed for tests and shutdown.
    dispose() {
      sessionCheck += 1;
      clearTimeout(sessionTimer);
      clearTimeout(searchTimer);
      documents.stop();
      for (const [target, name] of resumeEvents) target.removeEventListener(name, resume);
      if (typeof window !== "undefined") {
        window.removeEventListener("focus", refreshOnFocus);
        window.removeEventListener("popstate", followAddress);
      }
      closeSocket();
    },
  };
}
