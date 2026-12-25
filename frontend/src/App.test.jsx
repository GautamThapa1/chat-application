// Frontend tests: render the REAL React app in jsdom with a fake server.
//
//   cd frontend && npm install && npm test
//
// The fake WebSocket lets a test play the server: it records what the page
// sends and lets the test push events (chunk, complete, ...) back.

import { act, cleanup, fireEvent, render } from "@testing-library/react";
import { afterEach, test, vi } from "vitest";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import App from "./App.jsx";
import { addedText } from "./components/library/TaskList.jsx";
import { SECTION_FOR_TOOL, attachmentUrl, createChatStore, describeChanges } from "./chatStore.js";
import { StoreContext } from "./StoreContext.js";
import { passageParts } from "./passageTable.js";
import { openPdf } from "./pdf.js";
import { waitingText } from "./waitingText.js";
import { pageLayout, shownPages } from "./components/PdfViewer.jsx";

vi.mock("./pdf.js", () => ({ openPdf: vi.fn() })); // jsdom cannot draw

const stores = [];
afterEach(() => {
  cleanup();
  for (const store of stores) store.dispose();
  stores.length = 0;
  try { localStorage.clear(); } catch { /* storage unavailable */ }
  window.history.replaceState(null, "", "/"); // the next test starts at the plain address
  delete navigator.serviceWorker;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.useRealTimers();
});

const tick = (ms = 5) => act(() => new Promise((resolve) => setTimeout(resolve, ms)));

/** A promise the test resolves by hand, to keep a fake request in flight. */
function deferred() {
  let release;
  const promise = new Promise((resolve) => { release = resolve; });
  return { promise, release };
}

const documentRow = (fields) => ({
  id: 1, title: "Lease.pdf", kind: "pdf", pages: 12, size_bytes: 240_300, status: "ready",
  chunks: 30, chunks_done: 30, embed_calls: 31, created_at: "2026-12-20 10:00:00", ...fields,
});

/**
 * Boot the page with a fake backend. `db` plays the database.
 * `holds` maps an API path (no query string), optionally prefixed by a method
 * ("POST /api/x"), to a promise: that request is not answered until it resolves.
 */
async function boot({ username = "Gautam", db, modules, signedOut = false, holds = {} } = {}) {
  const { App: AppComponent = App, createChatStore: makeStore = createChatStore, StoreContext: Context = StoreContext } = modules || {};
  const sockets = [];

  class FakeWebSocket {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSING = 2;
    static CLOSED = 3;
    constructor(url) {
      this.url = url;
      this.readyState = 0;
      this.sent = [];
      this.closed = false;
      sockets.push(this);
      setTimeout(() => {
        this.readyState = 1;
        this.onopen?.();
      }, 0);
    }
    send(data) { this.sent.push(JSON.parse(data)); }
    close() { this.closed = true; this.readyState = 3; act(() => { this.onclose?.(); }); }
    serverSend(event) { act(() => { this.onmessage?.({ data: JSON.stringify(event) }); }); }
    sentOfType(type) { return this.sent.filter((m) => m.type === type); }
  }
  vi.stubGlobal("WebSocket", FakeWebSocket);

  const now = new Date().toISOString();
  db ??= {
    conversations: [
      { conversation_id: 1, title: "Chat A", created_at: now, updated_at: now },
      { conversation_id: 2, title: "Chat B", created_at: now, updated_at: now },
    ],
    messages: {
      1: [
        { message_id: 11, conversation_id: 1, role: "user", content: "question A" },
        { message_id: 12, conversation_id: 1, role: "assistant", content: "answer A" },
      ],
      2: [
        { message_id: 21, conversation_id: 2, role: "user", content: "question B" },
        { message_id: 22, conversation_id: 2, role: "assistant", content: "answer B" },
      ],
    },
  };
  db.deletedMemoryIds ??= [];
  db.calls = [];

  const json = (data, status = 200) => Promise.resolve({
    ok: status < 400, status, json: () => Promise.resolve(data),
  });
  const respond = (path, options) => {
    const method = options.method || "GET";
    db.calls.push(`${method} ${path}`);
    (db.cacheModes ??= []).push(options.cache);
    if (path === "/api/me") {
      if (db.meFailures > 0) {
        db.meFailures -= 1;
        return json(null, 502);
      }
      return signedOut
        ? json({ detail: "Not logged in." }, 401)
        : json({ user_id: 1, username });
    }
    if (path === "/api/register" && method === "POST") {
      return db.registerReply ? json(...db.registerReply) : json({ user_id: 1 }, 201);
    }
    if (path === "/api/login" && method === "POST") {
      return db.loginReply ? json(...db.loginReply) : json({ user_id: 1 });
    }
    if (path === "/api/push/config") return json({ enabled: true, publicKey: "AAAA" });
    if (path === "/api/push/subscription") return json({ ok: true });
    if (path === "/api/logout" && method === "POST") {
      if (db.logoutError) return json({ detail: db.logoutError }, 503);
      return json({ ok: true });
    }
    if (path === "/api/ws-ticket" && method === "POST") {
      db.ticketsIssued = (db.ticketsIssued || 0) + 1;
      return json({ ticket: `t-${db.ticketsIssued}` });
    }
    if (path === "/api/conversations/search" && method === "POST") {
      if (db.failSearch) return json({ detail: "Search is down." }, 503);
      return json({ results: db.searchResults || [] });
    }
    if (path.startsWith("/api/conversations?")) {
      if (db.failList) return json({ detail: "Service temporarily unavailable." }, 503);
      return json({
        conversations: structuredClone(db.conversations.slice(0, db.pageSize)),
        pagination: { limit: 20, offset: 0, total_count: db.conversations.length },
      });
    }
    const match = path.match(/^\/api\/conversations\/(\d+)$/);
    if (match && method === "DELETE") {
      if (db.failDelete) return json({ detail: "Could not delete." }, 503);
      db.conversations = db.conversations.filter((c) => c.conversation_id !== Number(match[1]));
      return json({ ok: true });
    }
    if (match && method === "GET") {
      const id = Number(match[1]);
      if (db.missing?.includes(id)) return json({ detail: "Conversation not found." }, 404);
      if (db.failLoad) return json({ detail: "Service temporarily unavailable." }, 503);
      const loaded = json({
        drafts: structuredClone(db.drafts?.[id] || []),
        conversation: db.conversations.find((c) => c.conversation_id === id),
        // A real response is a fresh copy, never the "database" array itself.
        messages: structuredClone(db.messages[id] || []),
        ...(db.cardsIncluded ? {
          record_proposals: {
            journal: structuredClone(db.journalDrafts?.[id] || []),
            trackers: structuredClone(db.trackerDrafts?.[id] || []),
            books: structuredClone(db.bookDrafts?.[id] || []),
          },
          clear_cards: structuredClone(db.clearCards?.[id] || []),
        } : {}),
        ...(db.cardsUnread ? { record_proposals: null, clear_cards: null } : {}),
      });
      return db.holdLoad ? db.holdLoad.then(() => loaded) : loaded; // read now, answered later
    }
    if (path === "/api/conversations" && method === "POST") {
      const id = db.conversations.length + 1;
      const created = { conversation_id: id, title: "New chat", created_at: now, updated_at: now };
      db.conversations.unshift(created);
      db.messages[id] = [];
      return json({ conversation: created }, 201);
    }
    const draftMatch = path.match(/^\/api\/conversations\/(\d+)\/drafts\/(\d+)$/);
    if (draftMatch && method === "DELETE") {
      if (db.failDiscard) return json({ detail: "Could not discard." }, 503);
      const id = Number(draftMatch[1]);
      db.drafts[id] = db.drafts[id].filter((d) => d.draft_id !== Number(draftMatch[2]));
      return json({ ok: true });
    }
    const proposalList = path.match(/^\/api\/conversations\/(\d+)\/record-proposals$/);
    if (proposalList) {
      return json({
        journal: structuredClone(db.journalDrafts?.[proposalList[1]] || []),
        trackers: structuredClone(db.trackerDrafts?.[proposalList[1]] || []),
        books: structuredClone(db.bookDrafts?.[proposalList[1]] || []),
      });
    }
    const proposalOne = path.match(/^\/api\/conversations\/(\d+)\/record-proposals\/([\w-]+)$/);
    if (proposalOne && method === "POST") {
      const id = proposalOne[2];
      const isBook = (db.bookDrafts?.[proposalOne[1]] || []).some((d) => d.proposal_id === id);
      if (isBook) {
        if (db.bookError) return json({ detail: db.bookError }, 409);
        (db.bookSent ??= []).push({ id, body: options.body && JSON.parse(options.body) });
        db.bookDrafts = {};
        return json({ status: "saved", action: "create", record_id: 1 });
      }
      const isTracker = (db.trackerDrafts?.[proposalOne[1]] || []).some((d) => d.proposal_id === id);
      const error = isTracker ? db.trackerError : db.journalError;
      if (error) return json({ detail: error }, 409);
      const sent = isTracker ? (db.trackerSent ??= []) : (db.journalSent ??= []);
      sent.push({ id, body: options.body && JSON.parse(options.body) });
      if (isTracker) db.trackerDrafts = {};
      else db.journalDrafts = {};
      return json({ status: "saved", action: "create", record_id: 1 });
    }
    const bookOne = path.match(/^\/api\/books\/(\d+)(\?.*)?$/);
    if (bookOne && (method === "PUT" || method === "DELETE")) {
      const body = options.body && JSON.parse(options.body);
      (db.bookWrites ??= []).push({ method, id: Number(bookOne[1]), query: bookOne[2] || "", body });
      if (db.bookWriteError) return json(...db.bookWriteError);
      if (method === "DELETE") {
        db.books = db.books.filter((b) => b.id !== Number(bookOne[1]));
        return json({ deleted: Number(bookOne[1]) });
      }
      return json({ id: Number(bookOne[1]), ...body.fields, version: `${body.version}+1` });
    }
    if (path.startsWith("/api/news") && method === "GET") {
      const news = db.news;
      const wanted = new URL(path, "http://test").searchParams.get("source");
      const shown = news?.articles.filter((a) => !wanted || a.source === wanted);
      const names = [...new Set((news?.articles ?? []).map((a) => a.source).filter(Boolean))];
      return news
        ? json({ enabled: true, feed: news.feed ?? "fastapi/fastapi",
                 ...(news.feeds ? { feeds: news.feeds } : {}), articles: structuredClone(shown),
                 sources: names.map((name) => ({
                   name, count: news.articles.filter((a) => a.source === name).length })),
                 total: shown.length, indexed: news.indexed ?? 0, last_run: news.last_run ?? "" })
        : json({ enabled: false, feed: "", articles: [], total: 0, indexed: 0, last_run: "" });
    }
    if (path.startsWith("/api/books") && method === "GET") {
      return db.books
        ? json({ enabled: true, books: structuredClone(db.books), total: db.books.length })
        : json({ enabled: false, books: [], total: 0 });
    }
    const passage = path.match(/^\/api\/documents\/(\d+\/)passages\/(\d+)$/);
    if (passage) {
      const found = db.passages?.[passage[1] + passage[2]];
      return found ? json(found) : json({ detail: "Document not found." }, 404);
    }
    const docFile = path.match(/^\/api\/documents\/(\d+)\/file$/);
    if (docFile && method === "GET") {
      if (db.fileError) return json(...db.fileError);
      return { ok: true, status: 200, blob: async () => new Blob(["%PDF-"], { type: "application/pdf" }) };
    }
    if (docFile && method === "PUT") {
      if (db.documentError) return json(...db.documentError);
      const old = db.documents.find((d) => d.id === Number(docFile[1]));
      (db.replaced ??= []).push(options.body.get("file").name);
      if (old.status === "ready") old.replacement = { id: 50, status: "uploaded", chunks: 12, chunks_done: 0 };
      else Object.assign(old, { id: 50, status: "uploaded", chunks_done: 0 });
      return json(structuredClone(old));
    }
    const docs = path.match(/^\/api\/documents(?:\/(\d+)(\/retry)?)?(?:\?(.*))?$/);
    if (docs) {
      const [, id, retry, query] = docs;
      if (db.documentsExpired) return json({ detail: "Not logged in." }, 401);
      if (method === "GET") {
        if (db.documentsFail) return json(...db.documentsFail);
        if (!db.documents) return json({ enabled: false, documents: [], total: 0 });
        const asked = new URLSearchParams(query);
        const found = db.documents.filter((d) => d.title.toLowerCase().includes((asked.get("query") || "").toLowerCase()));
        const from = Number(asked.get("offset"));
        return json({ enabled: true, total: found.length,
          documents: structuredClone(found.slice(from, from + Number(asked.get("limit")))) });
      }
      if (db.documentError) return json(...db.documentError);
      if (method === "POST" && !id) {
        const file = options.body.get("file");
        const added = documentRow({ id: 900, title: file.name, status: "uploaded", chunks_done: 0 });
        db.documents.unshift(added);
        return json(structuredClone(added), 201);
      }
      const owner = db.documents.find((d) => d.replacement?.id === Number(id));
      if (owner) { // the waiting version of a document
        if (method === "DELETE") owner.replacement = null;
        else owner.replacement.status = "uploaded";
        return json(method === "DELETE" ? { deleted: Number(id) } : documentRow({ id: Number(id), status: "uploaded" }));
      }
      const doc = db.documents.find((d) => d.id === Number(id));
      if (method === "DELETE") {
        db.documents = db.documents.filter((d) => d !== doc);
        return json({ deleted: Number(id) });
      }
      if (retry) doc.status = "uploaded";
      else doc.title = JSON.parse(options.body).title;
      return json(structuredClone(doc));
    }
    const clearList = path.match(/^\/api\/conversations\/(\d+)\/clear-cards$/);
    if (clearList) {
      return json({ cards: structuredClone(db.clearCards?.[clearList[1]] || []) });
    }
    const clearOne = path.match(/^\/api\/conversations\/(\d+)\/clear-cards\/([a-z_]+)(\/confirm)?(?:\?scope=(\w*))?$/);
    if (clearOne) {
      if (db.clearError) return json({ detail: db.clearError }, 404);
      db.clearSent ??= [];
      db.clearSent.push({ method, chat: Number(clearOne[1]), action: clearOne[2], ...(clearOne[4] !== undefined ? { scope: clearOne[4] } : {}) });
      db.clearCards = {};
      return json(method === "POST" ? { action: clearOne[2], scope: "", deleted_count: 12 } : { ok: true });
    }
    const uploadMatch = path.match(/^\/api\/conversations\/(\d+)\/attachments$/);
    if (uploadMatch && method === "POST") {
      const file = options.body.get("file");
      db.uploads ??= [];
      db.uploads.push({ conversation: Number(uploadMatch[1]), uploadId: options.body.get("upload_id"), name: file.name });
      if (db.uploadError) return json({ detail: db.uploadError[1] }, db.uploadError[0]);
      db.nextAttachmentId = (db.nextAttachmentId || 100) + 1;
      return json({ id: db.nextAttachmentId, mime: file.type, filename: file.name, size_bytes: file.size, pages: file.type === "application/pdf" ? 3 : 0 }, 201);
    }
    const attachmentMatch = path.match(/^\/api\/attachments\/(\d+)$/);
    if (attachmentMatch && method === "DELETE") return json({ ok: true });
    const memoryMatch = path.match(/^\/api\/memories\/(\d+)$/);
    if (memoryMatch && method === "PUT" && !db.library) {
      if (db.sessionExpired) return json({ detail: "Not logged in." }, 401);
      if (db.editMemoryError) return json({ detail: db.editMemoryError }, 503);
      const body = JSON.parse(options.body);
      db.memoryEdits ??= [];
      db.memoryEdits.push({ id: Number(memoryMatch[1]), body });
      return json({ memory: { memory_id: Number(memoryMatch[1]), ...body, created_at: now } });
    }
    if (memoryMatch && method === "DELETE") {
      if (db.sessionExpired) return json({ detail: "Not logged in." }, 401);
      if (db.deleteMemoryError) return json({ detail: db.deleteMemoryError }, 503);
      db.deletedMemoryIds.push(Number(memoryMatch[1]));
      return json({ ok: true });
    }
    // ---------- The sidebar library ----------
    const lib = db.library;
    const libraryFail = (section) => lib?.fail?.[section];
    const listMatch = path.match(/^\/api\/(notes|memories|journal|trackers)\?limit=(\d+)&offset=(\d+)$/);
    if (lib && listMatch && method === "GET") {
      const [, section, limit, offset] = listMatch;
      if (libraryFail(section)) return json(...libraryFail(section));
      const key = { notes: "notes", memories: "memories", journal: "entries", trackers: "records" }[section];
      const all = lib[section === "trackers" ? "records" : section] || [];
      return json({
        [key]: structuredClone(all.slice(Number(offset), Number(offset) + Number(limit))),
        pagination: { limit: Number(limit), offset: Number(offset), total_count: lib.totals?.[section] ?? all.length },
        ...(section === "trackers" ? { month: lib.month || "2026-12", month_totals: structuredClone(lib.monthTotals || []) } : {}),
      });
    }
    if (lib && path === "/api/tasks" && method === "GET") {
      if (libraryFail("tasks")) return json(...libraryFail("tasks"));
      return json({ tasks: structuredClone(lib.tasks || []) });
    }
    const libraryOne = path.match(/^\/api\/(notes|memories|journal|trackers|tasks)\/(\d+)(\/complete|\/reopen)?(\?.*)?$/);
    if (lib && libraryOne) {
      const [, section, id, action, query] = libraryOne;
      lib.sent ??= [];
      lib.sent.push({ method, section, id: Number(id), complete: action === "/complete", reopen: action === "/reopen", query: query || "", body: options.body && JSON.parse(options.body) });
      if (lib.writeError) return json(...lib.writeError);
      if (method === "DELETE") {
        const [listKey, idKey] = { notes: ["notes", "note_id"], memories: ["memories", "memory_id"], journal: ["journal", "entry_id"], trackers: ["records", "record_id"], tasks: ["tasks", "task_id"] }[section];
        lib[listKey] = (lib[listKey] || []).filter((item) => item[idKey] !== Number(id));
      }
      if (method === "PUT" && section === "tasks") {
        const body = JSON.parse(options.body);
        const task = lib.tasks.find((t) => t.task_id === Number(id));
        const due = body.due_at_local === undefined ? task.due_at_utc
          : body.due_at_local && new Date(body.due_at_local).toISOString().replace(".000", "");
        return json({ task: { ...task, title: body.title, due_at_utc: due } });
      }
      if (method === "PUT" && (section === "notes" || section === "memories")) {
        const body = JSON.parse(options.body);
        const [key, idKey] = section === "notes" ? ["note", "note_id"] : ["memory", "memory_id"];
        return json({ [key]: { [idKey]: Number(id), ...body, created_at: "2026-12-09 10:00:00" } });
      }
      if (method === "PUT") {
        const body = JSON.parse(options.body);
        const idKey = section === "journal" ? "entry_id" : "record_id";
        return json({ [idKey]: Number(id), ...body.fields, version: `${body.version}+1` });
      }
      return json({ ok: true });
    }
    return json({ detail: "not found" }, 404);
  };
  vi.stubGlobal("fetch", (path, options = {}) => {
    const route = path.split("?")[0];
    const hold = holds[`${options.method || "GET"} ${route}`] ?? holds[route];
    return hold ? hold.then(() => respond(path, options)) : respond(path, options);
  });

  const store = makeStore();
  stores.push(store);
  render(
    <Context.Provider value={store}>
      <AppComponent />
    </Context.Provider>,
  );
  // With a held request the session check may not finish, so do not wait on it.
  if (Object.keys(holds).length) act(() => { void store.actions.checkSession(); });
  else await act(() => store.actions.checkSession());
  await tick(20);

  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const click = (element) => act(() => { element.click(); });
  const page = {
    window, db, sockets, store, $, $$, click,
    get socket() { return sockets[sockets.length - 1]; },
    threadText: () => $("#thread").textContent,
    /** Click the delete button of a chat and agree in the dialog. */
    async remove(title) {
      click(page.sidebarItem(title).querySelector(".conversation-delete"));
      click($(".dialog .confirm"));
      await tick(20);
    },
    sidebarItem: (title) => $$(".conversation-item").find((i) => i.textContent.includes(title)),
    async open(title) {
      click(page.sidebarItem(title).querySelector(".conversation-select"));
      await tick(20);
    },
    async send(text) {
      fireEvent.change($("#input"), { target: { value: text } });
      fireEvent.submit($("#form"));
      await tick(20);
    },
    buttons: (label) => $$("#thread .action").filter((b) => b.textContent.includes(label)),
  };
  return page;
}

test("each starter does what its label says", async () => {
  // Seen live: "Save note" sent "Remember that ...", which saves a memory.
  const page = await boot();
  const hints = page.$$(".prompt-hints button").map((b) => b.textContent.toLowerCase());
  const save = hints.find((h) => h.includes("save note"));
  assert.ok(save, "a Save note starter");
  assert.match(save, /note:/);
  assert.doesNotMatch(save, /remember/);
});

test("the starters are for anyone, and work for a new user", async () => {
  const page = await boot();
  const hints = page.$$(".prompt-hints button").map((b) => b.textContent);
  assert.equal(hints.length, 6);
  assert.doesNotMatch(hints.join(" "), /FastAPI|gRPC|task 1/i);
});

test("the page names its icon, so the browser does not ask for a missing favicon.ico", () => {
  // Seen live: every page load logged a 404 for /favicon.ico.
  const html = readFileSync(`${process.cwd()}/index.html`, "utf8");
  const href = html.match(/<link rel="icon"[^>]*href="\/([^"]+)"/)?.[1];
  assert.ok(href, "an icon link");
  assert.match(readFileSync(`${process.cwd()}/public/${href}`, "utf8"), /<svg/);
});

test("shows the signed-in user's real name", async () => {
  const page = await boot({ username: "Gautam" });
  assert.equal(page.$("#user-name").textContent, "Gautam");
  assert.equal(page.$("#user-avatar").textContent, "G");
  assert.match(page.threadText(), /Hello, Gautam/);
});

test("switching conversations does not close the socket or cancel anything", async () => {
  const page = await boot();
  await page.open("Chat A");
  await page.send("write a long story");

  const socket = page.socket;
  const sent = socket.sentOfType("message");
  assert.equal(sent.length, 1);
  assert.equal(sent[0].conversation_id, 1);

  await page.open("Chat B");

  assert.equal(page.sockets.length, 1, "no new socket was created");
  assert.equal(socket.closed, false, "the socket was not closed");
  assert.equal(socket.sentOfType("cancel").length, 0, "no cancel was sent");
});

const chatInAddress = () => new URLSearchParams(window.location.search).get("chat");

test("the address names the open chat, and New chat clears it", async () => {
  const page = await boot();
  await page.open("Chat B");
  assert.equal(chatInAddress(), "2");
  await page.open("Chat A");
  assert.equal(chatInAddress(), "1");

  await act(async () => { document.querySelector("#new-chat").click(); });
  assert.equal(chatInAddress(), null);
  assert.match(page.threadText(), /Hello, Gautam/);
});

test("a reload opens the chat the address names", async () => {
  window.history.replaceState(null, "", "/?chat=2");
  const page = await boot();
  await tick(20);
  assert.match(page.threadText(), /answer B/);
  assert.equal(chatInAddress(), "2");
});

test("Back and Forward move between the chats opened", async () => {
  const page = await boot();
  await page.open("Chat A");
  await page.open("Chat B");

  await act(async () => {
    window.history.back();
    await new Promise((resolve) => window.addEventListener("popstate", resolve, { once: true }));
  });
  await tick(20);
  assert.equal(chatInAddress(), "1");
  assert.match(page.threadText(), /answer A/);
  assert.doesNotMatch(page.threadText(), /answer B/);
});

test("the first message of a new chat puts the new chat in the address", async () => {
  const page = await boot();
  await page.send("hello");
  await tick(20);
  assert.equal(chatInAddress(), "3");
});

test("an address naming a missing chat falls back to a chat that exists", async () => {
  window.history.replaceState(null, "", "/?chat=99");
  const now = new Date().toISOString();
  const db = {
    conversations: [{ conversation_id: 1, title: "Chat A", created_at: now, updated_at: now }],
    messages: { 1: [{ message_id: 11, conversation_id: 1, role: "user", content: "question A" }] },
    missing: [99],
  };
  const page = await boot({ db });
  await tick(20);
  assert.notEqual(chatInAddress(), "99");
  assert.ok(!db.conversations.some((c) => c.conversation_id === 99));
  assert.doesNotMatch(page.threadText(), /Could not/);
});

test("a web answer says what it is waiting for until its text arrives", async () => {
  const page = await boot();
  await page.open("Chat A");
  await page.send("hello");
  const { request_id } = page.socket.sentOfType("message")[0];
  const status = (step, count = 0) => page.socket.serverSend(
    { type: "status", conversation_id: 1, request_id, step, count });
  assert.match(page.threadText(), /Reading your message…/);
  for (const [step, count, words] of [
    ["searching", 0, /Searching the web…/], ["reading", 4, /Reading 4 pages…/],
    ["reading", 1, /Reading 1 page…/], ["writing", 0, /Writing the answer…/],
    ["checking", 0, /Checking the facts…/], ["dancing", 0, /Thinking…/]]) {
    status(step, count);
    assert.match(page.threadText(), words);
  }
  assert.doesNotMatch(page.threadText(), /dancing/);
  page.socket.serverSend({ type: "status", conversation_id: 1, request_id: "other", step: "reading", count: 9 });
  assert.doesNotMatch(page.threadText(), /Reading/);
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "Here it is", offset: 0 });
  assert.match(page.threadText(), /Here it is/);
  assert.doesNotMatch(page.threadText(), /Thinking…/);
});

test("every feature says what it is doing until the reply's text arrives", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page, "note this down");
  for (const [step, count, words] of [
    ["notes", 0, /Opening your notes…/], ["save_note", 0, /Saving your note…/],
    ["save_memory", 0, /Remembering that…/], ["create_task", 0, /Adding your task…/],
    ["reading_entries", 1, /Reading 1 journal entry…/], ["reading_entries", 12, /Reading 12 journal entries…/],
    ["delete_note", 0, /Preparing to delete…/], ["weather", 0, /Checking the weather…/],
    ["checking_memories", 0, /Checking your memories…/], ["constructor", 0, /Thinking…/]]) {
    page.socket.serverSend({ type: "status", conversation_id: 1, request_id, step, count });
    assert.match(page.threadText(), words);
  }
});

test("a change's card shows together with the reply's first words, not before", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page, "rename my groceries note");
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  page.socket.serverSend(updateEvent(request_id, "create_task", TASK_ADDED, 1));
  assert.match(page.threadText(), /Writing the reply…/);
  assert.equal(page.$$(".pending-card").length, 0, "no card beside the waiting line");
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "Renamed it", offset: 0 });
  assert.match(page.threadText(), /Renamed it/);
  assert.equal(page.$$(".pending-card").length, 2);
});

test("the bulk task card waits for the reply's first words too", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page, "add these tasks");
  page.socket.serverSend(updateEvent(request_id, "create_tasks", {
    status: "📌 Tasks added", added: [{ position: 1, task_id: 5, title: "Buy milk" }], failed: [], repeated: [] }));
  assert.equal(page.$$(".task-summary").length, 0);
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "Added", offset: 0 });
  assert.ok(page.$(".task-summary"));
});

test("once its card shows, a saved item is no longer said to be saving", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page, "remember I like tea");
  const status = (step) => page.socket.serverSend(
    { type: "status", conversation_id: 1, request_id, step, count: 0 });
  status("save_memory");
  page.socket.serverSend(memoryEvent(request_id));
  assert.match(page.threadText(), /Writing the reply…/);
  assert.doesNotMatch(page.threadText(), /Remembering that…/);
  status("search_notes"); // another tool of the same reply
  assert.match(page.threadText(), /Searching your notes…/);
});

test("a chat's new name shows in the left bar and above the chat", async () => {
  const page = await boot();
  await page.open("Chat A");
  await tick(20);
  const names = () => page.$$(".conversation-title").map((n) => n.textContent);
  page.socket.serverSend({ type: "title", conversation_id: 1, title: "Budget plan" });
  assert.deepEqual(names(), ["Budget plan", "Chat B"]);
  assert.match(page.$("#chat-title").textContent, /Budget plan/);
  page.socket.serverSend({ type: "title", conversation_id: 2, title: "Trip" });
  assert.deepEqual(names(), ["Budget plan", "Trip"]);
  page.socket.serverSend({ type: "title", conversation_id: 99, title: "Unknown" });
  assert.deepEqual(names(), ["Budget plan", "Trip"]);
});

test("a chat loaded while it is being named keeps the new name", async () => {
  const page = await boot();
  await page.open("Chat A");
  await tick(20);
  let release;
  page.db.holdLoad = new Promise((resolve) => { release = resolve; });
  await act(async () => { window.dispatchEvent(new Event("pageshow")); });
  page.socket.serverSend({ type: "title", conversation_id: 1, title: "Budget plan" });
  await act(async () => { release(); });
  await tick(20);
  assert.equal(page.$(".conversation-title").textContent, "Budget plan");
});

test("a message with a file says it is looking at the file", () => {
  assert.equal(waitingText({ attachments: [{ id: 1 }] }), "Looking at your file…");
  assert.equal(waitingText({ attachments: [{ id: 1 }, { id: 2 }] }), "Looking at your files…");
  assert.equal(waitingText({ attachments: [] }), "Reading your message…");
});

test("a reply found running after a reload does not claim to be reading the message", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.socket.serverSend({ type: "active", failed: [], generations: [
    { conversation_id: 1, request_id: "r1", mode: "message", prompt: "hi", content: "" }] });
  await tick(20);
  assert.match(page.threadText(), /Thinking…/);
});

test("a reply keeps streaming into its own conversation while another is open", async () => {
  const page = await boot();
  await page.open("Chat A");
  await page.send("hello");
  const { request_id } = page.socket.sentOfType("message")[0];

  await page.open("Chat B");
  page.socket.serverSend({ type: "start", conversation_id: 1, request_id });
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "Hel", offset: 0 });
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "lo", offset: 3 });

  // Chat B shows only its own messages, and Chat A is marked as generating.
  assert.match(page.threadText(), /question B/);
  assert.doesNotMatch(page.threadText(), /Hello/);
  assert.ok(page.sidebarItem("Chat A").querySelector(".spinner"));
  assert.ok(!page.sidebarItem("Chat B").querySelector(".spinner"));

  // Coming back shows the live text and the pending question.
  await page.open("Chat A");
  assert.match(page.threadText(), /hello/);
  assert.match(page.threadText(), /Hello/);
  assert.ok(page.$("#send").classList.contains("stop"), "Stop button for the generating chat");
});

test("a reply finished in the background is shown, saved once, with working buttons", async () => {
  const page = await boot();
  await page.open("Chat A");
  await page.send("hello");
  const { request_id } = page.socket.sentOfType("message")[0];
  await page.open("Chat B");

  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "Hi there", offset: 0 });
  // The server saves to the database first, then announces "complete".
  page.db.messages[1].push(
    { message_id: 13, conversation_id: 1, role: "user", content: "hello" },
    { message_id: 14, conversation_id: 1, role: "assistant", content: "Hi there" },
  );
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);

  assert.ok(!page.sidebarItem("Chat A").querySelector(".spinner"), "spinner is gone");

  await page.open("Chat A");
  const assistantBubbles = page.$$(".message.assistant .bubble").map((b) => b.textContent);
  assert.deepEqual(assistantBubbles, ["answer A", "Hi there"], "no duplicated reply");
  assert.ok(page.buttons("Edit").every((b) => !b.disabled), "Edit works");
  assert.ok(page.buttons("Regenerate").every((b) => !b.disabled), "Regenerate works");
});

test("starting a new chat keeps every other conversation's messages", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.click(page.$("#new-chat"));
  await tick();
  assert.match(page.threadText(), /Hello, Gautam/, "blank new chat screen");

  await page.open("Chat A");
  assert.match(page.threadText(), /question A/);
  assert.match(page.threadText(), /answer A/);
});

test("the first message in a blank chat creates a conversation and sends to it", async () => {
  const page = await boot();
  page.click(page.$("#new-chat"));
  await page.send("brand new topic");

  const sent = page.socket.sentOfType("message");
  assert.equal(sent.length, 1);
  assert.equal(sent[0].conversation_id, 3, "sent to the freshly created conversation");
  assert.ok(page.$$(".conversation-item").some((i) => i.textContent.includes("brand new topic")),
    "sidebar title comes from the first message");
});

test("stale and duplicate events are ignored", async () => {
  const page = await boot();
  await page.open("Chat A");
  await page.send("hello");
  const { request_id } = page.socket.sentOfType("message")[0];

  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "Hi", offset: 0 });
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "Hi", offset: 0 }); // duplicate
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id: "old-request", content: "STALE", offset: 0 });
  page.socket.serverSend({
    type: "tool_result",
    conversation_id: 1,
    request_id: "old-request",
    index: 0,
    tool: "create_task",
    result: { status: "STALE" },
  });

  const streaming = page.$$(".message.assistant .bubble").pop().textContent;
  assert.equal(streaming, "Hi");
  assert.ok(!page.$(".tool-results"));
});

test("internal search results stay hidden while the assistant reply remains visible", async () => {
  const page = await boot();
  await page.open("Chat A");
  await page.send("how do I prefer answers?");
  const { request_id } = page.socket.sentOfType("message")[0];

  page.socket.serverSend({
    type: "tool_result",
    conversation_id: 1,
    request_id,
    index: 0,
    tool: "search_notes",
    result: {
      notes: [{
        title: "Memory: Answer style",
        content: "The user prefers concise answers.",
      }],
    },
  });
  assert.ok(!page.$(".tool-results"));
  assert.doesNotMatch(page.threadText(), /Memory: Answer style|prefers concise answers/);

  page.socket.serverSend({
    type: "chunk",
    conversation_id: 1,
    request_id,
    content: "I'll keep my replies concise.",
    offset: 0,
  });
  assert.match(page.threadText(), /I'll keep my replies concise/);

  page.db.messages[1].push(
    { message_id: 13, conversation_id: 1, role: "user", content: "how do I prefer answers?" },
    { message_id: 14, conversation_id: 1, role: "assistant", content: "I'll keep my replies concise." },
  );
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);

  assert.ok(!page.$(".tool-results"));
  assert.equal(page.$$(".message.assistant .bubble").at(-1).textContent, "I'll keep my replies concise.");
});

test("saved memories show an undo action and remove the memory", async () => {
  const page = await boot();
  const request_id = await sendWithReply(page, "I prefer concise answers");

  page.socket.serverSend({
    type: "tool_result",
    conversation_id: 1,
    request_id,
    index: 0,
    tool: "save_memory",
    result: {
      memory_id: 42,
      title: "Answer style",
      content: "The user prefers concise answers.",
      status: "🧠 Memory saved",
    },
  });

  assert.match(page.$(".memory-card .pending-label").textContent, /Memory saved/);
  assert.equal(page.$(".memory-card .pending-title").textContent, "Answer style");
  assert.match(page.$(".memory-card .pending-text").textContent, /prefers concise answers/);
  page.click(memoryButton(page, "Undo"));
  await tick(20);

  assert.deepEqual(page.db.deletedMemoryIds, [42]);
  assert.match(page.$(".memory-card .pending-label").textContent, /Memory removed/);
  assert.ok(page.$(".memory-card.is-done"));
  assert.equal(page.$$(".memory-card button").length, 0);
});

test("memory undo errors are shown and can be retried", async () => {
  const page = await boot();
  page.db.deleteMemoryError = "Service temporarily unavailable.";
  const request_id = await sendWithReply(page, "I prefer concise answers");
  page.socket.serverSend({
    type: "tool_result",
    conversation_id: 1,
    request_id,
    index: 0,
    tool: "save_memory",
    result: {
      memory_id: 42,
      title: "Answer style",
      content: "Concise answers.",
      status: "🧠 Memory saved",
    },
  });

  page.click(memoryButton(page, "Undo"));
  await tick(20);

  assert.match(page.threadText(), /Could not undo memory/);
  assert.ok(memoryButton(page, "Undo"), "the undo action remains retryable");

  page.db.deleteMemoryError = null;
  page.click(memoryButton(page, "Undo"));
  await tick(20);

  assert.deepEqual(page.db.deletedMemoryIds, [42]);
  assert.doesNotMatch(page.threadText(), /Could not undo memory/);
  assert.match(page.threadText(), /Memory removed/);
});

test("internal tool results stay hidden if the assistant response is cancelled or errors", async () => {
  const page = await boot();
  await page.open("Chat A");

  await page.send("move my task");
  let { request_id } = page.socket.sentOfType("message").at(-1);
  page.socket.serverSend({
    type: "tool_result",
    conversation_id: 1,
    request_id,
    index: 0,
    tool: "update_task",
    result: { task_id: 7, status: "📅 Task deadline updated" },
  });
  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id });
  await tick(20);
  assert.ok(!page.$(".tool-results"));
  // No raw result; only the notice says what changed before Stop.
  assert.doesNotMatch(page.threadText(), /task_id/);
  assert.match(page.$(".notice").textContent, /Stopped\..*Done before stopping: 📅 Task deadline updated\./);

  await page.send("move it again");
  request_id = page.socket.sentOfType("message").at(-1).request_id;
  page.socket.serverSend({
    type: "tool_result",
    conversation_id: 1,
    request_id,
    index: 0,
    tool: "update_task",
    result: { task_id: 8, status: "📅 Task deadline updated" },
  });
  page.socket.serverSend({
    type: "error",
    conversation_id: 1,
    request_id,
    error: "Tool follow-up failed",
  });
  await tick(20);
  assert.ok(!page.$(".tool-results"));
  assert.doesNotMatch(page.threadText(), /task_id/);
  assert.match(page.$(".notice.error").textContent, /Tool follow-up failed/);
});

test("Edit and Regenerate are on every saved message immediately, no hover needed", async () => {
  const page = await boot();
  await page.open("Chat A");
  assert.equal(page.buttons("Edit").length, 1);
  assert.equal(page.buttons("Regenerate").length, 1);
  assert.equal(page.buttons("Edit")[0].disabled, false);
  assert.equal(page.buttons("Regenerate")[0].disabled, false);

  // During a reply they are present but disabled, never missing.
  await page.send("another");
  assert.ok(page.buttons("Edit").length >= 2);
  assert.ok(page.buttons("Edit").every((b) => b.disabled));
  assert.ok(page.buttons("Regenerate").every((b) => b.disabled));
});

test("Edit and Regenerate send the right request", async () => {
  const page = await boot();
  await page.open("Chat A");

  page.click(page.buttons("Regenerate")[0]);
  await tick();
  const regenerate = page.socket.sentOfType("message").pop();
  assert.equal(regenerate.mode, "regenerate");
  assert.equal(regenerate.assistant_message_id, 12);
  assert.equal(regenerate.conversation_id, 1);
});

test("a failed regeneration says the previous answer was kept", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.click(page.buttons("Regenerate")[0]);
  await tick();
  const { request_id } = page.socket.sentOfType("message").pop();
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "Half", offset: 0 });
  page.socket.serverSend({
    type: "error", conversation_id: 1, request_id, error: "Something went wrong. Please try again.",
  });
  await tick(20);

  assert.equal(
    page.$(".notice.error").textContent,
    "Something went wrong. Please try again. The previous answer was kept.",
  );
  assert.match(page.threadText(), /answer A/);
  assert.doesNotMatch(page.threadText(), /Half/);
});

function missedFailure(extra = {}) {
  return {
    conversation_id: 1, request_id: "missed-1", mode: "regenerate", prompt: "",
    message_id: null, assistant_message_id: 12,
    error: "Something went wrong. Please try again.", tool_results: [], ...extra,
  };
}

test("a regeneration that failed while the page was closed shows its error on load", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.socket.serverSend({ type: "active", generations: [], failed: [missedFailure()] });
  await tick(20);

  assert.match(page.$(".notice.error").textContent, /The previous answer was kept\./);
  assert.deepEqual(page.socket.sentOfType("seen_failure"), [{ type: "seen_failure", request_id: "missed-1" }]);
});

test("a missed failed message puts its text back in the input", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.socket.serverSend({
    type: "active", generations: [],
    failed: [missedFailure({ mode: "message", prompt: "lost words", assistant_message_id: null })],
  });
  await tick(20);

  assert.equal(page.$("#input").value, "lost words");
  assert.equal(page.socket.sentOfType("seen_failure").length, 1);
});

test("a live error also sends seen_failure, and a repeat in a sync shows no second notice", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.click(page.buttons("Regenerate")[0]);
  await tick();
  const { request_id } = page.socket.sentOfType("message").pop();
  page.socket.serverSend({ type: "error", conversation_id: 1, request_id, error: "Boom." });
  await tick(20);
  assert.deepEqual(page.socket.sentOfType("seen_failure"), [{ type: "seen_failure", request_id }]);

  page.socket.serverSend({
    type: "active", generations: [], failed: [missedFailure({ request_id, error: "Second copy." })],
  });
  await tick(20);
  assert.equal(page.socket.sentOfType("seen_failure").length, 2, "acknowledged again");
  assert.doesNotMatch(page.$(".notice").textContent, /Second copy/);
});

test("a failure missed while the page was open shows its own error once and is acknowledged", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page, "lost words");
  await reconnect(page);
  page.socket.serverSend({
    type: "active", generations: [],
    failed: [missedFailure({
      request_id, mode: "message", prompt: "lost words", assistant_message_id: null,
      error: "The assistant is busy right now.",
    })],
  });
  await tick(40);

  assert.match(page.$(".notice.error").textContent, /The assistant is busy right now\./);
  assert.deepEqual(page.socket.sentOfType("seen_failure"), [{ type: "seen_failure", request_id }]);
  assert.equal(page.$("#input").value, "lost words");

  // A later sync that still carries the record shows nothing new.
  await reconnect(page);
  page.socket.serverSend({
    type: "active", generations: [],
    failed: [missedFailure({ request_id, mode: "message", prompt: "lost words", error: "Again." })],
  });
  await tick(40);
  assert.equal(page.$("#input").value, "lost words", "the text comes back once");
  assert.doesNotMatch(page.$(".notice").textContent, /Again/);
});

test("a missed failure of another request is acknowledged but not shown over a running reply", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.socket.serverSend({
    type: "active",
    generations: [{
      conversation_id: 1, request_id: "running-2", mode: "message", prompt: "again",
      assistant_message_id: null, content: "", tool_results: [],
    }],
    failed: [missedFailure()],
  });
  await tick(20);

  assert.doesNotMatch(page.$(".notice")?.textContent || "", /previous answer was kept/);
  assert.deepEqual(page.socket.sentOfType("seen_failure"), [{ type: "seen_failure", request_id: "missed-1" }]);
});

test("inline edit sends the edited text for the right message", async () => {
  const page = await boot();
  await page.open("Chat A");

  page.click(page.buttons("Edit")[0]);
  await tick();
  const textarea = page.$(".edit-box textarea");
  fireEvent.change(textarea, { target: { value: "question A, reworded" } });
  page.click(page.$(".edit-box .button.primary"));
  await tick();

  const edit = page.socket.sentOfType("message").pop();
  assert.equal(edit.mode, "edit");
  assert.equal(edit.message_id, 11);
  assert.equal(edit.content, "question A, reworded");
});

test("after a reconnect the page re-syncs a reply that kept running", async () => {
  const page = await boot();
  await page.open("Chat A");
  await page.send("hello");
  const { request_id } = page.socket.sentOfType("message")[0];

  // The connection drops while the server keeps generating.
  page.socket.close();
  await tick(20);
  // Wait for the reconnect timer (>= 0.5s with backoff).
  for (let i = 0; i < 40 && page.sockets.length < 2; i++) await tick(50);
  assert.equal(page.sockets.length, 2, "reconnected");
  await tick(20);

  const fresh = page.socket;
  assert.equal(fresh.sentOfType("sync").length, 1, "asked the server what is running");
  fresh.serverSend({
    type: "active",
    generations: [{
      conversation_id: 1, request_id, mode: "message", prompt: "hello",
      assistant_message_id: null, content: "Partial so far",
      tool_results: [{
        tool: "update_task",
        result: { task_id: 7, status: "📅 Task deadline updated" },
      }],
    }],
  });
  assert.match(page.threadText(), /Partial so far/);
  assert.ok(!page.$(".tool-results"));
  assert.doesNotMatch(page.threadText(), /deadline updated/);
  assert.ok(page.sidebarItem("Chat A").querySelector(".spinner"));
});


test("title search highlights the match and opens the selected chat", async () => {
  const page = await boot();
  page.db.searchResults = [
    { conversation_id: 2, title: "Chat B", excerpt: "", updated_at: new Date().toISOString(), score: 0 },
  ];

  fireEvent.change(page.$("#conversation-search"), { target: { value: "hat b" } });
  fireEvent.submit(page.$("#conversation-search-form"));
  await tick(20);

  assert.equal(page.$$(".conversation-search-result").length, 1);
  assert.deepEqual(page.$$(".conversation-search-result mark").map((m) => m.textContent), ["hat B"]);
  assert.equal(page.$(".conversation-search-result").textContent, "Chat B");
  assert.equal(page.$("#conversation-search-status").textContent, "1 matching chat");

  page.click(page.$(".conversation-search-result"));
  await tick(20);
  assert.match(page.threadText(), /question B/);
  assert.equal(page.$$(".conversation-search-result").length, 0);
});

test("recent searches keep the newest 5, rerun on click, and can be removed", async () => {
  const page = await boot();
  const search = async (query) => {
    fireEvent.change(page.$("#conversation-search"), { target: { value: query } });
    fireEvent.submit(page.$("#conversation-search-form"));
    await tick(20);
  };
  const recent = () => page.$$(".recent-search-run").map((b) => b.textContent);

  assert.equal(page.$("#conversation-search").getAttribute("autocomplete"), "off");
  for (const q of ["alpha", "bravo", "three", "delta", "five!", "sixth", "three"]) await search(q);
  fireEvent.change(page.$("#conversation-search"), { target: { value: "" } });
  await tick();
  assert.deepEqual(recent(), ["three", "sixth", "five!", "delta", "bravo"]);

  page.click(page.$('[aria-label="Remove recent search sixth"]'));
  await tick();
  assert.deepEqual(recent(), ["three", "five!", "delta", "bravo"]);

  page.click(page.$$(".recent-search-run")[1]);
  await tick(20);
  assert.equal(page.$("#conversation-search").value, "five!");
  assert.equal(page.$("#conversation-search-status").textContent, "0 matching chats");
  assert.equal(page.$$(".recent-search-run").length, 0); // hidden while results show

  // Kept per user across reloads.
  stores.splice(0).forEach((s) => s.dispose());
  cleanup();
  const again = await boot();
  assert.deepEqual(again.$$(".recent-search-run").map((b) => b.textContent), ["five!", "three", "delta", "bravo"]);
  stores.splice(0).forEach((s) => s.dispose());
  cleanup();
  const other = await boot({ username: "Someone" });
  assert.equal(other.$$(".recent-search-run").length, 0);
});

test("search runs while typing once 4 characters are entered", async () => {
  const page = await boot();
  const searches = () => page.db.calls.filter((c) => c === "POST /api/conversations/search").length;
  const type = (value) => fireEvent.change(page.$("#conversation-search"), { target: { value } });
  page.db.searchResults = [{ conversation_id: 1, title: "Garden plans", excerpt: "", updated_at: "" }];

  type("gar");
  await tick(400);
  assert.equal(searches(), 0);
  assert.equal(page.$("#conversation-search-status").textContent, "Type at least 4 characters");

  type("gard");
  type("garde");
  type("garden");
  assert.equal(page.$("#conversation-search-status").textContent, "Searching…");
  await tick(400);
  assert.equal(searches(), 1);
  assert.equal(page.$("#conversation-search-status").textContent, "1 matching chat");
  assert.equal(page.$(".conversation-search-result mark").textContent, "Garden");

  // Typed-only searches are not remembered.
  type("");
  await tick();
  assert.equal(page.$$(".recent-search-run").length, 0);
  assert.equal(page.$("#conversation-search-status").textContent, "");
});

test("clicking a result remembers the typed search", async () => {
  const page = await boot();
  page.db.searchResults = [{ conversation_id: 2, title: "Chat B", excerpt: "", updated_at: "" }];
  fireEvent.change(page.$("#conversation-search"), { target: { value: "chat" } });
  await tick(400);
  page.click(page.$(".conversation-search-result"));
  await tick(20);
  assert.deepEqual(page.$$(".recent-search-run").map((b) => b.textContent), ["chat"]);
});

test("with VITE_WS_URL the socket connects to that host with a fresh single-use ticket", async () => {
  vi.stubEnv("VITE_WS_URL", "wss://api.example.onrender.com/ws");
  vi.resetModules();
  const modules = {
    App: (await import("./App.jsx")).default,
    createChatStore: (await import("./chatStore.js")).createChatStore,
    StoreContext: (await import("./StoreContext.js")).StoreContext,
  };
  try {
    const page = await boot({ modules });
    assert.equal(page.socket.url, "wss://api.example.onrender.com/ws?ticket=t-1");

    page.socket.close(); // server dropped us: reconnect must use a NEW ticket
    await tick(1500);
    assert.equal(page.socket.url, "wss://api.example.onrender.com/ws?ticket=t-2");
  } finally {
    vi.unstubAllEnvs();
    vi.resetModules();
  }
});

async function logIn(page) {
  fireEvent.change(page.$("#auth-username"), { target: { value: "Gautam" } });
  fireEvent.change(page.$("#auth-password"), { target: { value: "password123" } });
  fireEvent.submit(page.$("#auth-form"));
  await tick(20);
}

test("a loading screen is shown while the session is being checked", async () => {
  const me = deferred();
  const page = await boot({ holds: { "/api/me": me.promise } });

  assert.match(document.body.textContent, /Loading…/);

  me.release();
  await tick(20);
  assert.ok(page.$("#chat"));
  assert.doesNotMatch(document.body.textContent, /Loading…/);
});

test("logging in shows progress and locks the form until the server answers", async () => {
  const login = deferred();
  const page = await boot({ signedOut: true, holds: { "/api/login": login.promise } });
  await logIn(page);

  assert.match(page.$("#auth-submit").textContent, /Logging in…/);
  assert.ok(page.$("#auth-submit .spinner"));
  assert.equal(page.$("#auth-submit").disabled, true);
  assert.equal(page.$("#auth-switch").disabled, true);
  assert.equal(page.$("#auth-username").readOnly, true);
  assert.equal(page.$("#auth-password").readOnly, true);

  login.release();
  await tick(20);
  assert.ok(page.$("#chat"));
  assert.equal(page.$("#user-name").textContent, "Gautam");
});

test("registering shows its own progress label", async () => {
  const register = deferred();
  const page = await boot({ signedOut: true, holds: { "/api/register": register.promise } });
  page.click(page.$("#auth-switch"));
  await logIn(page);

  assert.match(page.$("#auth-submit").textContent, /Creating account…/);
});

test("chats and the socket do not wait for task reminder setup", async () => {
  const timezone = deferred();
  const page = await boot({ holds: { "/api/timezone": timezone.promise } });

  assert.ok(page.sidebarItem("Chat A"), "conversations are listed");
  assert.equal(page.sockets.length, 1, "socket connected");
  assert.equal(page.$("#connection").textContent, "Connected");
});

test("the sidebar says chats are loading instead of claiming there are none", async () => {
  const list = deferred();
  const page = await boot({ holds: { "/api/conversations": list.promise } });

  assert.match(page.$("#conversations").textContent, /Loading chats…/);
  assert.doesNotMatch(page.$("#conversations").textContent, /No chats yet/);

  list.release();
  await tick(20);
  assert.ok(page.sidebarItem("Chat A"));
  assert.doesNotMatch(page.$("#conversations").textContent, /Loading chats…/);
});

test("logging out shows progress, then the login screen", async () => {
  const logout = deferred();
  const page = await boot({ holds: { "/api/logout": logout.promise } });
  page.click(page.$("#logout"));
  await tick(20);

  assert.match(document.body.textContent, /Signing out…/);
  assert.ok(!page.$("#chat"), "no emptied chat screen while waiting");
  assert.ok(!page.$("#auth"), "cannot log in again before logout ends");

  logout.release();
  await tick(20);
  assert.ok(page.$("#auth-form"));
  assert.equal(page.$("#auth-error").textContent, "");
});

test("a failed logout is reported on the login screen", async () => {
  const page = await boot();
  page.db.logoutError = "Service temporarily unavailable.";
  page.click(page.$("#logout"));
  await tick(20);

  assert.match(page.$("#auth-error").textContent, /Could not end the server session/);
});

/** Send a message in Chat A and return its request id. */
async function sendInChatA(page, text = "hello") {
  await page.open("Chat A");
  await page.send(text);
  return page.socket.sentOfType("message").at(-1).request_id;
}

/** The same with the reply's first words: a change's card comes with them. */
async function sendWithReply(page, text) {
  const request_id = await sendInChatA(page, text);
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "On it.", offset: 0 });
  return request_id;
}

/** Drop the connection and wait until the page has opened a new socket. */
async function reconnect(page) {
  const before = page.sockets.length;
  page.socket.close();
  for (let i = 0; i < 80 && page.sockets.length === before; i++) await tick(50);
  await tick(20);
}

const memoryEvent = (request_id) => ({
  type: "tool_result", conversation_id: 1, request_id, index: 0, tool: "save_memory",
  result: { memory_id: 42, title: "Answer style", content: "Concise.", status: "🧠 Memory saved" },
});

const memoryButton = (page, label) => page.$$(".memory-card button").find((b) => b.textContent === label);

test("a saved memory can be edited on its card", async () => {
  const page = await boot();
  const request_id = await sendWithReply(page);
  page.socket.serverSend(memoryEvent(request_id));

  page.click(memoryButton(page, "Edit"));
  assert.equal(page.$(".memory-card input[name=title]").value, "Answer style");
  fireEvent.change(page.$(".memory-card textarea[name=content]"), { target: { value: "Short answers, please." } });
  page.click(memoryButton(page, "Save changes"));
  await tick(20);

  assert.deepEqual(page.db.memoryEdits, [{ id: 42, body: { title: "Answer style", content: "Short answers, please." } }]);
  assert.equal(page.$(".memory-card input[name=title]"), null, "the editor closes");
  assert.equal(page.$(".memory-card .pending-text").textContent, "Short answers, please.");
  assert.ok(memoryButton(page, "Undo"), "an edited memory can still be undone");
});

test("a failed memory edit keeps the editor and says why", async () => {
  const page = await boot();
  page.db.editMemoryError = "Service temporarily unavailable.";
  const request_id = await sendWithReply(page);
  page.socket.serverSend(memoryEvent(request_id));

  page.click(memoryButton(page, "Edit"));
  fireEvent.change(page.$(".memory-card input[name=title]"), { target: { value: "Style" } });
  page.click(memoryButton(page, "Save changes"));
  await tick(20);

  assert.match(page.$(".memory-card .pending-error").textContent, /temporarily unavailable/);
  assert.equal(page.$(".memory-card input[name=title]").value, "Style");

  page.click(memoryButton(page, "Cancel"));
  assert.equal(page.$(".memory-card .pending-title").textContent, "Answer style");
  assert.equal(page.$(".memory-card .pending-error"), null);
});

test("a blank memory edit is not sent", async () => {
  const page = await boot();
  const request_id = await sendWithReply(page);
  page.socket.serverSend(memoryEvent(request_id));

  page.click(memoryButton(page, "Edit"));
  fireEvent.change(page.$(".memory-card textarea[name=content]"), { target: { value: "   " } });
  page.click(memoryButton(page, "Save changes"));
  await tick(20);

  assert.equal(page.db.memoryEdits, undefined);
  assert.match(page.$(".memory-card .pending-error").textContent, /cannot be blank/);
});

const comesAfter = (later, earlier) => Boolean(
  earlier.compareDocumentPosition(later) & Node.DOCUMENT_POSITION_FOLLOWING,
);

test("the memory card stays below the reply while it streams and after it finishes", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page);
  page.socket.serverSend(memoryEvent(request_id));
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "Noted", offset: 0 });
  const reply = () => page.$$(".message.assistant").at(-1);

  assert.ok(comesAfter(page.$(".tool-results"), reply()), "below while streaming");

  page.db.messages[1].push(
    { message_id: 13, conversation_id: 1, role: "user", content: "hello" },
    { message_id: 14, conversation_id: 1, role: "assistant", content: "Noted" },
  );
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.ok(comesAfter(page.$(".tool-results"), reply()), "below after finishing");
});

test("only the live question and reply animate in, so finishing does not flicker", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page);
  assert.equal(page.$$(".message.live").length, 2);

  page.db.messages[1].push(
    { message_id: 13, conversation_id: 1, role: "user", content: "hello" },
    { message_id: 14, conversation_id: 1, role: "assistant", content: "Hi" },
  );
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.equal(page.$$(".message.live").length, 0);
  assert.equal(page.$("#input").value, "", "a saved prompt is not put back");
});

test("stopping before anything is saved puts the message back in the box", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page, "keep me");
  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id });
  await tick(20);

  assert.equal(page.$("#input").value, "keep me");
  assert.match(page.$(".notice").textContent, /Stopped\. Your message is back in the box/);
});

test("a stopped message whose partial answer could not be saved says so", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page, "keep me");
  page.socket.serverSend({
    type: "cancelled", conversation_id: 1, request_id, draft: "failed",
  });
  await tick(20);

  assert.equal(page.$("#input").value, "keep me");
  const notice = page.$(".notice");
  assert.match(notice.textContent, /back in the box.*The partial answer could not be saved\./);
  assert.ok(notice.classList.contains("error"), "shown as an error");
});

test("a message lost with the connection is put back in the box", async () => {
  const page = await boot();
  await sendInChatA(page, "keep me");
  await reconnect(page);
  page.socket.serverSend({ type: "active", generations: [] });
  await tick(20);

  assert.equal(page.$("#input").value, "keep me");
  assert.match(page.$(".notice").textContent, /not saved.*back in the box/);
});

/** Start regenerating Chat A's answer and return the request id. */
async function regenerateInChatA(page) {
  await page.open("Chat A");
  page.click(page.buttons("Regenerate")[0]);
  await tick();
  return page.socket.sentOfType("message").at(-1).request_id;
}

const KEPT = /regeneration did not finish.*previous answer was kept/i;

test("a regeneration that ended unfinished while disconnected says so", async () => {
  const page = await boot();
  await regenerateInChatA(page);
  await reconnect(page);
  page.socket.serverSend({ type: "active", generations: [] });
  await tick(20);

  assert.match(page.$(".notice").textContent, KEPT);
  assert.match(page.threadText(), /answer A/);
});

test("a regeneration still running after a reconnect is reported if it then ends unsaved", async () => {
  const page = await boot();
  const request_id = await regenerateInChatA(page);
  await reconnect(page);
  page.socket.serverSend({
    type: "active",
    generations: [{
      conversation_id: 1, request_id, mode: "regenerate", prompt: "",
      assistant_message_id: 12, content: "Half", tool_results: [],
    }],
  });
  await tick(20);
  await reconnect(page);
  page.socket.serverSend({ type: "active", generations: [] });
  await tick(20);

  assert.match(page.$(".notice").textContent, KEPT);
});

test("a regeneration saved while disconnected shows no error", async () => {
  const page = await boot();
  await regenerateInChatA(page);
  page.db.messages[1] = page.db.messages[1].map((m) => (
    m.message_id === 12 ? { ...m, content: "a better answer" } : m
  ));
  await reconnect(page);
  page.socket.serverSend({ type: "active", generations: [] });
  await tick(20);

  assert.match(page.threadText(), /a better answer/);
  assert.doesNotMatch(page.$(".notice")?.textContent ?? "", KEPT);
});

test("a Stop that came too late says the reply had finished", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page, "too late");
  page.db.messages[1].push(
    { message_id: 13, conversation_id: 1, role: "user", content: "too late" },
    { message_id: 14, conversation_id: 1, role: "assistant", content: "The whole answer" },
  );
  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id, draft: "completed" });
  await tick(20);

  assert.equal(page.$(".notice").textContent, "The reply had already finished and was saved.");
  assert.match(page.threadText(), /The whole answer/);
  assert.equal(page.$("#input").value, "");
});

test("stopping after a note was deleted says so", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page, "delete my note");
  page.socket.serverSend({
    type: "tool_result", conversation_id: 1, request_id, index: 0, tool: "delete_note",
    result: { note_id: 3, success: true, status: "🗑️ Note deleted" },
  });
  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id });
  await tick(20);

  assert.match(page.$(".notice").textContent, /Done before stopping: 🗑️ Note deleted/);
});

test("an older sync answer does not end a reply that was just sent", async () => {
  const page = await boot();
  await sendInChatA(page, "just sent");
  page.socket.serverSend({ type: "active", generations: [] });
  await tick(20);

  assert.ok(page.$("#send").classList.contains("stop"));
  assert.equal(page.$("#input").value, "");
});

test("a finished reply stays on screen if reloading fails, and Retry reloads it", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page);
  page.socket.serverSend({ type: "chunk", conversation_id: 1, request_id, content: "Hi there", offset: 0 });
  page.db.failLoad = true;
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);

  assert.match(page.threadText(), /Hi there/);
  assert.match(page.threadText(), /hello/);
  assert.ok(!page.$("#send").classList.contains("stop"), "the composer is usable again");

  page.db.failLoad = false;
  page.db.messages[1].push(
    { message_id: 13, conversation_id: 1, role: "user", content: "hello" },
    { message_id: 14, conversation_id: 1, role: "assistant", content: "Hi there" },
  );
  page.click(page.$(".retry"));
  await tick(20);
  assert.ok(!page.$(".retry"));
  assert.equal(page.$$(".message.assistant .bubble").filter((b) => b.textContent === "Hi there").length, 1);
  assert.ok(page.buttons("Edit").every((b) => !b.disabled));
});

test("a chat that fails to load shows the error and a Retry button", async () => {
  const page = await boot();
  page.db.failLoad = true;
  await page.open("Chat A");

  assert.doesNotMatch(page.threadText(), /Loading chat/);
  assert.match(page.threadText(), /Service temporarily unavailable/);

  page.db.failLoad = false;
  page.click(page.$(".retry"));
  await tick(20);
  assert.match(page.threadText(), /answer A/);
});

test("an edit cannot be saved while a reply is running", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.click(page.buttons("Edit")[0]);
  await page.send("something else");

  assert.equal(page.$(".edit-box .button.primary").disabled, true);
  fireEvent.keyDown(page.$(".edit-box textarea"), { key: "Enter", ctrlKey: true });
  assert.equal(page.socket.sentOfType("message").length, 1, "the running reply is not replaced");
});

test("a rejected edit reopens the edit box with the new text", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.click(page.buttons("Edit")[0]);
  fireEvent.change(page.$(".edit-box textarea"), { target: { value: "reworded" } });
  page.click(page.$(".edit-box .button.primary"));
  const { request_id } = page.socket.sentOfType("message").at(-1);

  page.socket.serverSend({ type: "error", conversation_id: 1, request_id, error: "Too many messages." });
  await tick(20);

  assert.equal(page.$(".edit-box textarea").value, "reworded");
});

test("Stop stays usable when it cannot be sent", async () => {
  const page = await boot();
  await sendInChatA(page);
  page.socket.readyState = 3; // the connection died but no close event yet
  page.click(page.$("#send"));

  assert.equal(page.$("#send").disabled, false);
  assert.match(page.$(".notice.error").textContent, /Not connected/);
});

test("the wait notice goes away when the reply finishes", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page);
  await page.send("too soon");
  assert.match(page.threadText(), /Wait for the reply to finish, or press Stop/);

  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.doesNotMatch(page.threadText(), /Wait for the reply to finish, or press Stop/);
});

test("the not-connected notice goes away after reconnecting", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.socket.readyState = 3;
  await page.send("hello");
  assert.match(page.threadText(), /Not connected/);

  await reconnect(page);
  assert.doesNotMatch(page.threadText(), /Not connected/);
});

// ---- Coming back to a frozen page (phone app switch, sleep, back/forward) ----

/** The server finished and saved the reply to "hello" in Chat A. */
function saveReplyInChatA(page) {
  page.db.messages[1].push(
    { message_id: 13, conversation_id: 1, role: "user", content: "hello" },
    { message_id: 14, conversation_id: 1, role: "assistant", content: "Saved while away" },
  );
}

async function waitForNewSocket(page, before) {
  for (let i = 0; i < 80 && page.sockets.length === before; i++) await tick(50);
  await tick(20);
}

for (const [target, name] of [["document", "visibilitychange"], ["window", "pageshow"], ["window", "online"]]) {
  test(`after ${name}, a socket that died without a close event is replaced and the reply shown`, async () => {
    const page = await boot();
    await sendInChatA(page);
    page.socket.readyState = 3; // closed while frozen; no close event will come
    saveReplyInChatA(page);

    const before = page.sockets.length;
    act(() => { (target === "document" ? document : window).dispatchEvent(new Event(name)); });
    await waitForNewSocket(page, before);

    assert.equal(page.sockets.length, before + 1, "reconnected");
    assert.equal(page.socket.sentOfType("sync").length, 1);
    page.socket.serverSend({ type: "active", generations: [] }); // the reply is over
    await tick(20);
    assert.match(page.threadText(), /Saved while away/);
    assert.ok(!page.$("#send").classList.contains("stop"));
  });
}

test("the heartbeat replaces a socket that died without a close event", async () => {
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
  const page = await boot();
  await sendInChatA(page);
  page.socket.readyState = 3;

  const before = page.sockets.length;
  act(() => { vi.advanceTimersByTime(25000); });
  await waitForNewSocket(page, before);

  assert.equal(page.sockets.length, before + 1, "reconnected");
  assert.equal(page.socket.sentOfType("sync").length, 1);
});

test("coming back with a live socket checks it, re-syncs and reloads the open chat", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page);
  const socket = page.socket;
  saveReplyInChatA(page);

  act(() => { document.dispatchEvent(new Event("visibilitychange")); });
  await tick(20);

  assert.equal(page.sockets.length, 1, "kept the working socket");
  assert.equal(socket.sentOfType("ping").length, 1, "checked it is alive");
  assert.equal(socket.sentOfType("sync").length, 2, "asked what is still running");
  // Not reloaded under the running reply, which would show it twice.
  assert.doesNotMatch(page.threadText(), /Saved while away/);
  // The reply finished while the page was frozen and its "complete" was lost.
  socket.serverSend({ type: "active", generations: [] });
  await tick(20);
  assert.equal(page.threadText().match(/Saved while away/g)?.length, 1);
  assert.equal(page.threadText().match(/hello/g)?.length, 1);
  assert.equal(socket.sentOfType("message").at(-1).request_id, request_id);
});

/** A chat created in another window or device. */
function createChatElsewhere(page, id = 99, title = "Made elsewhere") {
  page.db.conversations.unshift({
    ...page.db.conversations[0], conversation_id: id, title,
    updated_at: new Date().toISOString(),
  });
}

for (const [target, name] of [["document", "visibilitychange"], ["window", "pageshow"], ["window", "online"], ["window", "focus"]]) {
  test(`after ${name}, a chat created elsewhere appears without a refresh`, async () => {
    const page = await boot();
    createChatElsewhere(page);
    assert.ok(!page.sidebarItem("Made elsewhere"));

    act(() => { (target === "document" ? document : window).dispatchEvent(new Event(name)); });
    await tick(20);

    assert.ok(page.sidebarItem("Made elsewhere"));
    assert.ok(page.sidebarItem("Chat A"), "the chats already listed stay");
  });
}

test("coming back shows a title changed elsewhere, without listing a chat twice", async () => {
  const page = await boot();
  page.db.conversations[0] = {
    ...page.db.conversations[0], title: "Renamed elsewhere",
    updated_at: new Date().toISOString(),
  };
  const before = page.$$(".sidebar [title]").length;

  act(() => { window.dispatchEvent(new Event("focus")); });
  await tick(20);

  assert.ok(page.sidebarItem("Renamed elsewhere"));
  assert.equal(page.$$(".sidebar [title]").length, before);
});

test("coming back reloads an open chat with no running reply", async () => {
  const page = await boot();
  await page.open("Chat A");
  saveReplyInChatA(page); // e.g. answered in another tab

  act(() => { document.dispatchEvent(new Event("visibilitychange")); });
  await tick(20);

  assert.match(page.threadText(), /Saved while away/);
});

test("reconnecting on return does not leave a stale 'Reconnecting' status", async () => {
  const me = deferred();
  const page = await boot();
  await page.open("Chat A");
  // The close handler is still asking the server about the session...
  const fakeFetch = globalThis.fetch;
  vi.stubGlobal("fetch", (path, options) => (path === "/api/me"
    ? me.promise.then(() => fakeFetch(path, options))
    : fakeFetch(path, options)));
  const before = page.sockets.length;
  page.socket.close();
  // ...when the page is shown again and connects at once.
  act(() => { document.dispatchEvent(new Event("visibilitychange")); });
  await waitForNewSocket(page, before);
  me.release();
  await tick(20);

  assert.equal(page.store.state.connection.state, "connected");
});

test("coming back does nothing while the page is still hidden", async () => {
  const page = await boot();
  await page.open("Chat A");
  const socket = page.socket;
  const calls = page.db.calls.length;
  vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden");

  act(() => { document.dispatchEvent(new Event("visibilitychange")); });
  await tick(20);

  assert.equal(socket.sentOfType("ping").length, 0);
  assert.equal(page.db.calls.length, calls);
});

/** Start sending from a blank chat while the server is still creating it. */
async function sendWhileCreating(text = "first message") {
  const create = deferred();
  const page = await boot({ holds: { "POST /api/conversations": create.promise } });
  await page.send(text);
  return { page, create };
}

const type = (page, value) => fireEvent.change(page.$("#input"), { target: { value } });

test("moving to another chat while a new one is created does not pull you back", async () => {
  const { page, create } = await sendWhileCreating();
  await page.open("Chat B");
  type(page, "draft for B");
  create.release();
  await tick(20);

  assert.equal(page.socket.sentOfType("message")[0].conversation_id, 3);
  assert.match(page.threadText(), /question B/);
  assert.equal(page.$("#input").value, "draft for B");

  page.click(page.$("#new-chat"));
  assert.equal(page.$("#input").value, "", "the sent text is not left as a draft");
});

test("text typed while a new chat is created is kept", async () => {
  const { page, create } = await sendWhileCreating();
  type(page, "next thought");
  create.release();
  await tick(20);

  assert.equal(page.socket.sentOfType("message")[0].content, "first message");
  assert.equal(page.$("#input").value, "next thought");
});

test("the unsent text of a new chat survives visiting another chat", async () => {
  const page = await boot();
  type(page, "an idea");
  await page.open("Chat A");
  assert.equal(page.$("#input").value, "");
  page.click(page.$("#new-chat"));
  assert.equal(page.$("#input").value, "an idea");
});

test("a suggestion card sends at once, also in an empty chat, and keeps typed text", async () => {
  const page = await boot();
  page.db.messages[1] = [];
  await page.open("Chat A");
  type(page, "half typed");
  page.click(page.$(".hint-button"));
  await tick(20);

  assert.equal(page.socket.sentOfType("message")[0].conversation_id, 1);
  assert.equal(page.$("#input").value, "half typed");
});

test("an older chat opened from search has its own title and joins the list when used", async () => {
  const now = new Date().toISOString();
  const chat = (id, title) => ({ conversation_id: id, title, created_at: now, updated_at: now });
  const page = await boot({
    db: {
      pageSize: 2,
      conversations: [chat(1, "Chat A"), chat(2, "Chat B"), chat(3, "Old chat")],
      messages: { 3: [{ message_id: 31, conversation_id: 3, role: "user", content: "long ago" }] },
      searchResults: [{ conversation_id: 3, title: "Old chat", excerpt: "long ago" }],
    },
  });
  fireEvent.change(page.$("#conversation-search"), { target: { value: "long ago" } });
  fireEvent.submit(page.$("#conversation-search-form"));
  await tick(20);
  page.click(page.$(".conversation-search-result"));
  await tick(20);
  assert.equal(page.$("#chat-title").textContent, "Old chat");

  await page.send("again");
  assert.ok(page.sidebarItem("Old chat"));
});

test("search does not claim there are no matches while searching or after an error", async () => {
  const search = deferred();
  const page = await boot({ holds: { "/api/conversations/search": search.promise } });
  page.db.failSearch = true;
  fireEvent.change(page.$("#conversation-search"), { target: { value: "xxxx" } });
  fireEvent.submit(page.$("#conversation-search-form"));
  await tick();
  assert.doesNotMatch(page.$("#conversations").textContent, /No matching chats/);

  search.release();
  await tick(20);
  assert.match(page.$("#conversation-search-status").textContent, /Search is down/);
  assert.doesNotMatch(page.$("#conversations").textContent, /No matching chats/);
});

test("a chat that no longer exists is removed from the search results", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page);
  await page.open("Chat B"); // the deleted chat is not the one on screen
  page.db.searchResults = [{ conversation_id: 1, title: "Chat A", excerpt: "gone" }];
  fireEvent.change(page.$("#conversation-search"), { target: { value: "gone" } });
  fireEvent.submit(page.$("#conversation-search-form"));
  await tick(20);

  page.db.missing = [1];
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.ok(!page.$(".conversation-search-result"));
});

test("a chat list that fails to load can be retried", async () => {
  const list = deferred();
  const page = await boot({ holds: { "/api/conversations": list.promise } });
  page.db.failList = true;
  list.release();
  await tick(20);

  assert.doesNotMatch(page.$("#sidebar").textContent, /No chats yet/);
  assert.match(page.$(".sidebar-error").textContent, /Could not load chats/);
  assert.equal(page.$("#connection").textContent, "Connected");

  page.db.failList = false;
  page.click(page.$(".sidebar-error .retry"));
  await tick(20);
  assert.ok(page.sidebarItem("Chat A"));
  assert.ok(!page.$(".sidebar-error"));
});

test("a failed delete does not change the connection status", async () => {
  const page = await boot();
  page.db.failDelete = true;
  await page.remove("Chat A");

  assert.equal(page.$("#connection").textContent, "Connected");
  assert.match(page.$(".sidebar-error").textContent, /Could not delete/);
});

test("each date heading appears once", async () => {
  const today = new Date().toISOString();
  const old = "2020-01-01 00:00:00";
  const chat = (id, updated_at) => ({ conversation_id: id, title: `Chat ${id}`, updated_at });
  const page = await boot({
    db: { conversations: [chat(1, today), chat(2, old), chat(3, today)], messages: {} },
  });
  assert.deepEqual(page.$$(".conversation-group").map((g) => g.textContent), ["Today", "Older"]);
});

test("deleting the open chat keeps the phone drawer open", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.click(page.$("#menu"));
  await page.remove("Chat A");

  assert.ok(page.$("#chat").classList.contains("sidebar-open"));
  assert.match(page.threadText(), /question B/);
});

async function logOut(page) {
  page.click(page.$("#logout"));
  await tick(20);
}

test("logging out closes the phone drawer and forgets reminder status", async () => {
  const page = await boot();
  page.click(page.$("#menu"));
  assert.ok(page.store.state.reminders.status);
  await logOut(page);
  assert.equal(page.store.state.reminders.status, "");
  await logIn(page);

  assert.ok(!page.$("#chat").classList.contains("sidebar-open"));
});

test("a late reminder answer is ignored after logout", async () => {
  const timezone = deferred();
  const page = await boot({ holds: { "/api/timezone": timezone.promise } });
  await logOut(page);
  timezone.release();
  await tick(20);

  assert.equal(page.store.state.reminders.status, "");
});

test("logging out stops reminders for this device on the server", async () => {
  let unsubscribed = false;
  const subscription = {
    endpoint: "https://fcm.googleapis.com/x",
    toJSON() { return { endpoint: this.endpoint, keys: { p256dh: "p", auth: "a" } }; },
    unsubscribe: async () => { unsubscribed = true; },
  };
  vi.stubGlobal("PushManager", class {});
  Object.defineProperty(navigator, "serviceWorker", {
    configurable: true,
    value: {
      register: async () => ({ pushManager: { getSubscription: async () => subscription } }),
    },
  });
  const page = await boot();
  await logOut(page);

  const removed = page.db.calls.indexOf("DELETE /api/push/subscription");
  assert.ok(removed >= 0 && removed < page.db.calls.indexOf("POST /api/logout"));
  assert.equal(unsubscribed, false, "the next login can restore reminders");
});

test("a reminder setup failure is explained in plain words", async () => {
  // Seen live: "Failed to register a ServiceWorker for scope ('http://...')".
  vi.stubGlobal("PushManager", class {});
  Object.defineProperty(navigator, "serviceWorker", {
    configurable: true,
    value: { register: async () => { throw new Error("Failed to register a ServiceWorker for scope"); } },
  });
  const page = await boot();
  await tick(20);
  assert.equal(page.store.state.reminders.status,
    "Task reminders are unavailable right now. Reload the page to try again.");
});

test("too many login attempts are explained", async () => {
  const page = await boot({ signedOut: true });
  page.db.loginReply = [{ error: "Rate limit exceeded: 10 per 15 minute" }, 429];
  await logIn(page);

  assert.match(page.$("#auth-error").textContent, /Too many attempts/);
});

test("a rejected username is explained in plain words", async () => {
  const page = await boot({ signedOut: true });
  page.db.registerReply = [{ detail: [{
    type: "string_pattern_mismatch", loc: ["body", "username"],
    msg: "String should match pattern '^[A-Za-z0-9_]+$'",
  }] }, 422];
  page.click(page.$("#auth-switch"));
  await logIn(page);

  assert.equal(
    page.$("#auth-error").textContent,
    "Username can only use letters, numbers and underscores.",
  );
});

test("if the login after registering fails, the login form is shown", async () => {
  const page = await boot({ signedOut: true });
  page.db.loginReply = [{ detail: "Service temporarily unavailable." }, 503];
  page.click(page.$("#auth-switch"));
  await logIn(page);

  assert.equal(page.$("#auth-title").textContent, "Log in");
  assert.match(page.$("#auth-error").textContent, /account was created/i);
});

test("a sleeping server is retried instead of showing the login screen", async () => {
  const page = await boot({ db: { meFailures: 1, conversations: [], messages: {} }, holds: { "GET /none": Promise.resolve() } });
  assert.match(document.body.textContent, /Waking up the server…/);
  assert.ok(!page.$("#auth-form"));

  await tick(1300);
  assert.ok(page.$("#chat"));
});

test("if the server never wakes up, Retry is offered", async () => {
  vi.useFakeTimers();
  let up = false;
  vi.stubGlobal("fetch", () => (up
    ? Promise.resolve({ ok: false, status: 401, json: async () => ({}) })
    : Promise.reject(new TypeError("offline"))));
  const store = createChatStore();
  stores.push(store);
  render(<StoreContext.Provider value={store}><App /></StoreContext.Provider>);
  act(() => { void store.actions.checkSession(); });
  await act(() => vi.advanceTimersByTimeAsync(120000));

  assert.match(document.body.textContent, /Could not reach the server/);
  up = true;
  await act(async () => {
    document.querySelector(".retry").click();
    await vi.advanceTimersByTimeAsync(10);
  });
  assert.ok(document.querySelector("#auth-form"));
});

test("logging in again while a socket ticket is pending still connects", async () => {
  vi.stubEnv("VITE_WS_URL", "wss://api.example.onrender.com/ws");
  vi.resetModules();
  const modules = {
    App: (await import("./App.jsx")).default,
    createChatStore: (await import("./chatStore.js")).createChatStore,
    StoreContext: (await import("./StoreContext.js")).StoreContext,
  };
  try {
    const ticket = deferred();
    const page = await boot({ modules, holds: { "/api/ws-ticket": ticket.promise } });
    await logOut(page);
    await logIn(page);
    ticket.release();
    await tick(20);
    assert.equal(page.sockets.length, 1);
  } finally {
    vi.unstubAllEnvs();
    vi.resetModules();
  }
});

test("undoing a memory after the session ended shows the login screen", async () => {
  const page = await boot();
  const request_id = await sendWithReply(page);
  page.socket.serverSend(memoryEvent(request_id));
  page.db.sessionExpired = true;
  page.click(memoryButton(page, "Undo"));
  await tick(20);

  assert.match(page.$("#auth-error").textContent, /session has ended/);
});

test("a failed copy says so", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.click(page.buttons("Copy")[0]);
  await tick();

  assert.equal(page.buttons("Copy failed").length, 1);
});

test("on a touch screen Enter adds a new line instead of sending", async () => {
  vi.stubGlobal("matchMedia", (query) => ({ matches: query === "(pointer: coarse)" }));
  const page = await boot();
  type(page, "line one");
  const notCancelled = fireEvent.keyDown(page.$("#input"), { key: "Enter" });
  await tick(20);

  assert.equal(notCancelled, true);
  assert.equal(page.socket.sentOfType("message").length, 0);
  assert.ok(!page.$(".composer-note"));
});

const askToDelete = (page, title) => {
  const button = page.sidebarItem(title).querySelector(".conversation-delete");
  button.focus();
  page.click(button);
  return button;
};

test("deleting asks first in an in-app dialog, and Cancel keeps the chat", async () => {
  const page = await boot();
  askToDelete(page, "Chat A");
  assert.match(page.$(".dialog").textContent, /Delete this chat\?/);
  assert.equal(document.activeElement, page.$(".dialog .cancel"), "the safe choice is focused");

  page.click(page.$(".dialog .cancel"));
  await tick(20);
  assert.ok(!page.$(".dialog"));
  assert.ok(page.sidebarItem("Chat A"));
  assert.ok(!page.db.calls.includes("DELETE /api/conversations/1"));
});

test("Escape closes the dialog and returns focus", async () => {
  const page = await boot();
  const button = askToDelete(page, "Chat A");
  fireEvent.keyDown(page.$(".dialog"), { key: "Escape" });
  await tick(20);

  assert.ok(!page.$(".dialog"));
  assert.equal(document.activeElement, button);
  assert.ok(page.sidebarItem("Chat A"));
});

test("confirming the dialog deletes the chat", async () => {
  const page = await boot();
  await page.remove("Chat A");

  assert.ok(!page.sidebarItem("Chat A"));
  assert.ok(page.db.calls.includes("DELETE /api/conversations/1"));
});

test("regenerating an earlier answer asks first", async () => {
  const page = await boot();
  page.db.messages[1].push(
    { message_id: 13, conversation_id: 1, role: "user", content: "more" },
    { message_id: 14, conversation_id: 1, role: "assistant", content: "more answer" },
  );
  await page.open("Chat A");
  page.click(page.buttons("Regenerate")[0]);
  assert.match(page.$(".dialog").textContent, /removes the messages after it/);
  assert.equal(page.socket.sentOfType("message").length, 0);

  page.click(page.$(".dialog .confirm"));
  await tick(20);
  assert.equal(page.socket.sentOfType("message")[0].assistant_message_id, 12);
});

test("Escape closes the phone drawer", async () => {
  const page = await boot();
  page.click(page.$("#menu"));
  fireEvent.keyDown(document, { key: "Escape" });

  assert.ok(!page.$("#chat").classList.contains("sidebar-open"));
});

test("a loading chat shows the same spinner as other loading states", async () => {
  const chat = deferred();
  const page = await boot({ holds: { "/api/conversations/1": chat.promise } });
  await page.open("Chat A");

  assert.ok(page.$("#thread .spinner"));
  assert.match(page.threadText(), /Loading chat…/);
});

test("the app has one name", async () => {
  const page = await boot();
  assert.equal(page.$("#sidebar .brand span").textContent, "Luma Chat");
});

test("a reply saved just before it is announced is not treated as lost", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page);
  page.db.messages[1].push(
    { message_id: 13, conversation_id: 1, role: "user", content: "hello" },
    { message_id: 14, conversation_id: 1, role: "assistant", content: "Hi" },
  );
  await page.open("Chat B");
  await page.open("Chat A"); // reloads while the reply is still marked running
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);

  assert.equal(page.$("#input").value, "");
  assert.doesNotMatch(page.threadText(), /back in the box/);
});

test("a stopped edit reopens the edit box with the new text", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.click(page.buttons("Edit")[0]);
  fireEvent.change(page.$(".edit-box textarea"), { target: { value: "reworded" } });
  page.click(page.$(".edit-box .button.primary"));
  const { request_id } = page.socket.sentOfType("message").at(-1);

  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id });
  await tick(20);

  assert.equal(page.$(".edit-box textarea").value, "reworded");
});

test("stopping after a change says what was done", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page, "add milk");
  page.socket.serverSend({
    type: "tool_result", conversation_id: 1, request_id, index: 0, tool: "create_task",
    result: { task_id: 7, title: "milk", status: "📌 Task added" },
  });
  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id });
  await tick(20);

  assert.match(
    page.$(".notice").textContent,
    /Done before stopping: 📌 Task added: milk\. Other changes may also have completed\./,
  );
});

test("only real changes are listed after Stop", () => {
  const changes = describeChanges([
    { tool: "list_tasks", result: { tasks: [] } },
    { tool: "create_task", result: { error: "Changes are blocked." } },
    { tool: "complete_task", result: { success: false, status: "⚠️ Task not found or not completed" } },
    { tool: "clear_notes", result: { confirmation_required: true, message: "confirm" } },
    { tool: "clear_notes", result: { deleted_count: 0, status: "ℹ️ No notes to clear" } },
    undefined,
    { tool: "clear_tasks", result: { deleted_count: 2, status: "🗑️ Tasks cleared" } },
  ]);

  assert.deepEqual(changes, ["🗑️ Tasks cleared"]);
});

test("a failed reply says what had already changed", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page, "add milk");
  page.socket.serverSend({
    type: "tool_result", conversation_id: 1, request_id, index: 0, tool: "create_task",
    result: { task_id: 7, title: "milk", status: "📌 Task added" },
  });
  page.socket.serverSend({ type: "error", conversation_id: 1, request_id, error: "Something went wrong." });
  await tick(20);

  assert.match(
    page.$(".notice.error").textContent,
    /Something went wrong\. Done before the error: 📌 Task added: milk\./,
  );
});

test("an edit lost with the connection reopens the edit box with the new text", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.click(page.buttons("Edit")[0]);
  fireEvent.change(page.$(".edit-box textarea"), { target: { value: "reworded" } });
  page.click(page.$(".edit-box .button.primary"));
  await reconnect(page);
  page.socket.serverSend({ type: "active", generations: [] });
  await tick(20);

  assert.equal(page.$(".edit-box textarea").value, "reworded");
  assert.match(page.$(".notice").textContent, /Your edit was not saved/);
});

// ---- Stopped drafts ----
const draft = (fields = {}) => ({
  draft_id: 3, mode: "regenerate", target_message_id: 12, prompt: "",
  content: "half an answer", created_at: new Date().toISOString(), ...fields,
});

async function openWithDraft(fields) {
  const page = await boot();
  page.db.drafts = { 1: [draft(fields)] };
  await page.open("Chat A");
  return page;
}

async function stopRegeneration(page, outcome) {
  page.click(page.buttons("Regenerate")[0]);
  await tick();
  const { request_id } = page.socket.sentOfType("message").pop();
  page.socket.serverSend({
    type: "chunk", conversation_id: 1, request_id, content: "half an answer", offset: 0,
  });
  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id, draft: outcome });
  await tick(20);
}

test("a draft is shown apart from the conversation with Copy and Discard", async () => {
  const written = [];
  Object.defineProperty(navigator, "clipboard", {
    configurable: true, value: { writeText: async (text) => written.push(text) },
  });
  const page = await openWithDraft();

  const card = page.$(".draft");
  assert.match(card.textContent, /Stopped draft/);
  assert.match(card.textContent, /half an answer/);
  assert.match(page.threadText(), /answer A/);
  assert.equal(page.$$("#thread .message.assistant").length, 1);

  page.click([...card.querySelectorAll("button")].find((b) => b.textContent.includes("Copy")));
  await tick();
  assert.deepEqual(written, ["half an answer"]);
});

test("an edit draft also shows the edited message", async () => {
  const page = await openWithDraft({ mode: "edit", target_message_id: 11, prompt: "reworded" });
  assert.match(page.$(".draft").textContent, /reworded/);
  assert.match(page.threadText(), /question A/);
});

test("Discard removes only the draft", async () => {
  const page = await openWithDraft();
  page.click(page.$(".draft .discard"));
  await tick(20);

  assert.ok(!page.$(".draft"));
  assert.ok(page.db.calls.includes("DELETE /api/conversations/1/drafts/3"));
  assert.match(page.threadText(), /answer A/);
});

test("a failed Discard keeps the draft and says why", async () => {
  const page = await openWithDraft();
  page.db.failDiscard = true;
  page.click(page.$(".draft .discard"));
  await tick(20);

  assert.ok(page.$(".draft"));
  assert.equal(page.$(".draft .discard").disabled, false);
  assert.match(page.$(".notice.error").textContent, /Could not discard the draft/);
});

for (const [outcome, notice] of [
  ["saved", /Stopped\. The partial answer was saved as a draft\./],
  ["failed", /Stopped\. The partial answer could not be saved\./],
  ["completed", /The reply had already finished and was saved\./],
]) {
  test(`a stopped regeneration says when the draft outcome is ${outcome}`, async () => {
    const page = await boot();
    await page.open("Chat A");
    if (outcome === "saved") page.db.drafts = { 1: [draft()] };
    await stopRegeneration(page, outcome);

    assert.match(page.$(".notice").textContent, notice);
    assert.equal(Boolean(page.$(".draft")), outcome === "saved");
  });
}

test("the old answer stays on screen if reloading fails after Stop", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.db.failLoad = true;
  await stopRegeneration(page, "saved");

  assert.match(page.threadText(), /answer A/);
  assert.doesNotMatch(page.threadText(), /half an answer/);
});

// ---- Markdown in replies ----
async function openWithReply(content, question = "question A") {
  const page = await boot();
  page.db.messages[1][0].content = question;
  page.db.messages[1][1].content = content;
  await page.open("Chat A");
  return page;
}
const replyBubble = (page) => page.$(".message.assistant .bubble");

test("a reply renders Markdown headings, lists, tables and code", async () => {
  const page = await openWithReply(
    "## Plan\n\n- **one**\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```js\nconst x = 1;\n```",
  );
  const bubble = replyBubble(page);

  assert.equal(bubble.querySelector("h2").textContent, "Plan");
  assert.equal(bubble.querySelectorAll("li").length, 2);
  assert.equal(bubble.querySelector("strong").textContent, "one");
  assert.ok(bubble.querySelector(".table-scroll table"));
  assert.match(bubble.querySelector("pre code").textContent, /const x = 1;/);
  assert.doesNotMatch(bubble.textContent, /##|\*\*|```/);
});

test("single line breaks in a reply are kept", async () => {
  const page = await openWithReply("first line\nsecond line");
  // Shown by `white-space: pre-wrap` on Markdown paragraphs.
  assert.equal(replyBubble(page).querySelector(".markdown p").textContent, "first line\nsecond line");
});

test("a reply cannot inject HTML, script links or remote images", async () => {
  const page = await openWithReply([
    '<img src="https://evil.example/a" onerror="alert(1)"><script>alert(1)</script>',
    "[click](javascript:alert(1))",
    "![secret](https://evil.example/leak?d=chat)",
  ].join("\n\n"));
  const bubble = replyBubble(page);

  assert.ok(bubble.querySelector(".markdown"));
  assert.equal(bubble.querySelectorAll("img, script, iframe").length, 0);
  assert.ok([...bubble.querySelectorAll("a")].every(
    (a) => !/^javascript:/i.test(a.getAttribute("href") || ""),
  ));
  assert.match(bubble.textContent, /secret/);
});

test("links in a reply open in a new tab without access to the app", async () => {
  const page = await openWithReply("[docs](https://example.com/docs)");
  const link = replyBubble(page).querySelector("a");

  assert.equal(link.getAttribute("href"), "https://example.com/docs");
  assert.equal(link.target, "_blank");
  assert.equal(link.rel, "noopener noreferrer");
});

test("a user message stays exactly as typed", async () => {
  const page = await openWithReply("ok", "**not bold** <b>x</b>");
  const bubble = page.$(".message.user .bubble");

  assert.equal(bubble.textContent, "**not bold** <b>x</b>");
  assert.equal(bubble.querySelectorAll("strong, b").length, 0);
});

test("a streaming reply and a stopped draft render Markdown", async () => {
  const page = await openWithDraft({ content: "**draft bold**" });
  assert.equal(page.$(".draft strong").textContent, "draft bold");

  const request_id = await sendInChatA(page);
  page.socket.serverSend({
    type: "chunk", conversation_id: 1, request_id,
    content: "**live** and\n\n```\nunfinished", offset: 0,
  });
  const live = page.$$(".message.assistant .bubble").at(-1);
  assert.equal(live.querySelector("strong").textContent, "live");
});

test("Copy keeps the original Markdown", async () => {
  const written = [];
  Object.defineProperty(navigator, "clipboard", {
    configurable: true, value: { writeText: async (text) => written.push(text) },
  });
  const page = await openWithReply("**bold**");
  page.click(page.$$(".message.assistant .action").find((b) => b.textContent.includes("Copy")));
  await tick();

  assert.deepEqual(written, ["**bold**"]);
});

// ---------- Image attachments ----------
const picture = (name = "cat.png", type = "image/png", size = 10) => (
  new File([new Uint8Array(size)], name, { type })
);
const attach = async (page, ...files) => {
  fireEvent.change(page.$("input[type=file]"), { target: { files } });
  await tick(20);
};
const thumbs = (page) => page.$$(".attachment-chip img");
const sendButton = (page) => page.$("#send");

test("attaching an image uploads it and shows a thumbnail", async () => {
  const page = await boot();
  await page.open("Chat A");
  assert.equal(page.$("input[type=file]").getAttribute("accept"), "image/png,image/jpeg,application/pdf");
  assert.equal(page.$("input[type=file]").multiple, true);
  await attach(page, picture("cat.png"));

  assert.deepEqual(page.db.uploads.map((u) => u.conversation), [1]);
  assert.ok(page.db.uploads[0].uploadId.length >= 1 && page.db.uploads[0].uploadId.length <= 64);
  assert.equal(thumbs(page).length, 1);
  assert.equal(thumbs(page)[0].getAttribute("src"), "/api/attachments/101");
  assert.equal(thumbs(page)[0].getAttribute("alt"), "cat.png");
});

test("removing a thumbnail forgets it", async () => {
  const page = await boot();
  await page.open("Chat A");
  await attach(page, picture());
  page.click(page.$(".attachment-chip button"));
  await tick(20);

  assert.equal(thumbs(page).length, 0);
  assert.ok(page.db.calls.includes("DELETE /api/attachments/101"));
  await page.send("hi");
  assert.equal(page.socket.sentOfType("message")[0].attachment_ids, undefined);
});

test("sending includes attachment_ids and clears the thumbnails", async () => {
  const page = await boot();
  await page.open("Chat A");
  await attach(page, picture("a.png"), picture("b.jpg", "image/jpeg"));
  await page.send("what is this?");

  const frame = page.socket.sentOfType("message")[0];
  assert.deepEqual(frame.attachment_ids, [101, 102]);
  assert.equal(frame.content, "what is this?");
  assert.equal(thumbs(page).length, 0, "the composer is cleared");
  const shown = page.$$(".message.user .attachment img").map((i) => i.getAttribute("src"));
  assert.deepEqual(shown, ["/api/attachments/101", "/api/attachments/102"]);
  assert.match(page.$(".message.user .attachment").textContent, /a\.png/);
});

test("rejects a non-image or a fourth image before uploading", async () => {
  const page = await boot();
  await page.open("Chat A");
  await attach(page, picture("notes.txt", "text/plain"));
  assert.equal(page.db.uploads, undefined);
  assert.match(page.threadText(), /PNG, JPEG or PDF/);

  await attach(page, picture("huge.png", "image/png", 4_000_001));
  assert.equal(page.db.uploads, undefined);

  await attach(page, picture("1.png"), picture("2.png"), picture("3.png"));
  await attach(page, picture("4.png"));
  assert.equal(page.db.uploads.length, 3);
  assert.equal(thumbs(page).length, 3);
  assert.match(page.threadText(), /3 files/);
});

test("shows the server's reason when an attachment upload is refused", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.db.uploadError = [413, "Image is too large."];
  await attach(page, picture());
  assert.match(page.threadText(), /Image is too large\./);
  assert.equal(thumbs(page).length, 0);
});

test("an expired image shows a placeholder", async () => {
  const page = await boot();
  page.db.messages[1][0].attachments = [{ id: 7, mime: "image/png", filename: "old.png", size_bytes: 5 }];
  await page.open("Chat A");
  const img = page.$(".message.user .attachment img");
  assert.equal(img.getAttribute("loading"), "lazy");
  fireEvent.error(img);
  assert.equal(page.$(".message.user .attachment img"), null);
  assert.match(page.$(".message.user .attachment").textContent, /Image expired/);
});

test("send is enabled with an image and no text, and disabled with neither", async () => {
  const page = await boot();
  await page.open("Chat A");
  assert.equal(sendButton(page).disabled, true);
  await attach(page, picture());
  assert.equal(sendButton(page).disabled, false);
  fireEvent.submit(page.$("#form"));
  await tick(20);
  const frame = page.socket.sentOfType("message")[0];
  assert.equal(frame.content, "");
  assert.deepEqual(frame.attachment_ids, [101]);
});

test("send is disabled while an attachment upload is in progress", async () => {
  const hold = deferred();
  const page = await boot({ holds: { "POST /api/conversations/1/attachments": hold.promise } });
  await page.open("Chat A");
  type(page, "text");
  await attach(page, picture());
  assert.equal(sendButton(page).disabled, true);
  hold.release();
  await tick(20);
  assert.equal(sendButton(page).disabled, false);
});

test("an upload that finishes after its thumbnail was removed is deleted and never sent", async () => {
  const hold = deferred();
  const page = await boot({ holds: { "POST /api/conversations/1/attachments": hold.promise } });
  await page.open("Chat A");
  await attach(page, picture());
  page.click(page.$(".attachment-chip button"));
  assert.equal(thumbs(page).length, 0);
  hold.release();
  await tick(20);

  assert.ok(page.db.calls.includes("DELETE /api/attachments/101"));
  assert.equal(thumbs(page).length, 0);
  await page.send("hi");
  assert.equal(page.socket.sentOfType("message")[0].attachment_ids, undefined);
});

test("an upload refused after its thumbnail was removed shows nothing", async () => {
  const hold = deferred();
  const page = await boot({ holds: { "POST /api/conversations/1/attachments": hold.promise } });
  await page.open("Chat A");
  page.db.uploadError = [400, "Not an image."];
  await attach(page, picture());
  page.click(page.$(".attachment-chip button"));
  hold.release();
  await tick(20);

  assert.doesNotMatch(page.threadText(), /Not an image|Could not attach/);
  assert.equal(thumbs(page).length, 0);
  assert.equal(page.socket.sentOfType("message").length, 0);
  assert.ok(!page.db.calls.some((c) => c.startsWith("DELETE /api/attachments")));
});

test("a 401 on upload sends the user to sign in", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.db.uploadError = [401, "Not logged in."];
  await attach(page, picture());

  assert.ok(page.$("#auth-form"));
  assert.equal(thumbs(page).length, 0);
});

test("a send that cannot start keeps the text and the attached images", async () => {
  const page = await boot();
  await page.open("Chat A");
  await attach(page, picture());
  type(page, "look");
  const socket = page.socket;
  socket.readyState = 3; // the socket dropped; the page has not noticed yet
  fireEvent.submit(page.$("#form"));
  await tick(20);

  assert.equal(socket.sentOfType("message").length, 0);
  assert.match(page.threadText(), /Not connected/);
  assert.equal(page.$("#input").value, "look");
  assert.equal(thumbs(page).length, 1);
});

test("attaching in a new chat creates the conversation first", async () => {
  const page = await boot();
  page.click(page.$("#new-chat"));
  await attach(page, picture());

  const calls = page.db.calls;
  const created = calls.indexOf("POST /api/conversations");
  assert.ok(created >= 0, "a conversation was created");
  assert.deepEqual(page.db.uploads.map((u) => u.conversation), [3]);
  assert.ok(calls.indexOf("POST /api/conversations/3/attachments") > created);
  assert.equal(thumbs(page).length, 1);

  await page.send("hello");
  const frame = page.socket.sentOfType("message")[0];
  assert.equal(frame.conversation_id, 3);
  assert.deepEqual(frame.attachment_ids, [101]);
});

// ---------- Images come back after a message that was not saved ----------
async function sendWithImage(page, text) {
  await page.open("Chat A");
  await attach(page, picture("cat.png"));
  if (text) await page.send(text);
  else {
    fireEvent.submit(page.$("#form"));
    await tick(20);
  }
  return page.socket.sentOfType("message").at(-1);
}

const failSend = async (page, request_id) => {
  page.socket.serverSend({
    type: "error", conversation_id: 1, request_id, error: "Something went wrong.",
  });
  await tick(20);
};

test("a failed send gives back the text and the image, and a re-send reuses it", async () => {
  const page = await boot();
  const first = await sendWithImage(page, "make a task from this");
  assert.deepEqual(first.attachment_ids, [101]);
  assert.equal(thumbs(page).length, 0);
  await failSend(page, first.request_id);

  assert.equal(page.$("#input").value, "make a task from this");
  assert.equal(thumbs(page).length, 1);
  assert.equal(thumbs(page)[0].getAttribute("src"), "/api/attachments/101");
  fireEvent.submit(page.$("#form"));
  await tick(20);
  assert.deepEqual(page.socket.sentOfType("message").at(-1).attachment_ids, [101]);
});

test("a failed image-only send gives the thumbnail back", async () => {
  const page = await boot();
  const first = await sendWithImage(page, "");
  await failSend(page, first.request_id);

  assert.equal(thumbs(page).length, 1);
  assert.equal(sendButton(page).disabled, false);
});

test("a stopped message with no partial text gives back the text and the image", async () => {
  const page = await boot();
  const first = await sendWithImage(page, "keep me");
  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id: first.request_id });
  await tick(20);

  assert.equal(page.$("#input").value, "keep me");
  assert.equal(thumbs(page).length, 1);
});

test("a message lost with the connection gives back its image", async () => {
  const page = await boot();
  await sendWithImage(page, "keep me");
  await reconnect(page);
  page.socket.serverSend({ type: "active", generations: [] });
  await tick(20);

  assert.equal(page.$("#input").value, "keep me");
  assert.equal(thumbs(page).length, 1);
});

test("a returned image is not duplicated and the cap holds", async () => {
  const page = await boot();
  const first = await sendWithImage(page, "keep me");
  await attach(page, picture("1.png"), picture("2.png"), picture("3.png"));
  await failSend(page, first.request_id);
  assert.equal(thumbs(page).length, 3);
});

test("image URLs go through the API base", () => {
  assert.equal(attachmentUrl(5, "https://api.example.com"), "https://api.example.com/api/attachments/5");
  assert.equal(attachmentUrl(5, ""), "/api/attachments/5");
});

test("a pending thumbnail that fails to load shows a placeholder and can still be removed", async () => {
  const page = await boot();
  await page.open("Chat A");
  await attach(page, picture("cat.png"));
  fireEvent.error(thumbs(page)[0]);

  assert.equal(thumbs(page).length, 0);
  assert.match(page.$(".attachment-chip").textContent, /Image expired/);
  page.click(page.$(".attachment-chip button"));
  await tick(20);
  assert.equal(page.$$(".attachment-chip").length, 0);
  assert.ok(page.db.calls.includes("DELETE /api/attachments/101"));
});


// ---------- PDF attachments ----------
const pdf = (name = "notes.pdf", size = 10) => picture(name, "application/pdf", size);
const chips = (page) => page.$$(".attachment-chip");

test("attaching a PDF uploads it and shows a chip with its page count", async () => {
  const page = await boot();
  await page.open("Chat A");
  await attach(page, pdf("notes.pdf"));

  assert.deepEqual(page.db.uploads.map((u) => u.name), ["notes.pdf"]);
  assert.equal(chips(page).length, 1);
  assert.equal(thumbs(page).length, 0, "a PDF has no thumbnail");
  assert.match(chips(page)[0].textContent, /notes\.pdf/);
  assert.match(chips(page)[0].textContent, /3 pages/);
});

test("a sent PDF is a download link that opens safely", async () => {
  const page = await boot();
  await page.open("Chat A");
  await attach(page, pdf("brief.pdf"));
  await page.send("summarise");

  assert.deepEqual(page.socket.sentOfType("message")[0].attachment_ids, [101]);
  const link = page.$(".message.user a.attachment-file");
  assert.equal(link.getAttribute("href"), "/api/attachments/101");
  assert.equal(link.getAttribute("target"), "_blank");
  assert.match(link.getAttribute("rel"), /noopener/);
  assert.match(link.textContent, /brief\.pdf/);
  assert.match(link.textContent, /3 pages/);
  assert.equal(page.$(".message.user .attachment img"), null);
});

test("a PDF and two images can be attached together, a fourth file is refused", async () => {
  const page = await boot();
  await page.open("Chat A");
  await attach(page, pdf("a.pdf"), picture("b.png"), picture("c.jpg", "image/jpeg"));
  assert.equal(chips(page).length, 3);
  assert.equal(thumbs(page).length, 2);

  await attach(page, pdf("d.pdf"));
  assert.equal(page.db.uploads.length, 3);
  assert.equal(chips(page).length, 3);
  assert.match(page.threadText(), /3 files/);
});

test("a PDF-only message can be sent without text", async () => {
  const page = await boot();
  await page.open("Chat A");
  assert.equal(sendButton(page).disabled, true);
  await attach(page, pdf());
  assert.equal(sendButton(page).disabled, false);
  fireEvent.submit(page.$("#form"));
  await tick(20);

  const frame = page.socket.sentOfType("message")[0];
  assert.equal(frame.content, "");
  assert.deepEqual(frame.attachment_ids, [101]);
});

test("a saved message shows its PDF chip with the page count", async () => {
  const page = await boot();
  page.db.messages[1][0].attachments = [
    { id: 9, mime: "application/pdf", filename: "report.pdf", size_bytes: 500, pages: 1 },
  ];
  await page.open("Chat A");
  const link = page.$(".message.user a.attachment-file");
  assert.equal(link.getAttribute("href"), "/api/attachments/9");
  assert.match(link.textContent, /report\.pdf/);
  assert.match(link.textContent, /1 page(?!s)/);
});

test("a failed send gives the PDF back in the composer", async () => {
  const page = await boot();
  await page.open("Chat A");
  await attach(page, pdf("brief.pdf"));
  type(page, "summarise this");
  fireEvent.submit(page.$("#form"));
  await tick(20);
  const first = page.socket.sentOfType("message")[0];
  assert.deepEqual(first.attachment_ids, [101]);
  assert.equal(chips(page).length, 0);
  await failSend(page, first.request_id);

  assert.equal(page.$("#input").value, "summarise this");
  assert.equal(chips(page).length, 1);
  assert.match(chips(page)[0].textContent, /brief\.pdf/);
  fireEvent.submit(page.$("#form"));
  await tick(20);
  assert.deepEqual(page.socket.sentOfType("message").at(-1).attachment_ids, [101]);
});

// ---------- Attaching never leaves an empty chat behind ----------
const newChats = (page) => page.$$(".conversation-item").filter((i) => i.textContent.includes("New chat"));
const createdChats = (page) => page.db.calls.filter((c) => c === "POST /api/conversations").length;

test("a refused file on the new-chat screen does not create a conversation", async () => {
  const page = await boot();
  page.click(page.$("#new-chat"));
  await attach(page, picture("huge.png", "image/png", 4_000_001));
  assert.equal(createdChats(page), 0);
  assert.match(page.threadText(), /at most 4 MB/);

  await attach(page, picture("notes.txt", "text/plain"));
  assert.equal(createdChats(page), 0);
  assert.match(page.threadText(), /PNG, JPEG or PDF/);
  assert.equal(newChats(page).length, 0);
  assert.equal(page.db.uploads, undefined);
});

test("a rejected upload on the new-chat screen deletes the empty chat again and keeps the typed text", async () => {
  const page = await boot();
  page.click(page.$("#new-chat"));
  type(page, "make tasks from this");
  page.db.uploadError = [413, "File is too large."];
  await attach(page, picture());

  assert.ok(page.db.calls.includes("DELETE /api/conversations/3"), "the empty chat was deleted");
  assert.equal(newChats(page).length, 0);
  assert.match(page.threadText(), /File is too large/);
  assert.equal(page.$("#input").value, "make tasks from this");

  // The blank screen still works: sending creates a fresh chat.
  page.db.uploadError = null;
  fireEvent.submit(page.$("#form"));
  await tick(20);
  assert.equal(createdChats(page), 2);
  assert.equal(page.socket.sentOfType("message")[0].content, "make tasks from this");
});

test("removing the only file of a chat created by attaching deletes that empty chat", async () => {
  const page = await boot();
  page.click(page.$("#new-chat"));
  await attach(page, picture("a.png"), picture("b.png"));
  assert.equal(newChats(page).length, 1);

  page.click(page.$$(".attachment-chip button")[0]);
  await tick(20);
  assert.ok(!page.db.calls.includes("DELETE /api/conversations/3"), "one file is still attached");
  assert.equal(newChats(page).length, 1);

  page.click(page.$(".attachment-chip button"));
  await tick(20);
  assert.ok(page.db.calls.includes("DELETE /api/conversations/3"));
  assert.equal(newChats(page).length, 0);
});

test("a chat that already has messages is never deleted by a failed upload or a removed file", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.db.uploadError = [413, "File is too large."];
  await attach(page, picture());
  page.db.uploadError = null;
  await attach(page, picture());
  page.click(page.$(".attachment-chip button"));
  await tick(20);

  assert.ok(!page.db.calls.some((c) => c.startsWith("DELETE /api/conversations/")));
  assert.ok(page.sidebarItem("Chat A"));
});

const bulkResult = (titles, failed = []) => ({
  added: titles.map((title, n) => ({ task_id: n + 1, title, due_at_local_display: "" })),
  failed,
  repeated: [],
  added_count: titles.length,
  failed_count: failed.length,
  status: failed.length ? "⚠️ Some tasks were not added" : "📌 Tasks added",
});

const bulkEvent = (request_id, index, result) => ({
  type: "tool_result", conversation_id: 1, request_id, index, tool: "create_tasks", result,
});

async function bulkPage(...results) {
  const page = await boot();
  const request_id = await sendWithReply(page);
  results.forEach((result, index) => page.socket.serverSend(bulkEvent(request_id, index, result)));
  await tick(20);
  return { page, request_id };
}

test("the task summary lists added, failed and repeated tasks", async () => {
  const result = bulkResult(["Buy milk", "Call Sam"], [
    { position: 3, title: "Bad one", reason: "Deadline must use ISO 8601." },
    { position: 4, title: "", reason: "The title must be a non-empty string." },
  ]);
  result.added[0].due_at_local_display = "Jan 1, 2099 at 9:00 AM";
  result.added[1].warning = "This deadline is in the past, so no reminder will be sent.";
  result.repeated = [{ position: 5, title: "Water plants" }];
  const { page } = await bulkPage(result);

  const text = page.$(".task-summary").textContent;
  for (const part of ["2 tasks added, 2 not added", "Buy milk", "Jan 1, 2099 at 9:00 AM",
    "Call Sam", "in the past", "Bad one", "Deadline must use ISO 8601.", "Task 4",
    "Listed twice, saved once", "Water plants"]) {
    assert.ok(text.includes(part), part);
  }
});

async function bulkLibraryPage(result, extra = {}) {
  const page = await boot({ db: libraryDb(extra) });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(bulkEvent(request_id, 0, result));
  await tick(20);
  return page;
}
const summaryButtons = (page, label) => page.$$(".task-summary button").filter((b) => b.textContent === label);

test("each task on the bulk card can be undone", async () => {
  const page = await bulkLibraryPage(bulkResult(["Buy milk", "Call Sam", "Pay rent"]));
  assert.equal(summaryButtons(page, "Undo").length, 3);

  page.click(summaryButtons(page, "Undo")[1]);
  await tick(20);

  const sent = page.db.library.sent.filter((s) => s.method === "DELETE");
  assert.deepEqual(sent.map((s) => [s.section, s.id]), [["tasks", 2]]);
  assert.match(sent[0].query, /^\?idempotency_key=./);
  const rows = page.$$(".task-summary li");
  assert.ok(rows[1].classList.contains("is-removed"));
  assert.match(rows[1].textContent, /Removed/);
  assert.equal(summaryButtons(page, "Undo").length, 2);
  assert.match(page.$(".task-summary .pending-title").textContent, /3 tasks added, 1 removed/);
});

test("undo all removes every task still on the bulk card", async () => {
  const page = await bulkLibraryPage(bulkResult(["Buy milk", "Call Sam", "Pay rent"]));
  page.click(summaryButtons(page, "Undo")[0]);
  await tick(20);

  page.click(summaryButtons(page, "Undo all")[0]);
  await tick(40);

  const ids = page.db.library.sent.filter((s) => s.method === "DELETE").map((s) => s.id);
  assert.deepEqual(ids, [1, 2, 3], "the first is not deleted twice");
  assert.match(page.$(".task-summary .pending-label").textContent, /Tasks removed/);
  assert.equal(page.$$(".task-summary button").length, 0);
});

test("a bulk task the user changed has no Undo and Undo all leaves it", async () => {
  const result = bulkResult(["Buy milk", "Call Sam", "Pay rent"]);
  result.added[1].changed_since = true;
  const page = await bulkLibraryPage(result);
  assert.equal(summaryButtons(page, "Undo").length, 2);

  page.click(summaryButtons(page, "Undo all")[0]);
  await tick(40);

  const ids = page.db.library.sent.filter((s) => s.method === "DELETE").map((s) => s.id);
  assert.deepEqual(ids, [1, 3]);
  const row = page.$$(".task-summary li")[1];
  assert.match(row.textContent, /Call Sam/);
  assert.equal(row.classList.contains("is-removed"), false);
});

test("a failed bulk undo keeps the task and says why", async () => {
  const page = await bulkLibraryPage(bulkResult(["Buy milk", "Call Sam"]),
    { writeError: [{ detail: "Service temporarily unavailable." }, 503] });
  page.click(summaryButtons(page, "Undo all")[0]);
  await tick(40);

  assert.match(page.threadText(), /Could not undo task: Service temporarily unavailable/);
  assert.equal(summaryButtons(page, "Undo").length, 2);
  assert.equal(page.db.library.sent.length, 1, "undo all stops at the first failure");
});

test("a bulk card with nothing added offers no undo", async () => {
  const page = await bulkLibraryPage(bulkResult([], [{ position: 1, title: "x", reason: "bad" }]));
  assert.equal(page.$$(".task-summary button").length, 0);
});

test("a long task list is shown in full", async () => {
  const { page } = await bulkPage(bulkResult(Array.from({ length: 50 }, (_, n) => `Task ${n}`)));
  assert.equal(page.$$(".task-summary li").length, 50);
});

test("two task calls make one summary", async () => {
  const { page } = await bulkPage(bulkResult(["A"]), bulkResult(["B", "C"]));
  assert.equal(page.$$(".task-summary").length, 1);
  assert.match(page.$(".task-summary").textContent, /3 tasks added/);
});

test("a refused long list says nothing was saved", async () => {
  const { page } = await bulkPage({
    error: "Too many tasks: at most 50 can be added at once. Nothing was saved.",
    not_added_count: 60,
  });
  const text = page.$(".task-summary").textContent;
  assert.match(text, /No tasks added, 60 not added/);
  assert.match(text, /Nothing was saved/);
});

test("a blocked task call shows no summary", async () => {
  const { page } = await bulkPage({ error: "Changes are blocked while regenerating an answer." });
  assert.equal(page.$(".task-summary"), null);
});

test("task titles are shown as plain text", async () => {
  const { page } = await bulkPage(bulkResult(["<img src=x>"]));
  assert.equal(page.$(".task-summary img"), null);
  assert.ok(page.$(".task-summary").textContent.includes("<img src=x>"));
});

test("the task summary stays below the reply after it finishes", async () => {
  const { page, request_id } = await bulkPage(bulkResult(["A"]));
  page.db.messages[1].push(
    { message_id: 13, conversation_id: 1, role: "user", content: "hello" },
    { message_id: 14, conversation_id: 1, role: "assistant", content: "Added" },
  );
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.ok(comesAfter(page.$(".task-summary"), page.$$(".message.assistant").at(-1)));
});

test("describeChanges counts bulk tasks and skips an empty result", () => {
  const describe = (result) => describeChanges([{ tool: "create_tasks", result }]);
  const failed = [{ position: 4, title: "x", reason: "no" }];
  assert.deepEqual(describe(bulkResult(["A", "B", "C"], failed)),
    ["⚠️ Some tasks were not added: 3 added, 1 not added"]);
  assert.deepEqual(describe(bulkResult(["A", "B", "C"])), ["📌 Tasks added: 3 added"]);
  assert.deepEqual(describe(bulkResult([], failed)), []);
});

const journalDraft = (changes = {}) => ({
  proposal_id: "p7", action: "create", entry_id: 0, title: "Proposal done",
  content: "Felt good.", event_date: "2026-12-04", category: "work", tags: ["client"],
  before: null, ...changes,
});

async function journalPage(...drafts) {
  const page = await boot();
  page.db.journalDrafts = { 1: drafts };
  await page.open("Chat A");
  await tick(20);
  return page;
}

const cardButton = (page, label) =>
  page.$$(".journal-card button").find((b) => b.textContent === label);

test("a journal draft card shows its fields after a reload", async () => {
  const page = await journalPage(journalDraft());
  const text = page.$(".journal-card").textContent;
  // The date reads "Fri 4 Dec"; the exact day stays in <time dateTime>.
  assert.equal(page.$(".journal-card time").getAttribute("datetime"), "2026-12-04");
  for (const part of ["Journal entry", "Proposal done", "4 Dec", "work", "client", "Felt good."]) {
    assert.ok(text.includes(part), part);
  }
});

test("saving a journal draft confirms it once", async () => {
  const page = await journalPage(journalDraft());
  const save = cardButton(page, "Save");
  page.click(save);
  page.click(save);
  await tick(20);
  assert.equal(page.db.journalSent.length, 1);
  assert.deepEqual(page.db.journalSent[0], { id: "p7", body: { decision: "save" } });
  assert.match(page.$(".journal-card").textContent, /Saved to journal/);
});

test("dismissing a journal draft removes the card", async () => {
  const page = await journalPage(journalDraft());
  page.click(cardButton(page, "Dismiss"));
  await tick(20);
  assert.equal(page.db.journalSent[0].body.decision, "dismiss");
  assert.equal(page.$(".journal-card"), null);
});

test("editing a journal draft sends the changed fields", async () => {
  const page = await journalPage(journalDraft());
  page.click(cardButton(page, "Edit"));
  fireEvent.change(page.$(".journal-card input[name=title]"), { target: { value: "New title" } });
  fireEvent.change(page.$(".journal-card input[name=tags]"), { target: { value: "a, b" } });
  page.click(cardButton(page, "Save"));
  await tick(20);
  assert.deepEqual(page.db.journalSent[0].body.journal_edits, {
    title: "New title", content: "Felt good.", event_date: "2026-12-04",
    category: "work", tags: ["a", "b"],
  });
});

test("a saved journal card shows the edited entry, not the first draft", async () => {
  const page = await journalPage(journalDraft());
  page.click(cardButton(page, "Edit"));
  fireEvent.change(page.$(".journal-card textarea[name=content]"), { target: { value: "Felt great." } });
  fireEvent.change(page.$(".journal-card input[name=tags]"), { target: { value: "a, b" } });
  page.click(cardButton(page, "Save"));
  await tick(20);
  const text = page.$(".journal-card").textContent;
  assert.match(text, /Saved to journal/);
  assert.match(text, /Felt great\./);
  assert.doesNotMatch(text, /Felt good\./);
  assert.deepEqual(page.$$(".journal-card .pending-tag").map((tag) => tag.textContent), ["a", "b"]);
});

test("a refused journal draft shows why and keeps the card", async () => {
  const page = await journalPage(journalDraft());
  page.db.journalError = "This entry changed after the card was made. Ask again.";
  page.click(cardButton(page, "Save"));
  await tick(20);
  assert.match(page.$(".journal-card").textContent, /changed after the card/);
  assert.ok(cardButton(page, "Save"));
});

test("edit and delete drafts show their own buttons and old values", async () => {
  const page = await journalPage(
    journalDraft({ action: "edit", content: "New text", before: journalDraft({ content: "Old text" }) }),
    journalDraft({ proposal_id: "p8", action: "delete" }),
  );
  const [edit, remove] = page.$$(".journal-card");
  assert.ok(edit.textContent.includes("Old text") && edit.textContent.includes("New text"));
  assert.ok(edit.textContent.includes("Apply") && edit.textContent.includes("Keep as is"));
  assert.ok(remove.textContent.includes("Delete entry") && remove.textContent.includes("Keep"));
});

test("an entry opened to edit by hand starts in the editor and shows it once", async () => {
  const page = await journalPage(
    journalDraft({ action: "edit", unchanged: true, before: journalDraft() }),
  );
  const card = page.$(".journal-card");
  assert.match(card.textContent, /Edit journal entry/);
  assert.doesNotMatch(card.textContent, /After the change/);
  assert.equal(card.querySelector("input[name=title]").value, "Proposal done");
  assert.equal(cardButton(page, "Edit"), undefined);

  fireEvent.change(card.querySelector("textarea[name=content]"), { target: { value: "Felt great." } });
  page.click(cardButton(page, "Save changes"));
  await tick(20);
  assert.equal(page.db.journalSent[0].body.journal_edits.content, "Felt great.");
});

test("cancelling an entry opened to edit removes its card", async () => {
  const page = await journalPage(
    journalDraft({ action: "edit", unchanged: true, before: journalDraft() }),
  );
  page.click(cardButton(page, "Cancel"));
  await tick(20);
  assert.equal(page.db.journalSent[0].body.decision, "dismiss");
  assert.equal(page.$(".journal-card"), null);
});

const trackerDraft = (changes = {}) => ({
  proposal_id: "p9", action: "create", record_id: 0, category: "workout",
  event_date: "2026-12-07", note: "run",
  amounts: [{ unit: "km", amount: 5 }, { unit: "min", amount: 28 }], before: null, ...changes,
});

async function trackerPage(...drafts) {
  const page = await boot();
  page.db.trackerDrafts = { 1: drafts };
  await page.open("Chat A");
  await tick(20);
  return page;
}

const trackerButton = (page, label) =>
  page.$$(".tracker-card button").find((b) => b.textContent === label);

test("a tracker card shows exactly what will be saved", async () => {
  const page = await trackerPage(trackerDraft({ note: "<img src=x>" }));
  const text = page.$(".tracker-card").textContent;
  assert.equal(page.$(".tracker-card time").getAttribute("datetime"), "2026-12-07");
  for (const part of ["New record", "workout", "7 Dec", "5 km", "28 min", "<img src=x>"]) {
    assert.ok(text.includes(part), part);
  }
  assert.equal(page.$(".tracker-card img"), null);
});

test("npr and usd are shown with their currency label, not a unit name", async () => {
  const page = await trackerPage(trackerDraft({ category: "food", amounts: [{ unit: "npr", amount: 1250.5 }] }));
  assert.ok(page.$(".tracker-card").textContent.includes("Rs 1,250.5"));
  assert.ok(!page.$(".tracker-card").textContent.includes("npr"));
});

test("dollars are shown with the dollar sign, not a unit name", async () => {
  const page = await trackerPage(trackerDraft({ category: "entertainment", amounts: [{ unit: "usd", amount: 5 }] }));
  assert.ok(page.$(".tracker-card").textContent.includes("$5"));
  assert.ok(!page.$(".tracker-card").textContent.includes("usd"));
});

test("the tracker editor labels each amount by its currency", async () => {
  const page = await trackerPage(trackerDraft({
    amounts: [{ unit: "npr", amount: 500 }, { unit: "usd", amount: 5 }] }));
  trackerButton(page, "Edit").click();
  await tick(20);
  const labels = [...page.$$(".tracker-card .journal-form label")].map((l) => l.textContent);
  assert.ok(labels.some((t) => t.startsWith("Amount (Rs)")));
  assert.ok(labels.some((t) => t.startsWith("Amount ($)")));
});

test("saving a tracker draft confirms it once", async () => {
  const page = await trackerPage(trackerDraft());
  const save = trackerButton(page, "Save");
  page.click(save);
  page.click(save);
  await tick(20);
  assert.equal(page.db.trackerSent.length, 1);
  assert.deepEqual(page.db.trackerSent[0], { id: "p9", body: { decision: "save" } });
  assert.match(page.$(".tracker-card").textContent, /Saved/);
});

test("dismissing a tracker draft removes the card", async () => {
  const page = await trackerPage(trackerDraft());
  page.click(trackerButton(page, "Dismiss"));
  await tick(20);
  assert.equal(page.db.trackerSent[0].body.decision, "dismiss");
  assert.equal(page.$(".tracker-card"), null);
});

test("editing a tracker draft sends the changed amounts", async () => {
  const page = await trackerPage(trackerDraft());
  page.click(trackerButton(page, "Edit"));
  fireEvent.change(page.$(".tracker-card input[name=amount-km]"), { target: { value: "6.5" } });
  fireEvent.change(page.$(".tracker-card select[name=category]"), { target: { value: "health" } });
  page.click(trackerButton(page, "Save"));
  await tick(20);
  assert.deepEqual(page.db.trackerSent[0].body.tracker_edits, {
    category: "health", event_date: "2026-12-07", note: "run",
    amounts: [{ unit: "km", amount: 6.5 }, { unit: "min", amount: 28 }],
  });
});

test("a saved tracker card shows the edited record, not the first draft", async () => {
  const page = await trackerPage(trackerDraft());
  page.click(trackerButton(page, "Edit"));
  fireEvent.change(page.$(".tracker-card input[name=amount-km]"), { target: { value: "6.5" } });
  fireEvent.change(page.$(".tracker-card input[name=note]"), { target: { value: "long run" } });
  page.click(trackerButton(page, "Save"));
  await tick(20);
  assert.match(page.$(".tracker-card").textContent, /Saved/);
  assert.deepEqual(page.$$(".tracker-card .pending-figure").map((f) => f.textContent), ["6.5 km", "28 min"]);
  assert.equal(page.$(".tracker-card .pending-note").textContent, "long run");
});

test("a refused tracker draft shows why and keeps the card", async () => {
  const page = await trackerPage(trackerDraft());
  page.db.trackerError = "A record's date cannot be in the future.";
  page.click(trackerButton(page, "Save"));
  await tick(20);
  assert.match(page.$(".tracker-card").textContent, /cannot be in the future/);
  assert.ok(trackerButton(page, "Save"));
});

test("a tracker correction shows the old and new values", async () => {
  const page = await trackerPage(trackerDraft({
    action: "edit", record_id: 3, category: "food", note: "coffee",
    amounts: [{ unit: "npr", amount: 350 }],
    before: { category: "food", event_date: "2026-12-07", note: "coffee", amounts: [{ unit: "npr", amount: 300 }] },
  }));
  const text = page.$(".tracker-card").textContent;
  assert.ok(text.includes("Change record") && text.includes("300") && text.includes("350"));
  assert.ok(trackerButton(page, "Apply"));
});

test("journal drafts appear when a reply finishes, as plain text", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page);
  page.db.journalDrafts = { 1: [journalDraft({ title: "<img src=x>" })] };
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.ok(page.$(".journal-card").textContent.includes("<img src=x>"));
  assert.equal(page.$(".journal-card img"), null);
});

test("journal card buttons have a visible background", async () => {
  const page = await journalPage(journalDraft(), journalDraft({ proposal_id: "p8", action: "delete" }));
  const [create, remove] = page.$$(".journal-card");
  const classes = (card, label) => [...card.querySelectorAll("button")]
    .find((b) => b.textContent === label).className;
  assert.equal(classes(create, "Save"), "button primary");
  assert.equal(classes(create, "Dismiss"), "button secondary");
  assert.equal(classes(remove, "Delete entry"), "button danger");
  assert.equal(classes(remove, "Keep"), "button secondary");
});

test("sending a new message hides the earlier cards right away", async () => {
  const page = await boot();
  page.db.trackerDrafts = { 1: [trackerDraft()] };
  page.db.journalDrafts = { 1: [journalDraft()] };
  await page.open("Chat A");
  await tick(20);
  assert.ok(page.$(".tracker-card") && page.$(".journal-card"));
  // The server drops them when the reply is saved; the page does not wait.
  page.db.trackerDrafts = {};
  page.db.journalDrafts = {};
  await page.send("thanks!");
  assert.equal(page.$(".tracker-card"), null);
  assert.equal(page.$(".journal-card"), null);
});

test("a failed reply leaves no earlier card", async () => {
  const page = await trackerPage(trackerDraft());
  const request_id = await sendInChatA(page, "hello");
  assert.equal(page.$(".tracker-card"), null);
  // A new run ended the pending proposals; a failed one keeps none.
  page.db.trackerDrafts = {};
  page.socket.serverSend({ type: "error", conversation_id: 1, request_id, error: "Something went wrong." });
  await tick(30);
  assert.equal(page.$(".tracker-card"), null);
});

test("a pending proposal shows its card after reload", async () => {
  const page = await boot();
  page.db.journalDrafts = { 1: [journalDraft()] };
  page.db.trackerDrafts = { 1: [trackerDraft()] };
  await page.open("Chat A");
  await tick(20);
  assert.ok(page.db.calls.includes("GET /api/conversations/1/record-proposals"));
  assert.match(page.$(".journal-card").textContent, /Proposal done/);
  assert.match(page.$(".tracker-card").textContent, /workout/);
});

const cardLists = (page) => page.db.calls.filter((call) => /^GET .*\/(record-proposals|clear-cards)$/.test(call));

test("waiting cards that come with the conversation need no second request", async () => {
  const page = await boot();
  page.db.cardsIncluded = true;
  page.db.trackerDrafts = { 1: [trackerDraft()] };
  page.db.clearCards = { 1: [{ action: "clear_tasks", scope: "", count: 12 }] };
  await page.open("Chat A");
  await tick(20);
  assert.match(page.$(".tracker-card").textContent, /workout/);
  assert.match(page.$(".clear-card").textContent, /Delete all 12 tasks\?/);
  assert.deepEqual(cardLists(page), []);
});

test("cards the server could not read are asked for on their own", async () => {
  const page = await boot();
  page.db.cardsUnread = true;
  page.db.trackerDrafts = { 1: [trackerDraft()] };
  page.db.clearCards = { 1: [{ action: "clear_tasks", scope: "", count: 12 }] };
  await page.open("Chat A");
  await tick(20);
  assert.ok(page.$(".tracker-card") && page.$(".clear-card"));
  assert.equal(cardLists(page).length, 2);
});

test("a card dismissed while the chat reloads does not come back", async () => {
  const page = await boot();
  page.db.cardsIncluded = true;
  page.db.trackerDrafts = { 1: [trackerDraft()] };
  await page.open("Chat A");
  await tick(20);
  let release;
  page.db.holdLoad = new Promise((resolve) => { release = resolve; });
  const loads = () => page.db.calls.filter((call) => call === "GET /api/conversations/1").length;
  const before = loads();
  await act(async () => { window.dispatchEvent(new Event("pageshow")); });
  assert.equal(loads(), before + 1);
  page.click(trackerButton(page, "Dismiss"));
  await tick(20);
  assert.equal(Boolean(page.$(".tracker-card")), false);
  await act(async () => { release(); });
  await tick(20);
  assert.equal(Boolean(page.$(".tracker-card")), false);
});

test("a finished reply and its waiting card come from one request", async () => {
  const page = await boot();
  page.db.cardsIncluded = true;
  const request_id = await sendInChatA(page, "log 5 km");
  const now = new Date().toISOString();
  page.db.messages[1] = [
    { message_id: 51, role: "user", content: "log 5 km", created_at: now },
    { message_id: 52, role: "assistant", content: "Press Save on the card.", created_at: now },
  ];
  page.db.trackerDrafts = { 1: [trackerDraft()] };
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(30);
  assert.match(page.$(".tracker-card").textContent, /workout/);
  assert.deepEqual(cardLists(page), []);
});

test("Save resolves the proposal and the card shows done", async () => {
  const page = await journalPage(journalDraft());
  page.click(cardButton(page, "Save"));
  await tick(20);
  assert.ok(page.db.calls.includes("POST /api/conversations/1/record-proposals/p7"));
  assert.match(page.$(".journal-card").textContent, /Saved to journal/);
  assert.equal(cardButton(page, "Save"), undefined);
});

test("a delete card shows the record struck out and deletes only on confirm", async () => {
  const page = await trackerPage(trackerDraft({ action: "delete", record_id: 4 }));
  const card = page.$(".tracker-card");
  assert.match(card.textContent, /Delete record/);
  assert.ok(card.classList.contains("is-removal"));
  assert.equal(trackerButton(page, "Edit"), undefined); // nothing to edit in a delete
  const remove = trackerButton(page, "Delete record");
  assert.equal(remove.className, "button danger");
  page.click(remove);
  await tick(20);
  assert.deepEqual(page.db.trackerSent.map((s) => [s.body.decision, s.id]), [["save", "p9"]]);
  assert.match(page.$(".tracker-card").textContent, /Record deleted/);
});

test("keeping a record dismisses its delete card", async () => {
  const page = await trackerPage(trackerDraft({ action: "delete", record_id: 4 }));
  page.click(trackerButton(page, "Keep"));
  await tick(20);
  assert.equal(page.db.trackerSent[0].body.decision, "dismiss");
  assert.equal(page.$(".tracker-card"), null);
});


async function clearPage(...cards) {
  const page = await boot();
  page.db.clearCards = { 1: cards };
  await page.open("Chat A");
  await tick(20);
  return page;
}

const clearButton = (page, label) =>
  page.$$(".clear-card button").find((b) => b.textContent === label);

test("a delete-all card says what goes and deletes only on Delete all", async () => {
  const page = await clearPage({ action: "clear_tasks", scope: "", count: 12 });
  const card = page.$(".clear-card");
  assert.match(card.textContent, /Delete all 12 tasks\?/);
  assert.match(card.textContent, /can't be undone/);
  assert.doesNotMatch(card.textContent, /confirm clear/);
  assert.equal(clearButton(page, "Delete all").className, "button danger");
  page.click(clearButton(page, "Delete all"));
  await tick(20);
  assert.deepEqual(page.db.clearSent, [{ method: "POST", chat: 1, action: "clear_tasks" }]);
  assert.match(page.$(".clear-card").textContent, /Deleted 12 tasks/);
});

test("a tracker category card names the category", async () => {
  const page = await clearPage({ action: "clear_trackers", scope: "food", count: 1 });
  assert.match(page.$(".clear-card").textContent, /Delete all 1 food record\?/);
});

test("keep dismisses a delete-all card", async () => {
  const page = await clearPage({ action: "clear_notes", scope: "", count: 3 });
  page.click(clearButton(page, "Keep"));
  await tick(20);
  assert.deepEqual(page.db.clearSent, [{ method: "DELETE", chat: 1, action: "clear_notes" }]);
  assert.equal(page.$(".clear-card"), null);
});

test("an expired delete-all card shows why", async () => {
  const page = await clearPage({ action: "clear_tasks", scope: "", count: 2 });
  page.db.clearError = "This request has expired or was already answered. Ask again.";
  page.click(clearButton(page, "Delete all"));
  await tick(20);
  assert.match(page.$(".clear-card [role=alert]").textContent, /expired/);
});

test("sending a new message hides delete-all cards", async () => {
  const page = await clearPage({ action: "clear_tasks", scope: "", count: 2 });
  page.db.clearCards = {};
  await page.send("never mind");
  assert.equal(page.$(".clear-card"), null);
});

// ---------- The sidebar library (store) ----------

const NOTES = [
  { note_id: 7, title: "Groceries", content: "Milk and **eggs**", created_at: "2026-12-07 10:00:00" },
  { note_id: 6, title: "Book ideas", content: "A lighthouse keeper", created_at: "2026-12-06 10:00:00" },
  { note_id: 5, title: "Wifi", content: "Router in the hall", created_at: "2026-11-02 10:00:00" },
];
const ENTRIES = [
  { entry_id: 3, title: "River walk", content: "Cold and bright.", event_date: "2026-12-05", category: "personal", tags: ["walk"], created_at: "c", version: "j3" },
  { entry_id: 2, title: "Planning day", content: "Roadmap.", event_date: "2026-11-20", category: "work", tags: [], created_at: "c", version: "j2" },
];
const RECORDS = [
  { record_id: 9, version: "r9", category: "workout", event_date: "2026-12-07", note: "", amounts: [{ unit: "km", amount: 5 }, { unit: "min", amount: 28 }] },
  { record_id: 8, version: "r8", category: "workout", event_date: "2026-12-03", note: "hill", amounts: [{ unit: "km", amount: 3 }] },
];
const TASKS = [
  { task_id: 5, title: "Call mum", due_at_utc: "", timezone: "UTC", legacy_due_date: "", completed: false, created_at: "c" },
  { task_id: 4, title: "Pay rent", due_at_utc: "", timezone: "UTC", legacy_due_date: "", completed: true, created_at: "c" },
];

function libraryDb(extra = {}) {
  const now = new Date().toISOString();
  return {
    conversations: [{ conversation_id: 1, title: "Chat A", created_at: now, updated_at: now }],
    messages: { 1: [] },
    library: {
      notes: structuredClone(NOTES), memories: [], journal: structuredClone(ENTRIES),
      records: structuredClone(RECORDS), tasks: structuredClone(TASKS),
      monthTotals: [{ unit: "km", amount: 8 }, { unit: "min", amount: 28 }],
      ...extra,
    },
  };
}

const libraryCalls = (page, prefix) => page.db.calls.filter((c) => c.startsWith(prefix));

test("openSection loads notes once", async () => {
  const page = await boot({ db: libraryDb() });
  await act(() => page.store.actions.openSection("notes"));
  await tick(20);
  await act(() => page.store.actions.openSection("chats"));
  await act(() => page.store.actions.openSection("notes"));
  await tick(20);

  assert.deepEqual(libraryCalls(page, "GET /api/notes"), ["GET /api/notes?limit=20&offset=0"]);
  assert.deepEqual(page.store.state.library.notes.items.map((n) => n.note_id), [7, 6, 5]);
  assert.equal(page.store.state.library.notes.total, 3);
  assert.equal(page.store.state.library.section, "notes");
});

test("library response after logout is dropped", async () => {
  const hold = deferred();
  const page = await boot({ db: libraryDb(), holds: { "GET /api/notes": hold.promise } });
  act(() => { void page.store.actions.openSection("notes"); });
  await tick(5);
  page.click(page.$("#logout"));
  await tick(20);
  hold.release();
  await tick(20);

  assert.equal(page.store.state.view, "auth");
  assert.deepEqual(page.store.state.library.notes.items, []);
  assert.equal(page.store.state.library.section, "chats");
});

test("library list 401 returns to sign in", async () => {
  const page = await boot({ db: libraryDb({ fail: { notes: [{ detail: "Not logged in." }, 401] } }) });
  await act(() => page.store.actions.openSection("notes"));
  await tick(20);
  assert.equal(page.store.state.view, "auth");
});

test("a failed library list shows its error and can retry", async () => {
  const page = await boot({ db: libraryDb({ fail: { journal: [{ detail: "Service temporarily unavailable." }, 503] } }) });
  await act(() => page.store.actions.openSection("journal"));
  await tick(20);
  assert.equal(page.store.state.library.journal.error, "Service temporarily unavailable.");

  delete page.db.library.fail;
  await act(() => page.store.actions.loadSection("journal"));
  await tick(20);
  assert.equal(page.store.state.library.journal.error, "");
  assert.equal(page.store.state.library.journal.items.length, 2);
});

test("open notes list refreshes after a reply that saved a note", async () => {
  const page = await boot({ db: libraryDb() });
  await page.open("Chat A");
  await act(() => page.store.actions.openSection("notes"));
  await tick(20);

  await page.send("note this");
  let { request_id } = page.socket.sentOfType("message")[0];
  page.socket.serverSend({ type: "tool_result", conversation_id: 1, request_id, index: 0, tool: "search_notes", result: "ok" });
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.equal(libraryCalls(page, "GET /api/notes").length, 1, "a read-only tool changes nothing");

  await page.send("save it");
  ({ request_id } = page.socket.sentOfType("message")[1]);
  page.socket.serverSend({ type: "tool_result", conversation_id: 1, request_id, index: 0, tool: "save_note", result: "ok" });
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.equal(libraryCalls(page, "GET /api/notes").length, 2);
});

test("a section changed while closed reloads when it opens", async () => {
  const page = await boot({ db: libraryDb() });
  await page.open("Chat A");
  await act(() => page.store.actions.openSection("tasks"));
  await tick(20);
  await act(() => page.store.actions.openSection("chats"));

  await page.send("add a task");
  const { request_id } = page.socket.sentOfType("message")[0];
  page.socket.serverSend({ type: "tool_result", conversation_id: 1, request_id, index: 0, tool: "create_task", result: "ok" });
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.equal(libraryCalls(page, "GET /api/tasks").length, 1, "not loaded while closed");

  await act(() => page.store.actions.openSection("tasks"));
  await tick(20);
  assert.equal(libraryCalls(page, "GET /api/tasks").length, 2);
});

test("completeTask and reopenTask send fresh idempotency keys without reloading tasks", async () => {
  const page = await boot({ db: libraryDb() });
  await act(() => page.store.actions.openSection("tasks"));
  await tick(20);
  await act(() => page.store.actions.completeTask(5));
  await tick(20);
  await act(() => page.store.actions.reopenTask(5));
  await tick(20);

  const sent = page.db.library.sent;
  assert.deepEqual(sent.map((s) => [s.id, s.complete, s.reopen]), [[5, true, false], [5, false, true]]);
  assert.ok(sent[0].body.idempotency_key);
  assert.notEqual(sent[0].body.idempotency_key, sent[1].body.idempotency_key);
  assert.equal(libraryCalls(page, "GET /api/tasks").length, 1);
});

test("deleteLibraryItem asks first", async () => {
  const page = await boot({ db: libraryDb() });
  await act(() => page.store.actions.openSection("notes"));
  await tick(20);

  act(() => { void page.store.actions.deleteLibraryItem("notes", 7); });
  assert.ok(page.store.state.confirm, "a dialog asks first");
  assert.equal(page.db.library.sent, undefined);
  act(() => page.store.actions.answerConfirm(true));
  await tick(20);

  assert.deepEqual(page.db.library.sent.map((s) => [s.method, s.section, s.id]), [["DELETE", "notes", 7]]);
  assert.deepEqual(page.store.state.library.notes.items.map((n) => n.note_id), [6, 5]);
  assert.equal(page.store.state.library.notes.total, 2);
});

test("a failed delete keeps the row and shows the error", async () => {
  const page = await boot({ db: libraryDb({ writeError: [{ detail: "Service temporarily unavailable." }, 503] }) });
  await act(() => page.store.actions.openSection("notes"));
  await tick(20);
  act(() => { void page.store.actions.deleteLibraryItem("notes", 7); });
  act(() => page.store.actions.answerConfirm(true));
  await tick(20);

  assert.equal(page.store.state.library.notes.items.length, 3);
  assert.equal(page.store.state.library.notes.error, "Service temporarily unavailable.");
});

test("tracker delete asks first and sends version", async () => {
  const page = await boot({ db: libraryDb() });
  await act(() => page.store.actions.openSection("trackers"));
  await tick(20);
  act(() => { void page.store.actions.deleteLibraryItem("trackers", 9); });
  act(() => page.store.actions.answerConfirm(true));
  await tick(20);

  const [sent] = page.db.library.sent;
  assert.deepEqual([sent.method, sent.section, sent.id, sent.query], ["DELETE", "trackers", 9, "?version=r9"]);
  assert.deepEqual(page.store.state.library.trackers.items.map((r) => r.record_id), [8]);
});

test("journal edit saves and replaces the row", async () => {
  const page = await boot({ db: libraryDb() });
  await act(() => page.store.actions.openSection("journal"));
  await tick(20);
  act(() => page.store.actions.editLibraryItem("journal", 3));
  assert.equal(page.store.state.library.journal.editing, 3);

  const fields = { title: "River walk at dawn", content: "Cold.", event_date: "2026-12-05", category: "personal", tags: ["walk"] };
  await act(() => page.store.actions.saveLibraryEdit("journal", 3, fields));
  await tick(20);

  const [sent] = page.db.library.sent;
  assert.deepEqual([sent.method, sent.section, sent.id], ["PUT", "journal", 3]);
  assert.deepEqual(sent.body, { fields, version: "j3" });
  const entry = page.store.state.library.journal.items.find((e) => e.entry_id === 3);
  assert.equal(entry.title, "River walk at dawn");
  assert.equal(entry.version, "j3+1");
  assert.equal(page.store.state.library.journal.editing, null);
});

test("stale journal edit shows the error and keeps the editor", async () => {
  const page = await boot({ db: libraryDb({ writeError: [{ detail: "This entry changed since you opened it. Reload and try again." }, 400] }) });
  await act(() => page.store.actions.openSection("journal"));
  await tick(20);
  act(() => page.store.actions.editLibraryItem("journal", 3));
  await act(() => page.store.actions.saveLibraryEdit("journal", 3, { ...ENTRIES[0] }));
  await tick(20);

  const journal = page.store.state.library.journal;
  assert.equal(journal.editing, 3);
  assert.match(journal.editError, /changed since you opened it/);
  assert.equal(journal.items[0].title, "River walk");
});

test("an edit of an item deleted elsewhere removes the row", async () => {
  const page = await boot({ db: libraryDb({ writeError: [{ detail: "Record not found." }, 404] }) });
  await act(() => page.store.actions.openSection("trackers"));
  await tick(20);
  act(() => page.store.actions.editLibraryItem("trackers", 9));
  await act(() => page.store.actions.saveLibraryEdit("trackers", 9, { ...RECORDS[0] }));
  await tick(20);

  assert.deepEqual(page.store.state.library.trackers.items.map((r) => r.record_id), [8]);
  assert.equal(page.store.state.library.trackers.editing, null);
});

test("note edit sends title and text and replaces the row", async () => {
  const page = await boot({ db: libraryDb() });
  await act(() => page.store.actions.openSection("notes"));
  await tick(20);
  act(() => page.store.actions.editLibraryItem("notes", 7));

  await act(() => page.store.actions.saveLibraryEdit("notes", 7, { title: " Shopping ", content: "Milk\n" }));
  await tick(20);

  const [sent] = page.db.library.sent;
  assert.deepEqual([sent.method, sent.section, sent.id, sent.query], ["PUT", "notes", 7, ""]);
  assert.deepEqual(sent.body, { title: "Shopping", content: "Milk" }, "no version: the last write wins");
  const notes = page.store.state.library.notes;
  assert.equal(notes.items[0].title, "Shopping");
  assert.equal(notes.items[0].note_id, 7);
  assert.equal(notes.editing, null);
});

test("a blank note or memory edit is not sent", async () => {
  const page = await boot({ db: libraryDb({ memories: [{ memory_id: 3, title: "Diet", content: "Vegetarian", created_at: "c" }] }) });
  await act(() => page.store.actions.openSection("memories"));
  await tick(20);
  act(() => page.store.actions.editLibraryItem("memories", 3));
  await act(() => page.store.actions.saveLibraryEdit("memories", 3, { title: "Diet", content: "  " }));

  assert.equal(page.db.library.sent, undefined);
  assert.equal(page.store.state.library.memories.editing, 3);
  assert.match(page.store.state.library.memories.editError, /cannot be blank/);
});

// ---------- Cards for what the assistant added ----------

const savedButton = (page, label) => page.$$(".saved-card button").find((b) => b.textContent === label);
const NOTE_ADDED = { note_id: 7, title: "Groceries", content: "Milk and eggs", status: "📝 Note added" };
const TASK_ADDED = {
  task_id: 5, title: "Call mum", due_at_utc: "", timezone: "UTC", legacy_due_date: "", status: "📌 Task added",
};

test("a note the assistant added shows a card that can undo it", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page, "note my groceries");
  page.socket.serverSend(updateEvent(request_id, "save_note", NOTE_ADDED));

  const card = page.$(".saved-card.note-card");
  assert.match(card.querySelector(".pending-label").textContent, /^Note added$/);
  assert.equal(card.querySelector(".pending-title").textContent, "Groceries");
  assert.equal(card.querySelector(".pending-text").textContent, "Milk and eggs");

  page.click(savedButton(page, "Undo"));
  await tick(20);

  const sent = page.db.library.sent.find((s) => s.method === "DELETE");
  assert.deepEqual([sent.section, sent.id], ["notes", 7]);
  assert.match(page.$(".note-card .pending-label").textContent, /Note removed/);
  assert.equal(page.$$(".note-card button").length, 0);
});

/** Save a user message and its reply in the fake database, then end the reply. */
async function finishReply(page, request_id, prompt, reply, ids) {
  page.db.messages[1].push(
    { message_id: ids[0], conversation_id: 1, role: "user", content: prompt },
    { message_id: ids[1], conversation_id: 1, role: "assistant", content: reply },
  );
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(30);
}

const follows = (earlier, later) =>
  Boolean(earlier.compareDocumentPosition(later) & Node.DOCUMENT_POSITION_FOLLOWING);

test("a saved card stays under its own reply after the next message", async () => {
  // Seen live: the next message made the cards of earlier replies vanish.
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page, "note my groceries");
  page.socket.serverSend(updateEvent(request_id, "save_note", NOTE_ADDED));
  await finishReply(page, request_id, "note my groceries", "📝 Note added.", [31, 32]);

  await page.send("hello");
  const card = page.$(".saved-card.note-card");
  assert.ok(card, "the card is still shown");
  const reply = page.$$("#thread .message").find((m) => m.textContent.includes("📝 Note added."));
  const next = page.$$("#thread .message").find((m) => m.textContent.includes("hello"));
  assert.ok(follows(reply, card) && follows(card, next), "between its reply and the next message");

  page.click(savedButton(page, "Undo")); // still works
  await tick(20);
  assert.deepEqual(page.db.library.sent.filter((x) => x.method === "DELETE").map((x) => x.id), [7]);
  assert.match(page.$(".note-card .pending-label").textContent, /Note removed/);
});

test("a saved book card stays through a quiet reload and the next message", async () => {
  const page = await boot();
  page.db.bookDrafts = { 1: [bookDraft()] };
  await page.open("Chat A");
  await tick(20);
  page.click(page.$$(".book-card button").find((b) => b.textContent === "Save"));
  await tick(20);
  assert.match(page.$(".book-card").textContent, /Saved/);

  await act(async () => { window.dispatchEvent(new Event("focus")); });
  await tick(30);
  assert.match(page.$(".book-card")?.textContent || "", /Saved/, "a reload keeps it");

  await page.send("hello");
  assert.match(page.$(".book-card")?.textContent || "", /Saved/, "the next message keeps it");
});

test("a card still waiting goes when the next message is sent", async () => {
  const page = await boot();
  page.db.bookDrafts = { 1: [bookDraft()] };
  await page.open("Chat A");
  await tick(20);
  page.db.bookDrafts = {}; // the server ends it with the new run
  await page.send("hello");
  assert.equal(page.$(".book-card"), null);
});

test("a repeated item the user changed shows no Undo", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "save_note", {
    ...NOTE_ADDED, title: "Shopping", content: "Milk, my own edit", changed_since: true,
  }));

  const card = page.$(".saved-card.note-card");
  assert.match(card.querySelector(".pending-label").textContent, /^Note added$/);
  assert.equal(card.querySelector(".pending-text").textContent, "Milk, my own edit");
  assert.ok(savedButton(page, "Edit"));
  assert.equal(savedButton(page, "Undo"), undefined);
});

test("a note the assistant added can be edited on its card", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "save_note", NOTE_ADDED));

  page.click(savedButton(page, "Edit"));
  fireEvent.change(page.$(".note-card textarea[name=content]"), { target: { value: "Milk, eggs, rice" } });
  page.click(savedButton(page, "Save changes"));
  await tick(20);

  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual([put.section, put.id, put.body], ["notes", 7, { title: "Groceries", content: "Milk, eggs, rice" }]);
  assert.equal(page.$(".note-card .pending-text").textContent, "Milk, eggs, rice");
});

test("a note result without its text shows no card", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page);
  const { content, ...older } = NOTE_ADDED;
  page.socket.serverSend(updateEvent(request_id, "save_note", older));
  assert.equal(page.$(".saved-card"), null);
});

test("a task the assistant added shows a card that can undo it", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page, "remind me to call mum");
  page.socket.serverSend(updateEvent(request_id, "create_task", TASK_ADDED));

  const card = page.$(".saved-card.task-card");
  assert.match(card.querySelector(".pending-label").textContent, /Task added/);
  assert.equal(card.querySelector(".pending-title").textContent, "Call mum");
  assert.match(card.textContent, /No deadline/);

  page.click(savedButton(page, "Undo"));
  await tick(20);

  const sent = page.db.library.sent.find((s) => s.method === "DELETE");
  assert.deepEqual([sent.section, sent.id], ["tasks", 5]);
  assert.match(sent.query, /^\?idempotency_key=./);
  assert.match(page.$(".task-card .pending-label").textContent, /Task removed/);
});

test("a task the assistant added can be edited on its card", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "create_task", TASK_ADDED));

  page.click(savedButton(page, "Edit"));
  fireEvent.change(page.$(".task-card input[name=title]"), { target: { value: "Call mum and dad" } });
  page.click(savedButton(page, "Save changes"));
  await tick(20);
  let put = page.db.library.sent.at(-1);
  assert.equal(put.body.title, "Call mum and dad");
  assert.ok(!("due_at_local" in put.body), "an untouched deadline is not sent");
  assert.equal(page.$(".task-card .pending-title").textContent, "Call mum and dad");

  page.click(savedButton(page, "Edit"));
  fireEvent.change(page.$(".task-card input[name=due_at_local]"), { target: { value: "2099-01-08T09:30" } });
  page.click(savedButton(page, "Save changes"));
  await tick(20);
  put = page.db.library.sent.at(-1);
  assert.equal(put.body.due_at_local, "2099-01-08T09:30");
  assert.match(page.$(".task-card").textContent, /Due .*8 Jan 2099/);
});

test("a task whose deadline had no time says the time was a default", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page, "pay rent by friday");
  page.socket.serverSend(updateEvent(request_id, "create_task", {
    ...TASK_ADDED, due_at_utc: "2099-01-08T09:00:00Z",
    due_at_local_display: "Jan 8, 2099 at 9:00 AM (no time given)",
  }));
  await tick(20);
  assert.match(page.$(".task-card").textContent, /Due .*8 Jan 2099, 9 am \(no time given\)/);
});

test("a task added before Stop keeps its card, since the task was saved", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page);
  page.socket.serverSend(updateEvent(request_id, "create_task", TASK_ADDED));
  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id });
  await tick(20);
  assert.match(page.$(".task-card .pending-label").textContent, /Task added/);
  assert.ok(savedButton(page, "Undo"));
});

test("cards from a reply that failed sit under the error, naming the unanswered message", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page, "Move the dentist task to Saturday");
  page.socket.serverSend(updateEvent(request_id, "create_task", TASK_ADDED));
  page.socket.serverSend({ type: "error", conversation_id: 1, request_id, error: "The assistant is busy right now." });
  await tick(20);

  const caption = page.$(".failed-turn");
  assert.ok(caption, "a caption explains the cards");
  assert.match(caption.textContent, /Done before the error/);
  assert.match(caption.textContent, /Move the dentist task to Saturday/);
  const notice = page.$(".notice.error");
  const card = page.$(".task-card");
  assert.ok(comesAfter(caption, notice), "the error comes first");
  assert.ok(comesAfter(card, caption), "then the caption, then the card");
  assert.equal(page.$("#input").value, "Move the dentist task to Saturday", "the message is back to resend");

  // Sending again starts a new turn: the old cards and caption go.
  await page.send("Move the dentist task to Saturday");
  assert.equal(page.$(".failed-turn"), null);
});

test("a failed reply with no cards adds no caption", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page, "hello");
  page.socket.serverSend({ type: "error", conversation_id: 1, request_id, error: "Something broke." });
  await tick(20);
  assert.equal(page.$(".failed-turn"), null);
  assert.ok(page.$(".notice.error"));
});

test("cards from a successful reply keep their place and get no caption", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page);
  page.socket.serverSend(updateEvent(request_id, "create_task", TASK_ADDED));
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.equal(page.$(".failed-turn"), null);
  assert.ok(page.$(".task-card"));
});

test("a task the assistant marked done shows a card that can reopen it", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page, "I paid the rent");
  page.socket.serverSend(updateEvent(request_id, "complete_task",
    { task_id: 4, success: true, status: "✅ Task completed", title: "Pay rent" }));

  const card = page.$(".done-card");
  assert.match(card.querySelector(".pending-label").textContent, /^Task completed$/);
  assert.equal(card.querySelector(".pending-title").textContent, "Pay rent");
  page.click([...card.querySelectorAll("button")].find((b) => b.textContent === "Undo"));
  await tick(20);

  const sent = page.db.library.sent.find((s) => s.reopen);
  assert.deepEqual([sent.method, sent.id], ["POST", 4]);
  assert.ok(sent.body.idempotency_key);
  assert.match(page.$(".done-card .pending-label").textContent, /Task open again/);
  assert.equal(page.$$(".done-card button").length, 0);
});

test("every card's label matches the status the reply uses", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  const send = (index, tool, result) => page.socket.serverSend(updateEvent(request_id, tool, result, index));
  send(0, "save_memory", { memory_id: 1, title: "M", content: "m", status: "🧠 Memory saved" });
  send(1, "save_note", { note_id: 2, title: "N", content: "n", status: "📝 Note added" });
  send(2, "create_task", { ...TASK_ADDED, task_id: 3 });
  send(3, "update_note", { ...NOTE_UPDATE, note_id: 4 });
  send(4, "complete_task", { task_id: 5, success: true, status: "✅ Task completed", title: "T" });
  const labels = page.$$(".tool-results .pending-label").map((l) => l.textContent);
  assert.deepEqual(labels, ["Memory saved", "Note added", "Task added", "Note updated", "Task completed"]);
});

test("a delete card's title is struck through only once it is deleted", () => {
  const css = readFileSync(`${process.cwd()}/src/index.css`, "utf8"); // tests run from frontend/
  assert.match(css, /\.is-removal\.is-done \.pending-title/);
  assert.doesNotMatch(css, /^\.is-removal \.pending-title/m);
});

test("a task that was already done gets no card", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page);
  page.socket.serverSend(updateEvent(request_id, "complete_task",
    { task_id: 4, success: true, status: "✅ Task completed" }));
  assert.equal(page.$(".done-card"), null);
});

test("a failed note undo says so and can be retried", async () => {
  const page = await boot({ db: libraryDb({ writeError: [{ detail: "Service temporarily unavailable." }, 503] }) });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "save_note", NOTE_ADDED));
  page.click(savedButton(page, "Undo"));
  await tick(20);
  assert.match(page.threadText(), /Could not undo note/);
  assert.ok(savedButton(page, "Undo"));
});

// ---------- Undo cards for the assistant's updates ----------

const updateEvent = (request_id, tool, result, index = 0) => ({
  type: "tool_result", conversation_id: 1, request_id, index, tool, result,
});
const NOTE_UPDATE = {
  note_id: 7, title: "Groceries", status: "📝 Note updated",
  undo: { before: { title: "Groceries", content: "Milk" }, after: { title: "Groceries", content: "Milk and eggs" } },
};
const undoCard = (page) => page.$(".undo-card");
const undoButton = (page) => page.$$(".undo-card button").find((b) => b.textContent === "Undo");

test("a note the assistant updated shows a card that can undo it", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page, "add eggs to my groceries note");
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));

  assert.match(undoCard(page).querySelector(".pending-label").textContent, /Note updated/);
  assert.equal(undoCard(page).querySelector(".pending-title").textContent, "Groceries");
  assert.match(undoCard(page).querySelector(".pending-text").textContent, /Milk and eggs/);
  assert.match(undoCard(page).querySelector(".pending-before").textContent, /Was\s*Groceries\s*Milk/);

  page.click(undoButton(page));
  await tick(20);

  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual([put.section, put.id, put.body], ["notes", 7, { title: "Groceries", content: "Milk",
    expected: { title: "Groceries", content: "Milk and eggs" } }]);
  assert.match(undoCard(page).querySelector(".pending-label").textContent, /Change undone/);
  assert.ok(undoCard(page).classList.contains("is-done"));
  assert.equal(undoButton(page), undefined);
});

test("a memory update can be undone", async () => {
  const page = await boot({ db: libraryDb({ memories: [{ memory_id: 3, title: "Style", content: "Short", created_at: "c" }] }) });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "update_memory", {
    memory_id: 3, title: "Style", status: "🧠 Memory updated",
    undo: { before: { title: "Style", content: "Long" }, after: { title: "Style", content: "Short" } },
  }));
  assert.match(undoCard(page).textContent, /Memory updated/);

  page.click(undoButton(page));
  await tick(20);

  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual([put.section, put.id, put.body], ["memories", 3, { title: "Style", content: "Long",
    expected: { title: "Style", content: "Short" } }]);
});

test("a deadline change can be undone to the exact old deadline", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page, "move it to tomorrow");
  const task = { title: "Call mum", legacy_due_date: "", timezone: "" };
  page.socket.serverSend(updateEvent(request_id, "update_task", {
    task_id: 5, title: "Call mum", due_at_utc: "2099-01-08T04:00:00Z", status: "📅 Task deadline updated",
    undo: { before: { ...task, due_at_utc: "2099-01-07T11:15:00Z" }, after: { ...task, due_at_utc: "2099-01-08T04:00:00Z" } },
  }));

  assert.match(undoCard(page).querySelector(".pending-label").textContent, /^Task deadline updated$/);
  assert.equal(undoCard(page).querySelector(".pending-title").textContent, "Call mum");
  assert.match(undoCard(page).querySelector(".pending-was").textContent, /Due/);

  page.click(undoButton(page));
  await tick(20);

  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.equal(put.section, "tasks");
  assert.equal(put.body.title, "Call mum");
  assert.equal(put.body.due_at_local, "2099-01-07T11:15:00Z");
  assert.ok(put.body.idempotency_key);
});

const renamedGym = (after = {}) => {
  const task = { title: "Gym", legacy_due_date: "", timezone: "UTC", due_at_utc: "2099-01-07T11:15:00Z" };
  const now = { ...task, title: "Swimming", ...after };
  return { task_id: 5, title: now.title, due_at_utc: now.due_at_utc, status: "📅 Task updated",
    undo: { before: task, after: now } };
};

test("a renamed task shows the old name and its unchanged deadline once, and can be undone", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page, "rename gym to swimming");
  page.socket.serverSend(updateEvent(request_id, "update_task", renamedGym()));

  assert.match(undoCard(page).querySelector(".pending-label").textContent, /^Task updated$/);
  assert.match(undoCard(page).querySelector(".pending-before").textContent, /Was\s*Gym/);
  assert.equal(undoCard(page).querySelector(".pending-title").textContent, "Swimming");
  assert.ok(!undoCard(page).querySelector(".pending-was"), "the deadline did not change");
  assert.equal(undoCard(page).querySelector(".pending-meta").textContent.match(/Due/g).length, 1);

  page.click(undoButton(page));
  await tick(20);
  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual([put.section, put.id, put.body.title, put.body.due_at_local],
    ["tasks", 5, "Gym", "2099-01-07T11:15:00Z"]);
  assert.equal(put.body.expected.title, "Swimming");
});

test("a renamed task with no deadline shows no deadline line", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  const result = renamedGym({ due_at_utc: "" });
  result.undo.before.due_at_utc = "";
  page.socket.serverSend(updateEvent(request_id, "update_task", result));
  assert.ok(!undoCard(page).querySelector(".pending-meta"));
  assert.doesNotMatch(undoCard(page).textContent, /No deadline/);
});

test("a task renamed and moved shows both changes on one card", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "update_task", renamedGym({ due_at_utc: "2099-01-08T04:00:00Z" })));
  assert.equal(page.$$(".undo-card").length, 1);
  assert.match(undoCard(page).querySelector(".pending-before").textContent, /Gym/);
  assert.match(undoCard(page).querySelector(".pending-was").textContent, /Due/);
});

test("undoing a change to a deadline that did not exist clears it", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  const task = { title: "Call mum", legacy_due_date: "", timezone: "UTC" };
  page.socket.serverSend(updateEvent(request_id, "update_task", {
    task_id: 5, title: "Call mum", due_at_utc: "2099-01-08T04:00:00Z", status: "📅 Task deadline updated",
    undo: { before: { ...task, due_at_utc: "" }, after: { ...task, due_at_utc: "2099-01-08T04:00:00Z" } },
  }));
  assert.match(undoCard(page).textContent, /No deadline/);
  page.click(undoButton(page));
  await tick(20);
  assert.equal(page.db.library.sent.find((s) => s.method === "PUT").body.due_at_local, "");
});

test("a rerun that revised its own note shows an undo card, not an added card", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "save_note", { ...NOTE_UPDATE }));

  assert.equal(page.$$(".saved-card").length, 0);
  assert.match(undoCard(page).querySelector(".pending-label").textContent, /^Note updated$/);
  page.click(undoButton(page));
  await tick(20);
  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual([put.section, put.id, put.body], ["notes", 7, { title: "Groceries", content: "Milk",
    expected: { title: "Groceries", content: "Milk and eggs" } }]);
});

test("a rerun that revised its own task shows the old title and undoes both", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  const task = { legacy_due_date: "", timezone: "UTC", due_at_utc: "" };
  page.socket.serverSend(updateEvent(request_id, "create_task", {
    task_id: 5, title: "Phone Sam", due_at_utc: "", status: "📅 Task deadline updated",
    undo: { before: { ...task, title: "Call Sam" }, after: { ...task, title: "Phone Sam" } },
  }));

  assert.match(undoCard(page).querySelector(".pending-label").textContent, /^Task deadline updated$/);
  assert.match(undoCard(page).querySelector(".pending-before").textContent, /Was\s*Call Sam/);
  page.click(undoButton(page));
  await tick(20);
  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual([put.section, put.id, put.body.title, put.body.due_at_local], ["tasks", 5, "Call Sam", ""]);
});

test("tasks a bulk rerun revised are listed as updated and can be undone", async () => {
  const result = bulkResult(["New one"]);
  const task = { legacy_due_date: "", timezone: "UTC", due_at_utc: "" };
  result.updated = [{
    position: 2, task_id: 9, title: "Pay rent today", due_at_local_display: "",
    undo: { before: { ...task, title: "Pay rent" }, after: { ...task, title: "Pay rent today" } },
  }];
  result.updated_count = 1;
  const page = await bulkLibraryPage(result);

  const text = page.$(".task-summary").textContent;
  assert.match(page.$(".task-summary .pending-title").textContent, /1 task added, 1 updated/);
  assert.ok(text.includes("Updated") && text.includes("Pay rent today"));
  page.click(summaryButtons(page, "Undo")[1]);
  await tick(20);
  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual([put.section, put.id, put.body.title], ["tasks", 9, "Pay rent"]);
  assert.ok(!page.db.library.sent.some((s) => s.method === "DELETE"));
  assert.match(page.$$(".task-summary li")[1].textContent, /Change undone/);
});

test("a failed undo says why and can be tried again", async () => {
  const page = await boot({ db: libraryDb({ writeError: [{ detail: "Service temporarily unavailable." }, 503] }) });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));

  page.click(undoButton(page));
  await tick(20);
  assert.match(undoCard(page).querySelector(".pending-error").textContent, /temporarily unavailable/);

  delete page.db.library.writeError;
  page.click(undoButton(page));
  await tick(20);
  assert.match(undoCard(page).textContent, /Change undone/);
  assert.equal(undoCard(page).querySelector(".pending-error"), null);
});

test("undoing a change to an item deleted since says so", async () => {
  const page = await boot({ db: libraryDb({ writeError: [{ detail: "Note not found." }, 404] }) });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  page.click(undoButton(page));
  await tick(20);
  assert.match(undoCard(page).querySelector(".pending-error").textContent, /deleted since/);
  assert.equal(undoButton(page), undefined);
});

test("an update without an undo shows no card", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page);
  const { undo, ...plain } = NOTE_UPDATE;
  page.socket.serverSend(updateEvent(request_id, "update_note", plain));
  page.socket.serverSend(updateEvent(request_id, "update_note", { ...NOTE_UPDATE, status: "something else" }, 1));
  assert.equal(undoCard(page), null);
  assert.equal(page.$(".tool-results"), null);
});

test("an undo reloads the open sidebar list", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  await act(() => page.store.actions.openSection("notes"));
  await tick(20);
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  page.click(undoButton(page));
  await tick(20);
  assert.ok(page.db.calls.filter((c) => c.startsWith("GET /api/notes")).length >= 2);
});

// ---------- The sidebar library (UI) ----------

const tab = (page, label) => page.$$("#library-tabs [role=tab]").find((t) => t.getAttribute("aria-label") === label);
async function openTab(page, label) {
  page.click(tab(page, label));
  await tick(20);
}

test("sidebar shows the library tabs and switches to notes", async () => {
  const page = await boot({ db: libraryDb() });
  assert.deepEqual(page.$$("#library-tabs [role=tab]").map((t) => t.getAttribute("aria-label")),
    ["Chats", "Notes", "Tasks", "Journal", "Trackers", "Memories"]);
  assert.equal(tab(page, "Chats").getAttribute("aria-selected"), "true");
  assert.ok(page.$("#conversations"));

  await openTab(page, "Notes");

  assert.equal(tab(page, "Notes").getAttribute("aria-selected"), "true");
  assert.match(page.$("#library-panel .library-heading").textContent, /Notes\s*3/);
  assert.deepEqual(page.$$("#library-panel .library-item-title").map((t) => t.textContent), ["Groceries", "Book ideas", "Wifi"]);
  assert.equal(page.$("#conversations"), null);
});

test("arrow keys move between library tabs", async () => {
  const page = await boot({ db: libraryDb() });
  act(() => tab(page, "Chats").focus());
  fireEvent.keyDown(tab(page, "Chats"), { key: "ArrowRight" });
  await tick(20);
  assert.equal(document.activeElement, tab(page, "Notes"));
  assert.equal(page.store.state.library.section, "notes");
  fireEvent.keyDown(tab(page, "Notes"), { key: "ArrowLeft" });
  fireEvent.keyDown(tab(page, "Chats"), { key: "ArrowLeft" });
  await tick(20);
  assert.equal(document.activeElement, tab(page, "Memories"), "wraps around");
  assert.equal(tab(page, "Memories").tabIndex, 0);
  assert.equal(tab(page, "Notes").tabIndex, -1);
});

test("notes list shows more when total exceeds the page", async () => {
  const many = Array.from({ length: 25 }, (_, i) => ({ note_id: 100 - i, title: `Note ${i}`, content: "x", created_at: "2026-12-01 10:00:00" }));
  const page = await boot({ db: libraryDb({ notes: many }) });
  await openTab(page, "Notes");
  assert.equal(page.$$("#library-panel .library-item").length, 20);

  page.click(page.$("#library-panel .library-more"));
  await tick(20);

  assert.ok(page.db.calls.includes("GET /api/notes?limit=20&offset=20"));
  assert.equal(page.$$("#library-panel .library-item").length, 25);
  assert.equal(page.$("#library-panel .library-more"), null);
});

test("expanding a note shows its content as markdown", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Notes");
  const toggle = page.$("#library-panel .library-item-toggle");
  assert.equal(toggle.getAttribute("aria-expanded"), "false");

  page.click(toggle);

  assert.equal(toggle.getAttribute("aria-expanded"), "true");
  assert.equal(page.$("#library-panel .library-item-body strong").textContent, "eggs");
});

test("deleting a note from the sidebar asks first", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Notes");
  page.click(page.$("#library-panel [aria-label='Delete Groceries']"));
  page.click(page.$(".dialog .confirm"));
  await tick(20);
  assert.deepEqual(page.$$("#library-panel .library-item-title").map((t) => t.textContent), ["Book ideas", "Wifi"]);
});

test("editing a note from the sidebar", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Notes");
  page.click(page.$("#library-panel .library-item-toggle"));
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Edit"));
  assert.equal(page.$("#library-panel input[name=title]").value, "Groceries");
  fireEvent.change(page.$("#library-panel textarea[name=content]"), { target: { value: "Milk and **bread**" } });
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Save changes"));
  await tick(20);

  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual(put.body, { title: "Groceries", content: "Milk and **bread**" });
  assert.equal(page.$("#library-panel textarea[name=content]"), null, "the editor closes");
  assert.equal(page.$("#library-panel .library-item-body strong").textContent, "bread");
});

test("editing a memory from the sidebar", async () => {
  const page = await boot({ db: libraryDb({ memories: [{ memory_id: 3, title: "Diet", content: "Vegetarian", created_at: "2026-12-01 10:00:00" }] }) });
  await openTab(page, "Memories");
  page.click(page.$("#library-panel .library-item-toggle"));
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Edit"));
  fireEvent.change(page.$("#library-panel input[name=title]"), { target: { value: "Food" } });
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Save changes"));
  await tick(20);

  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual([put.section, put.id, put.body], ["memories", 3, { title: "Food", content: "Vegetarian" }]);
  assert.equal(page.$("#library-panel .library-item-title").textContent, "Food");
});

const taskChips = (page, scope = "#library-panel") =>
  page.$$(`${scope} .news-chip`).map((c) => c.textContent);
const chooseTaskChip = (page, label, scope = "#library-panel") =>
  page.click(page.$$(`${scope} .news-chip`).find((c) => c.textContent.startsWith(label)));

test("ticking a task completes it", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Tasks");
  assert.deepEqual(taskChips(page), ["Pending 1", "Completed 1", "All 2"]);
  const box = page.$("#library-panel input[type=checkbox][aria-label='Call mum']");
  assert.equal(box.checked, false);
  page.db.library.tasks[0].completed = true; // what the server holds afterwards

  page.click(box);
  await tick(20);

  assert.ok(page.db.library.sent.some((s) => s.complete && s.id === 5));
  assert.deepEqual(taskChips(page), ["Pending 0", "Completed 2", "All 2"]);
  assert.match(page.$("#library-panel").textContent, /No pending tasks\./);
});

test("unticking a done task opens it again", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Tasks");
  chooseTaskChip(page, "Completed");
  const box = page.$("#library-panel input[type=checkbox][aria-label='Pay rent']");
  assert.equal(box.checked, true);
  assert.equal(box.disabled, false, "a done task can be unticked");
  page.db.library.tasks[1].completed = false; // what the server holds afterwards

  page.click(box);
  await tick(20);

  const sent = page.db.library.sent.filter((s) => s.reopen);
  assert.deepEqual(sent.map((s) => [s.method, s.id]), [["POST", 4]]);
  assert.ok(sent[0].body.idempotency_key);
  chooseTaskChip(page, "Pending");
  assert.equal(page.$("#library-panel input[type=checkbox][aria-label='Pay rent']").checked, false);
});

test("a ticked task shows done at once, before the server answers, with no list reload", async () => {
  const save = deferred();
  const page = await boot({ db: libraryDb(), holds: { "/api/tasks/5/complete": save.promise } });
  await tick(20);
  await openTab(page, "Tasks");
  const loads = libraryCalls(page, "GET /api/tasks").length;
  chooseTaskChip(page, "All");

  page.click(page.$("#library-panel input[type=checkbox][aria-label='Call mum']"));
  await tick(5);
  const box = page.$("#library-panel input[type=checkbox][aria-label='Call mum']");
  assert.equal(box.checked, true, "ticked before the reply");
  assert.equal(box.disabled, false, "not greyed out while saving");
  // Another task can be ticked while the first save is in flight.
  page.click(page.$("#library-panel input[type=checkbox][aria-label='Pay rent']"));
  await tick(5);
  assert.equal(page.$("#library-panel input[type=checkbox][aria-label='Pay rent']").checked, false);

  save.release();
  await tick(20);
  assert.equal(page.$("#library-panel input[type=checkbox][aria-label='Call mum']").checked, true);
  assert.equal(libraryCalls(page, "GET /api/tasks").length, loads, "no reload after a tick");
});

test("a tick the server refuses goes back and shows the error", async () => {
  const page = await boot({ db: libraryDb({ writeError: [{ detail: "Service temporarily unavailable." }, 503] }) });
  await openTab(page, "Tasks");

  page.click(page.$("#library-panel input[type=checkbox][aria-label='Call mum']"));
  await tick(20);

  assert.equal(page.$("#library-panel input[type=checkbox][aria-label='Call mum']").checked, false);
  assert.equal(page.store.state.library.tasks.error, "Service temporarily unavailable.");
});

/** Open a task in the sidebar and press its Edit. */
async function openTask(page, title) {
  const row = page.$$("#library-panel .library-item").find((r) => r.querySelector(".library-item-title")?.textContent === title);
  if (!row.classList.contains("open")) page.click(row.querySelector(".library-item-toggle"));
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Edit"));
  await tick(5);
}

test("a tracker row says what the amount was for", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Trackers");
  assert.deepEqual(page.$$("#library-panel .library-item-title").map((t) => t.textContent),
    ["5 km, 28 min", "3 km · hill"]);
});

test("every sidebar section has the trash on the row and only Edit inside", async () => {
  const page = await boot({ db: libraryDb({ memories: [{ memory_id: 3, title: "Diet", content: "Veg", created_at: "c" }] }) });
  for (const [tab, title] of [["Notes", "Groceries"], ["Tasks", "Call mum"], ["Journal", "River walk"],
    ["Trackers", "5 km, 28 min"], ["Memories", "Diet"]]) {
    await openTab(page, tab);
    const row = page.$$("#library-panel .library-item").find((r) => r.querySelector(".library-item-title")?.textContent === title);
    assert.ok(row, `${tab}: ${title}`);
    assert.ok(row.querySelector(":scope > .library-item-row .library-item-delete"), `${tab} has a trash on the row`);
    page.click(row.querySelector(".library-item-toggle"));
    const inside = [...row.querySelectorAll(".library-item-body button")].map((b) => b.textContent);
    assert.deepEqual(inside, ["Edit"], `${tab} has only Edit inside`);
  }
});

test("clicking a task's title opens it instead of ticking it", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Tasks");
  const row = page.$$("#library-panel .library-item")[0];
  page.click(row.querySelector(".library-item-toggle"));
  await tick(20);
  assert.equal(page.db.library.sent, undefined, "nothing sent");
  assert.equal(row.querySelector("input[type=checkbox]").checked, false);
  assert.ok(row.classList.contains("open"));
});

test("deleting a journal entry from its row asks first and sends the version", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Journal");
  page.click(page.$("#library-panel [aria-label='Delete River walk']"));
  page.click(page.$(".dialog .confirm"));
  await tick(20);
  const sent = page.db.library.sent[0];
  assert.deepEqual([sent.method, sent.section, sent.id, sent.query], ["DELETE", "journal", 3, "?version=j3"]);
});

test("task edit sends the title, and the deadline only when it changed", async () => {
  const page = await boot({ db: libraryDb() });
  await act(() => page.store.actions.openSection("tasks"));
  await tick(20);
  act(() => page.store.actions.editLibraryItem("tasks", 5));

  await act(() => page.store.actions.saveLibraryEdit("tasks", 5, { title: " Call mum and dad " }));
  await tick(20);
  await act(() => page.store.actions.saveLibraryEdit("tasks", 5, { title: "Call mum", due_at_local: "" }));
  await tick(20);

  const [rename, clear] = page.db.library.sent.filter((s) => s.method === "PUT");
  assert.equal(rename.body.title, "Call mum and dad");
  assert.ok(!("due_at_local" in rename.body), "an untouched deadline is not sent");
  assert.ok(rename.body.idempotency_key);
  assert.equal(clear.body.due_at_local, "", "an emptied deadline clears it");
  assert.notEqual(rename.body.idempotency_key, clear.body.idempotency_key);
  assert.equal(page.store.state.library.tasks.items[0].title, "Call mum");
});

test("a blank task title is not sent", async () => {
  const page = await boot({ db: libraryDb() });
  await act(() => page.store.actions.openSection("tasks"));
  await tick(20);
  act(() => page.store.actions.editLibraryItem("tasks", 5));
  await act(() => page.store.actions.saveLibraryEdit("tasks", 5, { title: "  " }));

  assert.equal(page.db.library.sent, undefined);
  assert.match(page.store.state.library.tasks.editError, /cannot be blank/);
});

test("editing a task's title and deadline from the sidebar", async () => {
  const due = new Date(2099, 0, 7, 17, 0); // local time
  // No stored zone: shown in the browser's time, as the editor fills it in.
  const page = await boot({ db: libraryDb({ tasks: [{ ...TASKS[0], timezone: "", due_at_utc: due.toISOString() }] }) });
  await openTab(page, "Tasks");
  await openTask(page, "Call mum");
  assert.equal(page.$("#library-panel input[name=title]").value, "Call mum");
  assert.equal(page.$("#library-panel input[name=due_at_local]").value, "2099-01-07T17:00");

  fireEvent.change(page.$("#library-panel input[name=title]"), { target: { value: "Call dad" } });
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Save changes"));
  await tick(20);
  let put = page.db.library.sent.at(-1);
  assert.equal(put.body.title, "Call dad");
  assert.ok(!("due_at_local" in put.body));
  assert.equal(page.$("#library-panel input[name=title]"), null, "the editor closes");
  assert.equal(page.$("#library-panel .library-item-title").textContent, "Call dad");

  await openTask(page, "Call dad");
  fireEvent.change(page.$("#library-panel input[name=due_at_local]"), { target: { value: "2099-01-08T09:30" } });
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Save changes"));
  await tick(20);
  put = page.db.library.sent.at(-1);
  assert.equal(put.body.due_at_local, "2099-01-08T09:30");
  assert.match(page.$("#library-panel .due").textContent, /8 Jan 2099, 9:30 am/);
});

test("cancelling a task edit changes nothing", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Tasks");
  await openTask(page, "Call mum");
  fireEvent.change(page.$("#library-panel input[name=title]"), { target: { value: "Nope" } });
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Cancel"));

  assert.equal(page.db.library.sent, undefined);
  assert.equal(page.$("#library-panel input[name=title]"), null);
  assert.equal(page.$("#library-panel .library-item-title").textContent, "Call mum");
});

test("an overdue task says so", async () => {
  const past = new Date(Date.now() - 86400000).toISOString();
  const page = await boot({ db: libraryDb({ tasks: [{ ...TASKS[0], due_at_utc: past }] }) });
  await openTab(page, "Tasks");
  assert.match(page.$("#library-panel .due.overdue").textContent, /Overdue/);
});

test("a task's added day is read as UTC and shown in its own timezone", () => {
  const year = new Date().getFullYear();
  assert.match(addedText({ created_at: `${year}-06-15 10:00:00`, timezone: "UTC" }), /^\w{3} 15 Jun$/);
  assert.match(addedText({ created_at: "2020-06-15 10:00:00", timezone: "UTC" }), /15 Jun 2020$/);
  // 23:30 UTC is already the next morning in Kathmandu (+05:45).
  assert.match(addedText({ created_at: `${year}-12-21 23:30:00`, timezone: "Asia/Kathmandu" }), /22 Dec/);
  assert.match(addedText({ created_at: `${year}-12-21 23:30:00`, timezone: "UTC" }), /21 Dec/);
  assert.match(addedText({ created_at: `${year}-12-21 23:30:00`, timezone: "Not/AZone" }), /Dec/);
  for (const created_at of ["c", "", undefined]) {
    assert.equal(addedText({ created_at, timezone: "UTC" }), "");
  }
});

test("every task row says when it was added, with or without a deadline", async () => {
  const year = new Date().getFullYear();
  const tasks = [
    { ...TASKS[0], task_id: 5, title: "Call mum", created_at: `${year}-06-15 10:00:00` },
    { ...TASKS[0], task_id: 6, title: "Pay bills", created_at: `${year}-06-16 10:00:00`,
      due_at_utc: new Date(Date.now() - 86400000).toISOString() },
    { ...TASKS[1], task_id: 4, title: "Pay rent", created_at: `${year}-06-14 10:00:00` },
    { ...TASKS[0], task_id: 7, title: "Odd row", created_at: "c" },
  ];
  const page = await boot({ db: libraryDb({ tasks }) });
  await openTab(page, "Tasks");
  chooseTaskChip(page, "All", "#library-panel");
  const row = (title) => page.$$("#library-panel .library-item")
    .find((li) => li.querySelector(".library-item-title").textContent === title);
  assert.match(row("Call mum").querySelector(".library-date").textContent, /^Added \w{3} 15 Jun$/);
  assert.equal(row("Call mum").querySelector(".due"), null);
  assert.match(row("Pay bills").querySelector(".library-date").textContent, /^Added \w{3} 16 Jun$/);
  assert.match(row("Pay bills").querySelector(".due.overdue").textContent, /Overdue/);
  assert.match(row("Pay rent").querySelector(".library-date").textContent, /Added/); // done: still shown
  assert.equal(row("Odd row").querySelector(".library-date"), null);
});

test("the tasks card in a reply shows the added day too", async () => {
  const year = new Date().getFullYear();
  const db = libraryDb({ tasks: [{ ...TASKS[0], created_at: `${year}-06-15 10:00:00` }] });
  db.messages[1] = [
    { message_id: 1, role: "user", content: "show my tasks" },
    { message_id: 2, role: "assistant", content: "You have 1 pending task.\n\n[[tasks:pending]]" },
  ];
  const page = await boot({ db });
  await tick(20);
  await page.open("Chat A");
  await tick(30);
  assert.match(page.$(".tasks-card .library-date").textContent, /^Added \w{3} 15 Jun$/);
});

test("journal entries group by month", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Journal");
  assert.deepEqual(page.$$("#library-panel .library-group").map((h) => h.textContent), ["December 2026", "November 2026"]);
  assert.equal(page.$("#library-panel .journal-day-number").textContent, "5");
});

test("editing a journal entry from the sidebar", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Journal");
  page.click(page.$("#library-panel .library-item-toggle"));
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Edit"));
  const title = page.$("#library-panel input[name=title]");
  fireEvent.change(title, { target: { value: "River walk at dawn" } });
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Save changes"));
  await tick(20);

  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.equal(put.body.fields.title, "River walk at dawn");
  assert.deepEqual(put.body.fields.tags, ["walk"]);
  assert.equal(put.body.version, "j3");
  assert.equal(page.$("#library-panel input[name=title]"), null, "the editor closes");
  assert.match(page.$("#library-panel .library-item-title").textContent, /River walk at dawn/);
});

test("editing a tracker record sends numbers", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Trackers");
  page.click(page.$("#library-panel .library-item-toggle"));
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Edit"));
  fireEvent.change(page.$("#library-panel input[name=amount-km]"), { target: { value: "5.5" } });
  page.click(page.$$("#library-panel button").find((b) => b.textContent === "Save changes"));
  await tick(20);

  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual(put.body.fields.amounts, [{ unit: "km", amount: 5.5 }, { unit: "min", amount: 28 }]);
});

test("trackers show month totals", async () => {
  const page = await boot({ db: libraryDb() });
  await openTab(page, "Trackers");
  const month = page.$("#library-panel .tracker-month").textContent;
  assert.match(month, /December/);
  assert.match(month, /8 km/);
  assert.match(month, /28 min/);
  assert.match(page.$("#library-panel .library-item-title").textContent, /5 km, 28 min/);
});

test("empty sections invite the user", async () => {
  const page = await boot({ db: libraryDb({ notes: [], memories: [], tasks: [], journal: [], records: [] }) });
  const expected = {
    Notes: "No notes yet. Ask Luma to save one.",
    Tasks: "No tasks yet. Ask Luma to remind you of something.",
    Journal: "No journal entries yet. Tell Luma about your day.",
    Trackers: "Nothing tracked yet. Tell Luma something like “ran 5 km”.",
    Memories: "Luma remembers things only when you ask it to.",
  };
  for (const [label, text] of Object.entries(expected)) {
    await openTab(page, label);
    assert.equal(page.$("#library-panel .library-empty").textContent, text);
  }
});

test("open tasks are sorted by due date, undated last", async () => {
  const at = (days) => new Date(Date.now() + days * 86400000).toISOString();
  const tasks = [
    { ...TASKS[0], task_id: 1, title: "Later", due_at_utc: at(5) },
    { ...TASKS[0], task_id: 2, title: "Undated", due_at_utc: "" },
    { ...TASKS[0], task_id: 3, title: "Overdue", due_at_utc: at(-1) },
    { ...TASKS[0], task_id: 4, title: "Soon", due_at_utc: at(1) },
  ];
  const page = await boot({ db: libraryDb({ tasks }) });
  await openTab(page, "Tasks");
  assert.deepEqual(page.$$("#library-panel .library-item-title").map((t) => t.textContent),
    ["Overdue", "Soon", "Later", "Undated"]);
  const groups = page.$$("#library-panel .library-group").map((h) => h.textContent);
  assert.equal(groups[0], "Overdue");
  assert.equal(groups.at(-1), "No deadline");
  assert.doesNotMatch(page.$("#library-panel .due").textContent, /^Overdue: \w+,/);
});


// ---------- The sidebar library: review fixes ----------

test("confirming a delete-all trackers card reloads the open trackers list", async () => {
  const page = await boot({ db: libraryDb() });
  page.db.clearCards = { 1: [{ action: "clear_trackers", scope: "", count: 2 }] };
  await page.open("Chat A");
  await act(() => page.store.actions.openSection("trackers"));
  await tick(20);
  page.db.library.records = [];

  page.click(page.$$(".clear-card button").find((b) => b.textContent === "Delete all"));
  await tick(20);

  assert.equal(page.db.calls.filter((c) => c.startsWith("GET /api/trackers")).length, 2);
  assert.deepEqual(page.store.state.library.trackers.items, []);
});

test("delete-all cards for memories and the journal say what they delete and reload the list", async () => {
  const page = await boot({ db: libraryDb({ memories: [{ memory_id: 3, title: "Diet", content: "Veg", created_at: "c" }] }) });
  page.db.clearCards = { 1: [
    { action: "clear_journal", scope: "", count: 2 },
    { action: "clear_memories", scope: "", count: 1 },
  ] };
  await page.open("Chat A");
  const titles = page.$$(".clear-card .pending-title").map((t) => t.textContent);
  assert.deepEqual(titles, ["Delete all 2 journal entries?", "Delete all 1 memory?"]);

  await act(() => page.store.actions.openSection("journal"));
  await tick(20);
  page.click(page.$$(".clear-card button").find((b) => b.textContent === "Delete all"));
  await tick(20);
  assert.deepEqual(page.db.clearSent[0], { method: "POST", chat: 1, action: "clear_journal" });
  assert.equal(page.db.calls.filter((c) => c.startsWith("GET /api/journal")).length, 2);
});

test("a single delete card names its item, deletes it on Delete and reloads the list", async () => {
  const page = await boot({ db: libraryDb() });
  page.db.clearCards = { 1: [
    { action: "delete_note", scope: "7", count: 1, title: "Groceries" },
    { action: "delete_note", scope: "6", count: 1, title: "Book ideas" },
  ] };
  await page.open("Chat A");
  const cards = page.$$(".clear-card");
  assert.equal(cards.length, 2, "two notes, two cards");
  assert.match(cards[0].querySelector(".pending-label").textContent, /Delete note/);
  assert.equal(cards[0].querySelector(".pending-title").textContent, "Delete note “Groceries”?");
  assert.deepEqual([...cards[0].querySelectorAll("button")].map((b) => b.textContent), ["Delete", "Keep"]);

  await act(() => page.store.actions.openSection("notes"));
  await tick(20);
  page.click([...cards[0].querySelectorAll("button")].find((b) => b.textContent === "Delete"));
  await tick(20);
  assert.deepEqual(page.db.clearSent[0], { method: "POST", chat: 1, action: "delete_note", scope: "7" });
  assert.match(page.$$(".clear-card")[0].querySelector(".pending-label").textContent, /Note deleted/);
  assert.equal(page.db.calls.filter((c) => c.startsWith("GET /api/notes")).length, 2);

  page.click([...page.$$(".clear-card")[1].querySelectorAll("button")].find((b) => b.textContent === "Keep"));
  await tick(20);
  assert.deepEqual(page.db.clearSent[1], { method: "DELETE", chat: 1, action: "delete_note", scope: "6" });
  assert.equal(page.$$(".clear-card").length, 1, "Keep removes only that card");
});

test("task and memory delete cards say what they are", async () => {
  const page = await boot({ db: libraryDb() });
  page.db.clearCards = { 1: [
    { action: "delete_task", scope: "5", count: 1, title: "Call mum" },
    { action: "delete_memory", scope: "3", count: 1, title: "Diet" },
  ] };
  await page.open("Chat A");
  assert.deepEqual(page.$$(".clear-card .pending-title").map((t) => t.textContent),
    ["Delete task “Call mum”?", "Delete memory “Diet”?"]);
});

test("clear tools for memories and the journal reload their sidebar lists", () => {
  assert.equal(SECTION_FOR_TOOL.clear_memories, "memories");
  assert.equal(SECTION_FOR_TOOL.clear_journal, "journal");
});

test("a typed yes to a journal card reloads the journal list", async () => {
  const page = await boot({ db: libraryDb() });
  page.db.journalDrafts = { 1: [{ proposal_id: "p7", action: "create", entry_id: 0, title: "New", content: "x", event_date: "2026-12-04", category: "work", tags: [], before: null }] };
  await page.open("Chat A");
  await act(() => page.store.actions.openSection("journal"));
  await tick(20);

  await page.send("yes");
  const { request_id } = page.socket.sentOfType("message")[0];
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);

  assert.equal(page.db.calls.filter((c) => c.startsWith("GET /api/journal")).length, 2);
});

test("a reply with no journal card pending does not reload the journal", async () => {
  const page = await boot({ db: libraryDb() });
  await page.open("Chat A");
  await act(() => page.store.actions.openSection("journal"));
  await tick(20);
  await page.send("hello");
  const { request_id } = page.socket.sentOfType("message")[0];
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(20);
  assert.equal(page.db.calls.filter((c) => c.startsWith("GET /api/journal")).length, 1);
});

test("a stale edit reloads the section, closes the editor and says why", async () => {
  const page = await boot({ db: libraryDb() });
  await act(() => page.store.actions.openSection("journal"));
  await tick(20);
  act(() => page.store.actions.editLibraryItem("journal", 3));
  page.db.library.writeError = [{ detail: "This entry changed since you opened it. The list now shows the latest version." }, 409];
  page.db.library.journal[0] = { ...page.db.library.journal[0], title: "Changed elsewhere", version: "j3b" };

  await act(() => page.store.actions.saveLibraryEdit("journal", 3, { ...ENTRIES[0] }));
  await tick(20);

  const journal = page.store.state.library.journal;
  assert.equal(journal.editing, null);
  assert.match(journal.notice, /latest version/);
  assert.equal(journal.items[0].title, "Changed elsewhere");
  assert.equal(journal.items[0].version, "j3b");
});

test("trackers show more beyond the first page", async () => {
  const many = Array.from({ length: 25 }, (_, i) => ({ ...RECORDS[0], record_id: 100 - i }));
  const page = await boot({ db: libraryDb({ records: many }) });
  await openTab(page, "Trackers");
  assert.match(page.$("#library-panel .library-heading").textContent, /25/);
  assert.equal(page.$$("#library-panel .library-item").length, 20);
  page.click(page.$("#library-panel .library-more"));
  await tick(20);
  assert.ok(page.db.calls.includes("GET /api/trackers?limit=20&offset=20"));
  assert.equal(page.$$("#library-panel .library-item").length, 25);
});

// ---------- Lasting change cards under a saved reply ----------

const chatWithChangeCard = () => {
  const db = libraryDb();
  const created_at = new Date().toISOString();
  db.messages[1] = [
    { message_id: 10, conversation_id: 1, role: "user", content: "add eggs", created_at },
    {
      message_id: 11, conversation_id: 1, role: "assistant", content: "Added eggs.", created_at,
      change_cards: [{ tool: "update_note", result: structuredClone(NOTE_UPDATE) }],
    },
  ];
  return db;
};

test("a reply's change card is still there after a reload", async () => {
  const page = await boot({ db: chatWithChangeCard() });
  await page.open("Chat A");
  await tick(20);
  assert.equal(page.$$(".undo-card").length, 1);
  assert.match(undoCard(page).querySelector(".pending-label").textContent, /Note updated/);
  assert.match(undoCard(page).querySelector(".pending-text").textContent, /Milk and eggs/);
});

test("a reply that finished while the page was closed shows its change card", async () => {
  const page = await boot({ db: chatWithChangeCard() });
  await page.open("Chat A");
  await tick(20);
  assert.ok(page.$(".message.assistant + .tool-results .undo-card"), "the card sits right under its reply");
  assert.ok(undoButton(page));
});

test("undoing a lasting card writes the old values back", async () => {
  const page = await boot({ db: chatWithChangeCard() });
  await page.open("Chat A");
  await tick(20);
  page.click(undoButton(page));
  await tick(20);
  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual([put.section, put.id, put.body], ["notes", 7, { title: "Groceries", content: "Milk",
    expected: { title: "Groceries", content: "Milk and eggs" } }]);
  assert.match(undoCard(page).querySelector(".pending-label").textContent, /Change undone/);
  assert.equal(undoButton(page), undefined);
});

test("a change shows once after the reply completes", async () => {
  const db = chatWithChangeCard();
  const saved = db.messages[1];
  db.messages[1] = [];
  const page = await boot({ db });
  const request_id = await sendWithReply(page, "add eggs");
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  assert.equal(page.$$(".undo-card").length, 1);
  page.db.messages[1] = saved;
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(30);
  assert.equal(page.$$(".undo-card").length, 1);
});

// ---------- Hand-off from live to lasting cards, and compare-and-set Undo ----------

const TASK_FIELDS = { legacy_due_date: "", timezone: "UTC", due_at_utc: "" };
const BULK_REVISION = {
  position: 2, task_id: 9, title: "Pay rent today", due_at_local_display: "",
  undo: { before: { ...TASK_FIELDS, title: "Pay rent" }, after: { ...TASK_FIELDS, title: "Pay rent today" } },
};
// How the server stores that bulk row as a lasting card (entry minus position).
const bulkRevisionCard = () => {
  const { position, ...entry } = structuredClone(BULK_REVISION);
  return { tool: "update_task", result: { ...entry, status: "📅 Task deadline updated" } };
};
const savedReply = (cards) => [
  { message_id: 10, conversation_id: 1, role: "user", content: "hello", created_at: "c" },
  { message_id: 11, conversation_id: 1, role: "assistant", content: "Done.", created_at: "c", change_cards: cards },
];
const undoButtons = (page) => page.$$("button").filter((b) => b.textContent === "Undo");

test("Stop after an update keeps its change card", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page);
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id });
  await tick(30);
  assert.equal(page.$$(".undo-card").length, 1, "a stopped reply stores no card: the live one stays");
  assert.ok(undoButton(page));
});

test("a bulk revision shows once after the reply completes", async () => {
  const result = bulkResult(["New one"]);
  result.updated = [structuredClone(BULK_REVISION)];
  result.updated_count = 1;
  const page = await bulkLibraryPage(result);
  page.db.messages[1] = savedReply([bulkRevisionCard()]);
  const { request_id } = page.socket.sentOfType("message").at(-1);
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(30);
  assert.equal(undoButtons(page).length, 2, "the added task's Undo and the lasting card's");
  assert.doesNotMatch(page.$(".task-summary").textContent, /Pay rent today/);
  assert.equal(page.$$(".undo-card").length, 1);
});

test("a bulk summary left with no rows goes once its revision is stored", async () => {
  const result = { ...bulkResult([]), updated: [structuredClone(BULK_REVISION)], updated_count: 1,
    status: "📅 Task deadline updated" };
  const page = await bulkLibraryPage(result);
  assert.ok(page.$(".task-summary"));
  page.db.messages[1] = savedReply([bulkRevisionCard()]);
  const { request_id } = page.socket.sentOfType("message").at(-1);
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(30);
  // assert.ok, not equal(el, null): a failing equal would print the whole DOM node.
  assert.ok(!page.$(".task-summary"), "the empty summary is gone");
  assert.equal(undoButtons(page).length, 1);
});

test("a saved change's card is drawn where the live one was, so it does not move", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page, "add eggs");
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  const place = () => undoCard(page).closest(".tool-results").parentElement.id;
  assert.equal(place(), "thread");
  page.db.messages[1] = savedReply([{ tool: "update_note", result: structuredClone(NOTE_UPDATE) }]);
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(30);
  assert.equal(page.$$('[aria-label="Changes"] .undo-card').length, 1);
  assert.equal(place(), "thread");
});

test("a live card the server did not store stays after the reply completes", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page);
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  page.db.messages[1] = savedReply([]);
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(30);
  assert.equal(page.$$(".undo-card").length, 1);
  assert.ok(undoButton(page));
});

test("a live card stays when the stored card holds another change", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page);
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  const other = structuredClone(NOTE_UPDATE);
  other.undo.after.content = "Milk, eggs and bread";
  page.db.messages[1] = savedReply([{ tool: "update_note", result: other }]);
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(30);
  assert.equal(page.$$(".undo-card").length, 2);
});

test("a failed reload after the reply keeps the live card", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendInChatA(page);
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  page.db.messages[1] = savedReply([{ tool: "update_note", result: structuredClone(NOTE_UPDATE) }]);
  page.db.failLoad = true;
  page.socket.serverSend({ type: "complete", conversation_id: 1, request_id });
  await tick(30);
  assert.equal(page.$$(".undo-card").length, 1);
  assert.ok(undoButton(page));
});

test("an undo sends the values it expects the item to hold", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  page.click(undoButton(page));
  await tick(20);
  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual(put.body.expected, { title: "Groceries", content: "Milk and eggs" });
});

test("a task undo sends the deadline fields it expects", async () => {
  const page = await boot({ db: libraryDb() });
  const request_id = await sendWithReply(page);
  const task = { title: "Call mum", legacy_due_date: "", timezone: "UTC" };
  page.socket.serverSend(updateEvent(request_id, "update_task", {
    task_id: 5, title: "Call mum", due_at_utc: "2099-01-08T04:00:00Z", status: "📅 Task deadline updated",
    undo: { before: { ...task, due_at_utc: "" }, after: { ...task, due_at_utc: "2099-01-08T04:00:00Z" } },
  }));
  page.click(undoButton(page));
  await tick(20);
  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual(put.body.expected,
    { title: "Call mum", due_at_utc: "2099-01-08T04:00:00Z", legacy_due_date: "" });
});

const CHANGED = [{ detail: "It was changed since, so it was not undone." }, 409];

test("undoing a change the user changed since says so and offers no Undo", async () => {
  const page = await boot({ db: libraryDb({ writeError: CHANGED }) });
  const request_id = await sendWithReply(page);
  page.socket.serverSend(updateEvent(request_id, "update_note", NOTE_UPDATE));
  page.click(undoButton(page));
  await tick(20);
  assert.match(undoCard(page).querySelector(".pending-error").textContent, /changed since/);
  assert.ok(!undoButton(page), "no Undo button");
  assert.doesNotMatch(undoCard(page).textContent, /Change undone/);
});

test("a lasting card whose item changed since says so and offers no Undo", async () => {
  const db = chatWithChangeCard();
  db.library.writeError = CHANGED;
  const page = await boot({ db });
  await page.open("Chat A");
  await tick(20);
  page.click(undoButton(page));
  await tick(20);
  assert.match(undoCard(page).querySelector(".pending-error").textContent, /changed since/);
  assert.ok(!undoButton(page), "no Undo button");
});

test("a bulk revision changed since says so and offers no Undo", async () => {
  const result = { ...bulkResult([]), updated: [structuredClone(BULK_REVISION)], updated_count: 1 };
  const page = await bulkLibraryPage(result, { writeError: CHANGED });
  page.click(summaryButtons(page, "Undo")[0]);
  await tick(20);
  const put = page.db.library.sent.find((s) => s.method === "PUT");
  assert.deepEqual(put.body.expected, { title: "Pay rent today", due_at_utc: "", legacy_due_date: "" });
  assert.match(page.threadText(), /Could not undo task: It was changed since/);
  assert.equal(summaryButtons(page, "Undo").length, 0);
});


// ---------- Books (behind RECORDS_BOOKS_ENABLED) ----------
const bookDraft = (changes = {}) => ({
  proposal_id: "b1", action: "create", title: "Dune", author: "Frank Herbert",
  finished_on: "2026-12-10", rating: 4, ...changes,
});

test("the books tab shows only while books are switched on", async () => {
  const off = await boot();
  await tick(20);
  assert.equal(off.$("#library-tab-books"), null);
  const on = await boot({ db: { ...libraryDb(), books: [{ id: 4, ...bookDraft() }] } });
  await tick(20);
  assert.ok(on.$("#library-tab-books"));
  // Its own icon: the journal's book icon would make two tabs look the same.
  assert.notEqual(on.$("#library-tab-books").innerHTML, on.$("#library-tab-journal").innerHTML);
  await act(() => on.store.actions.openSection("books"));
  await tick(20);
  assert.deepEqual(on.store.state.library.books.items.map((b) => b.title), ["Dune"]);
});

// ---------- News (shown while NEWS_FEEDS is set) ----------
const article = (changes = {}) => ({
  id: 1, title: "Release notes from fastapi: 0.168.1", text: "Fixes dependency caching.",
  url: "https://github.com/fastapi/fastapi/releases/tag/0.168.1",
  published_at: Math.floor(new Date(2026, 11, 14, 12).getTime() / 1000), has_vector: true, ...changes,
});

async function newsPage(news) {
  const page = await boot({ db: { ...libraryDb(), news } });
  await tick(20);
  page.click(page.$("#library-tab-news"));
  await tick(20);
  return page;
}

test("the news tab is its own long bar, apart from the icon row, and only while news is on", async () => {
  const off = await boot();
  await tick(20);
  assert.equal(off.$("#library-tab-news"), null);
  const on = await boot({ db: { ...libraryDb(), news: { articles: [article()] } } });
  await tick(20);
  const bar = on.$("#library-tab-news");
  assert.ok(bar);
  const tabs = bar.previousElementSibling; // this page's icon row (the "off" page is still in the document)
  assert.equal(tabs.id, "library-tabs");
  assert.equal(tabs.querySelector("#library-tab-news"), null); // not one of the icon tabs
  assert.ok(bar.classList.contains("news-bar"));
  assert.match(bar.textContent, /News/); // named in words, on every screen
  assert.equal(bar.getAttribute("aria-pressed"), "false");
  assert.deepEqual([...tabs.querySelectorAll("[role=tab]")].map((t) => t.getAttribute("aria-label")),
    ["Chats", "Notes", "Tasks", "Journal", "Trackers", "Memories"]);
  on.click(bar);
  await tick(20);
  assert.equal(bar.getAttribute("aria-pressed"), "true");
  assert.equal(on.store.state.library.section, "news");
  assert.equal(tabs.querySelector("[aria-selected=true]"), null); // only one place is selected
  on.click(tabs.querySelector("#library-tab-notes"));
  await tick(20);
  assert.equal(bar.getAttribute("aria-pressed"), "false");
});

test("the news list shows a status strip and the newest articles first, with no delete", async () => {
  const page = await newsPage({
    articles: [article({ id: 2, title: "Newer", published_at: 1765700000 }), article({ id: 1, title: "Older" })],
    indexed: 1, last_run: "2026-12-17",
  });
  const strip = page.$("#library-panel .news-status");
  assert.match(strip.textContent, /fastapi\/fastapi/);
  assert.match(strip.textContent, /Last run/);
  assert.match(strip.textContent, /2 stored · 1 indexed/);
  assert.deepEqual(page.$$("#library-panel .library-item-title").map((t) => t.textContent), ["Newer", "Older"]);
  assert.equal(page.$("#library-panel .library-item-delete"), null);
});

test("the status strip names every source, or the one feed an older server names", async () => {
  const two = await newsPage({
    articles: [article()], feed: "fastapi/fastapi and dev.to", feeds: ["fastapi/fastapi", "dev.to"],
  });
  const strip = two.$("#library-panel .news-status");
  assert.match(strip.textContent, /fastapi\/fastapi · dev\.to/);
  assert.doesNotMatch(strip.textContent, /https?:/); // never an address
  assert.doesNotMatch(strip.textContent, / and dev\.to/); // the list is used, not the joined phrase
  document.body.innerHTML = "";
  const old = await newsPage({ articles: [article()], feed: "fastapi/fastapi" });
  assert.match(old.$("#library-panel .news-status").textContent, /^fastapi\/fastapi/);
});

test("an open news row shows plain text and a safe link", async () => {
  const page = await newsPage({
    articles: [article({ text: "<b>bold</b> **x** & more" }),
               article({ id: 2, title: "Bad link", url: "javascript:alert(1)" })],
  });
  const [first, second] = page.$$("#library-panel .library-item");
  page.click(first.querySelector(".library-item-toggle"));
  const body = first.querySelector(".library-item-body");
  assert.equal(body.querySelector("b"), null); // shown literally, not as HTML
  assert.match(body.textContent, /<b>bold<\/b> \*\*x\*\* & more/);
  const link = body.querySelector("a");
  assert.equal(link.getAttribute("href"), "https://github.com/fastapi/fastapi/releases/tag/0.168.1");
  assert.match(link.getAttribute("rel"), /noopener/);
  page.click(second.querySelector(".library-item-toggle"));
  assert.equal(second.querySelector("a"), null);
});

const twoSources = () => [
  article({ id: 1, title: "A post", source: "DEV Community", text: "**Bold** [link](https://x.example) words" }),
  article({ id: 2, title: "A release", source: "Release notes from fastapi" }),
];

test("source chips count and filter the news", async () => {
  const page = await newsPage({ articles: twoSources(), indexed: 2, last_run: "2026-12-17" });
  const chips = () => page.$$("#library-panel .news-chip");
  assert.deepEqual(chips().map((c) => c.textContent), ["All 2", "DEV Community 1", "fastapi 1"]);
  assert.equal(chips()[0].getAttribute("aria-pressed"), "true");
  const strip = page.$("#library-panel .news-status").textContent;
  assert.match(strip, /Last run/);
  assert.match(strip, /2 indexed/);
  assert.doesNotMatch(strip, /stored|fastapi/); // the chips say that
  page.click(chips()[2]);
  await tick(20);
  assert.equal(chips()[2].getAttribute("aria-pressed"), "true");
  assert.deepEqual(page.$$("#library-panel .library-item-title").map((t) => t.textContent), ["A release"]);
  assert.equal(page.$("#library-panel .library-count").textContent, "1");
  page.click(chips()[0]);
  await tick(20);
  assert.equal(page.$$("#library-panel .library-item").length, 2);
});

test("a news row previews its text and names its source", async () => {
  const page = await newsPage({ articles: twoSources() });
  const [post, release] = page.$$("#library-panel .library-item");
  assert.equal(post.querySelector(".library-preview").textContent, "Bold link words");
  assert.match(post.querySelector(".library-date").textContent, /^DEV Community · /);
  assert.match(release.querySelector(".library-date").textContent, /^fastapi · /);
});

test("one source needs no chips", async () => {
  const page = await newsPage({ articles: [article({ source: "DEV Community" })] });
  assert.equal(page.$("#library-panel .news-chip"), null);
  assert.match(page.$("#library-panel .news-status").textContent, /1 stored/);
});

test("a chosen source that is gone falls back to all", async () => {
  const articles = twoSources();
  const page = await newsPage({ articles });
  articles.splice(1, 1); // purged
  page.click(page.$$("#library-panel .news-chip")[2]);
  await tick(40);
  assert.equal(page.store.state.library.news.source, "");
  assert.equal(page.$$("#library-panel .library-item").length, 1);
});

const CITED = 'Parsing is faster [1](https://github.com/a/b/releases/1 "b: 1.0"). '
  + 'A post agrees [2](https://www.dev.to/x/post "Say \\"hi\\""). Again [1](https://github.com/a/b/releases/1 "b: 1.0").';

async function replyPage(content) {
  const page = await boot({ db: {
    ...libraryDb(),
    conversations: [{ conversation_id: 1, title: "Chat A", created_at: "2026-12-18", updated_at: "2026-12-18" }],
    messages: { 1: [{ message_id: 2, conversation_id: 1, role: "assistant", content }] },
  } });
  await tick(20);
  await page.open("Chat A");
  await tick(20);
  return page;
}

test("citations are numbered badges with a Sources pill that lists them", async () => {
  const page = await replyPage(CITED);
  const badges = page.$$(".markdown a.citation");
  assert.deepEqual(badges.map((a) => a.textContent), ["1", "2", "1"]);
  assert.equal(badges[0].getAttribute("aria-label"), "Source 1: b: 1.0");
  assert.equal(badges[0].getAttribute("target"), "_blank");
  const sources = page.$("details.sources");
  assert.equal(sources.open, false); // short until asked for
  assert.equal(sources.querySelector("summary").textContent, "Sources · 2");
  const rows = [...sources.querySelectorAll("li a")];
  assert.deepEqual(rows.map((a) => a.getAttribute("href")),
    ["https://github.com/a/b/releases/1", "https://www.dev.to/x/post"]);
  assert.match(rows[0].textContent, /github\.com.*b: 1\.0/);
  assert.match(rows[1].textContent, /dev\.to.*Say "hi"/);
  assert.doesNotMatch(rows[1].textContent, /www\./);
});

test("a web answer's citations get badges and the pill too", async () => {
  const page = await replyPage('It shipped [1](<https://good.example/a(1)> "Page · 2 Dec 2026") (unconfirmed)');
  assert.equal(page.$(".markdown a.citation").textContent, "1");
  assert.match(page.$("details.sources li a").textContent, /good\.example.*Page · 2 Dec 2026/);
  assert.equal(page.$("details.sources li a").getAttribute("href"), "https://good.example/a(1)");
});

test("the pill itself says how many sources are unconfirmed", async () => {
  const page = await replyPage('A [1](<https://good.example/a> "Page · unconfirmed") '
    + 'B [2](<https://nasa.gov/b> "Other · 7 Dec 2026")');
  assert.equal(page.$("details.sources summary").textContent, "Sources · 2 · 1 unconfirmed");
});

test("ordinary links are not citations and get no pill", async () => {
  const page = await replyPage('See [the docs](https://x.example "Docs") and [1](https://y.example).');
  assert.equal(page.$(".markdown a.citation"), null);
  assert.equal(page.$("details.sources"), null);
});

test("an empty news store says so", async () => {
  const page = await newsPage({ articles: [] });
  assert.match(page.$("#library-panel .library-empty").textContent, /No news fetched yet\./);
  assert.match(page.$("#library-panel .news-status").textContent, /fastapi\/fastapi/);
});

test("a closed book row shows its author and rating, like a journal row its text", async () => {
  const page = await booksPage();
  const row = page.$("#library-panel .library-item");
  const toggle = row.querySelector(".library-item-toggle");
  assert.match(toggle.textContent, /Frank Herbert/);
  assert.match(toggle.textContent, /★★★★☆/);
});

test("each sidebar tab carries its name as text, for screens with no hover", async () => {
  const page = await boot();
  await tick(20);
  const labels = page.$$(".library-tab").map((t) => t.querySelector(".library-tab-label")?.textContent);
  assert.deepEqual(labels, ["Chats", "Notes", "Tasks", "Journal", "Trackers", "Memories"]);
});

test("on touch screens the tabs wrap into a grid, so every name fits", () => {
  // Seen on a phone: one row clipped "Journal", "Trackers" and "Memories".
  const css = readFileSync(`${process.cwd()}/src/index.css`, "utf8");
  const touch = css.slice(css.indexOf("@media (hover: none)", css.indexOf(".library-tab-label")));
  assert.match(touch.slice(0, touch.indexOf("\n}")), /\.library-tabs\s*{[^}]*grid-template-columns:\s*repeat\(4/);
});

test("a book card shows the book and saves once", async () => {
  const page = await boot();
  page.db.bookDrafts = { 1: [bookDraft()] };
  await page.open("Chat A");
  await tick(20);
  const card = page.$(".book-card");
  for (const part of ["Book read", "Dune", "Frank Herbert", "★★★★☆"]) {
    assert.ok(card.textContent.includes(part), part);
  }
  const save = page.$$(".book-card button").find((b) => b.textContent === "Save");
  page.click(save);
  page.click(save);
  await tick(20);
  assert.equal(page.db.bookSent.length, 1);
  assert.deepEqual(page.db.bookSent[0], { id: "b1", body: { decision: "save" } });
  assert.match(page.$(".book-card").textContent, /Saved/);
});

async function booksPage() {
  const page = await boot({ db: { ...libraryDb(), books: [{ id: 4, version: "v4", ...bookDraft() }] } });
  await openTab(page, "Books");
  return page;
}

const libraryButton = (page, text) => page.$$("#library-panel button").find((b) => b.textContent === text);

test("editing a book from the sidebar", async () => {
  const page = await booksPage();
  page.click(page.$("#library-panel .library-item-toggle"));
  page.click(libraryButton(page, "Edit"));
  fireEvent.change(page.$("#library-panel input[name=title]"), { target: { value: "Dune Messiah" } });
  fireEvent.change(page.$("#library-panel select[name=rating]"), { target: { value: "0" } });
  page.click(libraryButton(page, "Save changes"));
  await tick(20);
  assert.deepEqual(page.db.bookWrites[0], {
    method: "PUT", id: 4, query: "", body: {
      fields: { title: "Dune Messiah", author: "Frank Herbert", finished_on: "2026-12-10", rating: 0 },
      version: "v4",
    },
  });
  assert.equal(page.$("#library-panel input[name=title]"), null, "the editor closes");
  assert.match(page.$("#library-panel .library-item-title").textContent, /Dune Messiah/);
});

test("a refused book edit keeps the editor open with the reason", async () => {
  const page = await booksPage();
  page.db.bookWriteError = [{ detail: "A book's date cannot be in the future." }, 400];
  page.click(page.$("#library-panel .library-item-toggle"));
  page.click(libraryButton(page, "Edit"));
  page.click(libraryButton(page, "Save changes"));
  await tick(20);
  assert.equal(page.$("#library-panel .pending-error").textContent, "A book's date cannot be in the future.");
  assert.ok(page.$("#library-panel input[name=title]"), "the editor stays open");
});

test("deleting a book sends its version", async () => {
  const page = await booksPage();
  page.click(page.$("#library-panel [aria-label='Delete Dune']"));
  page.click(page.$(".dialog .confirm"));
  await tick(20);
  assert.deepEqual([page.db.bookWrites[0].method, page.db.bookWrites[0].query], ["DELETE", "?version=v4"]);
});

test("a book card can be edited before saving", async () => {
  const page = await boot();
  page.db.bookDrafts = { 1: [bookDraft()] };
  await page.open("Chat A");
  await tick(20);
  page.click(page.$$(".book-card button").find((b) => b.textContent === "Edit"));
  fireEvent.change(page.$(".book-card input[name=title]"), { target: { value: "Dune Messiah" } });
  page.click(page.$$(".book-card button").find((b) => b.textContent === "Save"));
  await tick(20);
  assert.deepEqual(page.db.bookSent[0].body, {
    decision: "save",
    book_edits: { title: "Dune Messiah", author: "Frank Herbert", finished_on: "2026-12-10", rating: 4 },
  });
});

test("a saved book card shows the edited book", async () => {
  const page = await boot();
  page.db.bookDrafts = { 1: [bookDraft()] };
  await page.open("Chat A");
  await tick(20);
  page.click(page.$$(".book-card button").find((b) => b.textContent === "Edit"));
  assert.equal(page.$(".book-card input[name=author]").maxLength, 120, "records' author limit");
  fireEvent.change(page.$(".book-card input[name=title]"), { target: { value: "Dune Messiah" } });
  page.click(page.$$(".book-card button").find((b) => b.textContent === "Save"));
  await tick(20);
  assert.match(page.$(".book-card").textContent, /Saved/);
  assert.equal(page.$(".book-card .pending-title").textContent, "Dune Messiah");
});

test("a stale book edit reloads the books and says why", async () => {
  const page = await booksPage();
  page.db.bookWriteError = [{ detail: "This book changed since you opened it. The list now shows the latest version." }, 409];
  page.click(page.$("#library-panel .library-item-toggle"));
  page.click(libraryButton(page, "Edit"));
  page.db.books[0] = { ...page.db.books[0], title: "Changed elsewhere", version: "v5" };
  page.click(libraryButton(page, "Save changes"));
  await tick(20);
  const books = page.store.state.library.books;
  assert.equal(books.editing, null);
  assert.match(books.notice, /latest version/);
  assert.deepEqual([books.items[0].title, books.items[0].version], ["Changed elsewhere", "v5"]);
});

test("deleting a book that is already gone drops its row", async () => {
  const page = await booksPage();
  page.db.bookWriteError = [{ detail: "Book not found." }, 404];
  page.click(page.$("#library-panel [aria-label='Delete Dune']"));
  page.click(page.$(".dialog .confirm"));
  await tick(20);
  assert.deepEqual(page.store.state.library.books.items, []);
  assert.equal(page.$("#library-panel [aria-label='Delete Dune']"), null);
});

const bookButton = (page, text) => page.$$(".book-card button").find((b) => b.textContent === text);

test("a book edit card shows what changes and applies it", async () => {
  const page = await boot();
  page.db.bookDrafts = { 1: [bookDraft({
    action: "edit", record_id: 4, rating: 5,
    before: { title: "Dune", author: "Frank Herbert", finished_on: "2026-12-10", rating: 4 },
  })] };
  await page.open("Chat A");
  await tick(20);
  const card = page.$(".book-card");
  assert.match(card.querySelector(".pending-label").textContent, /Change book/);
  assert.equal(card.querySelector(".pending-was").textContent, "★★★★☆");
  assert.ok(bookButton(page, "Keep as is"));
  assert.ok(bookButton(page, "Edit"));
  page.click(bookButton(page, "Apply"));
  await tick(20);
  assert.deepEqual(page.db.bookSent[0], { id: "b1", body: { decision: "save" } });
  assert.match(page.$(".book-card").textContent, /Book updated/);
});

test("a book delete card deletes only on its red button", async () => {
  const page = await boot();
  page.db.bookDrafts = { 1: [bookDraft({ action: "delete", record_id: 4 })] };
  await page.open("Chat A");
  await tick(20);
  const card = page.$(".book-card");
  assert.ok(card.classList.contains("is-removal"));
  assert.match(card.textContent, /Delete book/);
  assert.equal(bookButton(page, "Edit"), undefined);
  assert.ok(bookButton(page, "Keep"));
  const remove = bookButton(page, "Delete book");
  assert.ok(remove.className.includes("danger"));
  page.click(remove);
  await tick(20);
  assert.match(page.$(".book-card").textContent, /Book deleted/);
});

test("book changes from the chat reload the books list", () => {
  for (const tool of ["propose_book_record", "update_book", "delete_book"]) {
    assert.equal(SECTION_FOR_TOOL[tool], "books", tool);
  }
});

test("a refused book save shows why on the card", async () => {
  const page = await boot();
  page.db.bookDrafts = { 1: [bookDraft()] };
  page.db.bookError = "Books are turned off.";
  await page.open("Chat A");
  await tick(20);
  page.click(page.$$(".book-card button").find((b) => b.textContent === "Save"));
  await tick(20);
  assert.equal(page.$(".book-card .pending-error").textContent, "Books are turned off.");
});


test("API requests never use the browser's cache", async () => {
  // A tab reopened with Ctrl+Shift+T once replayed a cached 401 from /api/me.
  const page = await boot();
  await tick(20);
  assert.ok(page.db.cacheModes.length > 0);
  assert.ok(page.db.cacheModes.every((mode) => mode === "no-store"), String(page.db.cacheModes));
});

// ---------- Admin (only for accounts the server marks) ----------
const usageReply = (days) => ({
  days, calls_today: 12, daily_limit: 30, model: "gemini-3.5-flash-lite", cost_usd: 0.0301,
  users: [
    { user_id: 8, username: "ram", created_at: 1_790_000_000, last_seen: Math.floor(Date.now() / 1000),
      messages: 2, model_calls: 5, tokens_in: 95_400, tokens_out: 600, web_searches: 1, cost_usd: 0.0301,
      blocked: false, admin: false },
    { user_id: 7, username: "boss", created_at: 1_790_000_000, last_seen: 0,
      messages: 0, model_calls: 0, tokens_in: 0, tokens_out: 0, web_searches: 0, cost_usd: 0,
      blocked: false, admin: true },
  ],
});

async function adminPage(isAdmin) {
  const page = await boot();
  const real = globalThis.fetch;
  const asked = [];
  const blocked = [];
  const extra = {}; // more of the answer; perUser: per row
  const reply = (body) => Promise.resolve(new Response(JSON.stringify(body),
    { status: 200, headers: { "Content-Type": "application/json" } }));
  vi.stubGlobal("fetch", (path, options) => {
    if (String(path).endsWith("/block")) {
      blocked.push([String(path), JSON.parse(options.body)]);
      return reply({ ok: true });
    }
    if (!String(path).startsWith("/api/admin/usage")) return real(path, options);
    asked.push(String(path));
    const days = Number(new URL(path, "http://t").searchParams.get("days"));
    const body = usageReply(days);
    body.users[0].blocked = blocked.length > 0 && blocked.at(-1)[1].blocked;
    const { perUser = [], ...rest } = extra;
    Object.assign(body, rest);
    perUser.forEach((more, i) => Object.assign(body.users[i], more));
    return reply(body);
  });
  page.store.state.isAdmin = isAdmin;
  page.click(page.$("#library-tab-notes"));
  page.click(page.$("#library-tab-chats"));
  await tick(20);
  return { page, asked, blocked, extra };
}

test("only an admin is offered the usage page", async () => {
  const { page } = await adminPage(false);
  assert.equal(page.$("#open-admin"), null);
});

test("an admin blocks and unblocks a user from the usage page", async () => {
  const { page, blocked } = await adminPage(true);
  page.click(page.$("#open-admin"));
  await tick(20);
  const rows = () => page.$$(".admin-table tbody tr");
  assert.equal(rows()[1].querySelector("button"), null); // an admin cannot be blocked
  page.click(rows()[0].querySelector("button"));
  await tick(40);
  assert.deepEqual(blocked, [["/api/admin/users/8/block", { blocked: true }]]);
  assert.equal(rows()[0].querySelector("button").textContent, "Unblock");
  assert.match(rows()[0].textContent, /Blocked/);
  page.click(rows()[0].querySelector("button"));
  await tick(40);
  assert.deepEqual(blocked.at(-1)[1], { blocked: false });
});

test("the usage page shows documents and background work", async () => {
  const { page, extra } = await adminPage(true);
  const now = Math.floor(Date.now() / 1000);
  extra.workers = [{ name: "Search indexing", last_success: now - 5 }, { name: "Task reminders", last_success: null },
    { name: "Document indexing", last_success: now - 600 }, { name: "Daily news", last_success: 0 }];
  extra.documents = { embeds_today: 42, embeds_limit: 700, questions_today: 5 };
  extra.perUser = [{ documents: 3, document_embeds: 47 }, { documents: 0, document_embeds: 0 }];
  page.click(page.$("#open-admin"));
  await tick(20);
  assert.equal(page.$(".admin-workers").textContent, "Background work: Search indexing running · Task reminders off · "
    + "Document indexing last ran 10 minutes ago · Daily news no finished run yet");
  assert.match(page.$(".admin-panel").textContent, /Document embeddings today: 42 of 700 for indexing, 5 for questions/);
  assert.equal(page.$$(".admin-table thead th")[8].textContent, "Documents");
  assert.equal(page.$$(".admin-table thead th")[9].textContent, "Document embeddings");
  const cell = (n) => page.$$(".admin-table tbody tr")[0].querySelectorAll("td")[n].textContent;
  assert.deepEqual([cell(7), cell(8)], ["3", "47"]);
  Object.assign(extra, { documents: null, perUser: [1, 2].map(() => ({ documents: null, document_embeds: null })) }); // no answer
  page.click(page.$$(".admin-panel .news-chip")[2]);
  await tick(20);
  assert.deepEqual([cell(7), cell(8)], ["—", "—"]);
});

test("the usage page estimates what each user would cost", async () => {
  const { page, extra } = await adminPage(true);
  const costs = () => page.$$(".admin-table tbody tr").map((row) => row.querySelectorAll("td")[5].textContent);
  const show = async (chip, more) => {
    Object.assign(extra, more);
    page.click(page.$$(".admin-panel .news-chip")[chip]);
    await tick(20);
  };
  page.click(page.$("#open-admin"));
  await tick(20);
  assert.equal(page.$$(".admin-table thead th")[6].textContent, "Estimated cost");
  assert.deepEqual(costs(), ["$0.030", "$0"]);
  assert.equal(page.$(".admin-cost").textContent, "Estimated cost: $0.030 for this period, at Google's paid price for "
    + "gemini-3.5-flash-lite. The free tier costs nothing. Embeddings and web searches are not included.");
  await show(0, { cost_usd: 12.3456, perUser: [{ cost_usd: 12.3456 }, { cost_usd: 0.0002 }] });
  assert.deepEqual(costs(), ["$12.35", "<$0.001"]);
  await show(2, { model: "new-model", cost_usd: null, perUser: [{ cost_usd: null }, { cost_usd: null }] });
  assert.deepEqual(costs(), ["—", "—"]);
  assert.equal(page.$(".admin-cost").textContent, "No price is known for new-model, so no cost is shown.");
  await show(1, { cost_usd: undefined, perUser: [{ cost_usd: undefined }, {}] }); // an older server
  assert.equal(page.$(".admin-cost"), null);
});

test("the usage page lists users and can change the period", async () => {
  const { page, asked } = await adminPage(true);
  page.click(page.$("#open-admin"));
  await tick(20);
  assert.equal(page.$("#chat-title").textContent, "Usage");
  assert.equal(page.$("#input"), null); // no composer here
  assert.match(page.$(".admin-summary").textContent, /2 users.*1 active today.*12 model calls today/);
  const cells = [...page.$$(".admin-table tbody tr")[0].querySelectorAll("th, td")].map((c) => c.textContent);
  assert.equal(cells[0], "ram");
  assert.deepEqual(cells.slice(2), ["Today", "2", "5", "96k", "$0.030", "1", "BlockReset password"]);
  assert.match(page.$(".admin-summary").textContent, /limit 30 messages a day/);
  assert.match(page.$$(".admin-table tbody tr")[1].textContent, /boss.*—/);
  page.click(page.$$(".admin-panel .news-chip")[2]);
  await tick(20);
  assert.deepEqual(asked, ["/api/admin/usage?days=7", "/api/admin/usage?days=30"]);
  page.click(page.$("#new-chat"));
  await tick(20);
  assert.equal(page.$(".admin-panel"), null); // back to chatting
});

// ---------- The task card under a reply that shows tasks ----------
test("a reply that shows tasks draws a live card with filters and ticking", async () => {
  const db = libraryDb();
  db.messages[1] = [
    { message_id: 1, role: "user", content: "show my tasks" },
    { message_id: 2, role: "assistant", content: "You have 1 pending task.\n\n[[tasks:pending]]" },
  ];
  const page = await boot({ db });
  await tick(20);
  await page.open("Chat A");
  await tick(30);
  assert.match(page.threadText(), /1 pending task/);
  assert.doesNotMatch(page.threadText(), /\[\[tasks/);
  const card = () => page.$(".tasks-card");
  assert.deepEqual(taskChips(page, ".tasks-card"), ["Pending 1", "Completed 1", "All 2"]);
  assert.match(card().textContent, /Call mum/);
  assert.doesNotMatch(card().textContent, /Pay rent/);

  chooseTaskChip(page, "All", ".tasks-card");
  assert.match(card().textContent, /Pay rent/);

  page.db.library.tasks[0].completed = true;
  page.click(page.$(".tasks-card input[aria-label='Call mum']"));
  await tick(20);
  assert.ok(page.db.library.sent.some((s) => s.complete && s.id === 5));
  assert.equal(page.$(".tasks-card input[aria-label='Call mum']").checked, true);
});

test("an ordinary reply has no task card and loads no tasks", async () => {
  const db = libraryDb();
  db.messages[1] = [{ message_id: 2, role: "assistant", content: "Hello." }];
  const page = await boot({ db });
  await tick(20);
  await page.open("Chat A");
  await tick(30);
  assert.match(page.threadText(), /Hello\./);
  assert.equal(page.$(".tasks-card"), null);
  assert.equal(libraryCalls(page, "GET /api/tasks").length, 0);
});

// ---------- Passwords ----------
async function passwordPage({ status = 200, detail = "", held } = {}) {
  const page = await boot();
  const real = globalThis.fetch;
  const sent = [];
  vi.stubGlobal("fetch", async (path, options) => {
    if (String(path) !== "/api/password") return real(path, options);
    sent.push(JSON.parse(options.body));
    if (held) await held;
    return new Response(JSON.stringify(status === 200 ? { ok: true } : { detail }),
      { status, headers: { "Content-Type": "application/json" } });
  });
  await tick(20);
  page.click(page.$("#open-password"));
  await tick(10);
  const fill = (current, next, repeat) => {
    fireEvent.change(page.$("#password-current"), { target: { value: current } });
    fireEvent.change(page.$("#password-new"), { target: { value: next } });
    fireEvent.change(page.$("#password-repeat"), { target: { value: repeat } });
    fireEvent.submit(page.$("#password-form"));
  };
  return { page, sent, fill };
}

test("password change shows that it worked and empties the fields", async () => {
  const { page, sent, fill } = await passwordPage();
  assert.equal(page.$("#chat-title").textContent, "Change password");
  fill("old-password", "new-password", "new-password");
  await tick(20);
  assert.deepEqual(sent, [{ current_password: "old-password", new_password: "new-password" }]);
  assert.match(page.$(".password-panel").textContent, /Password changed\./);
  assert.equal(page.$("#password-new").value, "");
  page.click(page.$("#new-chat"));
  await tick(10);
  assert.equal(page.$(".password-panel"), null);
});

test("password change that does not match sends nothing", async () => {
  const { page, sent, fill } = await passwordPage();
  fill("old-password", "new-password", "new-passwore");
  await tick(20);
  assert.deepEqual(sent, []);
  assert.match(page.$(".password-panel").textContent, /The new passwords do not match\./);
});

test("password change refused by the server keeps the user signed in", async () => {
  const { page, fill } = await passwordPage({ status: 400, detail: "Your current password is wrong." });
  fill("nope-password", "new-password", "new-password");
  await tick(20);
  assert.match(page.$(".password-panel").textContent, /Your current password is wrong\./);
  assert.equal(page.$("#auth"), null);
});

test("password change sends one request for two presses of Save", async () => {
  const held = deferred();
  const { sent, fill } = await passwordPage({ held: held.promise });
  fill("old-password", "new-password", "new-password");
  fill("old-password", "new-password", "new-password");
  await tick(20);
  assert.equal(sent.length, 1);
  held.release();
  await tick(20);
});

test("password reset asks first, shows the temporary password and forgets it", async () => {
  const { page } = await adminPage(true);
  const real = globalThis.fetch;
  const resets = [];
  vi.stubGlobal("fetch", (path, options) => {
    if (!String(path).endsWith("/password")) return real(path, options);
    resets.push(String(path));
    return Promise.resolve(new Response(JSON.stringify({ temporary_password: "Temp-pass-1234567" }),
      { status: 200, headers: { "Content-Type": "application/json" } }));
  });
  page.click(page.$("#open-admin"));
  await tick(20);
  const resetButton = () => page.$$(".admin-table button").find((b) => b.textContent === "Reset password");
  assert.equal(page.$$(".admin-table tbody tr")[1].querySelector("button"), null); // not for an admin
  page.click(resetButton());
  await tick(10);
  assert.match(document.body.textContent, /Reset the password for ram\? They will be signed out\./);
  assert.deepEqual(resets, []);
  page.store.actions.answerConfirm(true);
  await tick(20);
  assert.deepEqual(resets, ["/api/admin/users/8/password"]);
  assert.match(page.$(".admin-panel").textContent, /Temp-pass-1234567/);
  page.click(page.$$(".admin-panel button").find((b) => b.textContent === "Done"));
  await tick(10);
  assert.doesNotMatch(page.$(".admin-panel").textContent, /Temp-pass/);

  page.click(resetButton());
  await tick(10);
  page.store.actions.answerConfirm(true);
  await tick(20);
  page.click(page.$("#new-chat"));
  await tick(10);
  assert.equal(page.store.state.admin.reset, null); // gone once the page is closed
});

test("password help is offered on log in and not when registering", async () => {
  const page = await boot({ signedOut: true });
  await tick(20);
  const forgot = () => page.$$("#auth button").find((b) => b.textContent === "Forgot password?");
  page.click(forgot());
  await tick(10);
  assert.match(page.$("#auth").textContent, /Ask the person who runs this app to reset your password\./);
  page.click(page.$("#auth-switch"));
  await tick(10);
  assert.equal(forgot(), undefined);
  assert.doesNotMatch(page.$("#auth").textContent, /Ask the person/);
});

test("password screens close on Back, and the temporary password goes", async () => {
  const { page } = await adminPage(true);
  page.click(page.$("#open-admin"));
  await tick(20);
  page.store.state.admin.reset = { username: "ram", temporary: "Temp-pass-1234567" };
  window.dispatchEvent(new PopStateEvent("popstate"));
  await tick(20);
  assert.equal(page.store.state.admin.reset, null);
  assert.equal(page.$(".admin-panel"), null);

  page.click(page.$("#open-password"));
  await tick(10);
  window.dispatchEvent(new PopStateEvent("popstate"));
  await tick(20);
  assert.equal(page.$(".password-panel"), null);
});

test("password change shows Saving, then a success notice", async () => {
  const held = deferred();
  const { page, fill } = await passwordPage({ held: held.promise });
  const save = () => page.$("#password-form button[type=submit]");
  fill("old-password", "new-password", "new-password");
  await tick(20);
  assert.equal(save().textContent, "Saving…");
  assert.ok(save().querySelector(".spinner"));
  held.release();
  await tick(20);
  assert.equal(save().textContent, "Save");
  assert.match(page.$(".password-done").textContent, /Password changed\. Your other devices were signed out\./);
});

// ---------- Documents (only while the server has them switched on) ----------
const docsDb = (documents, more = {}) => ({ conversations: [], messages: {}, documents, ...more });
const docRows = (page) => page.$$(".documents-panel .document-row");
const docButton = (page, label) => page.$$(".documents-panel button").find((b) => b.textContent === label);

async function openDocs(db) {
  const page = await boot({ db });
  page.click(page.$("#open-documents"));
  await tick(20);
  return page;
}

function pickDocument(page, name = "plan.md", selector = "#document-file") {
  const file = new File(["words"], name, { type: "text/plain" });
  act(() => { fireEvent.change(page.$(selector), { target: { files: [file] } }); });
}

test("documents button is hidden while documents are off", async () => {
  const page = await boot();
  assert.ok(!page.$("#open-documents"));
});

test("documents button appears once a slow service answers", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const db = docsDb([], { documentsFail: [{ detail: "Service temporarily unavailable." }, 503] });
  const page = await boot({ db });
  assert.ok(!page.$("#open-documents"));
  page.click(page.$("#new-chat")); // closing the panels must not stop the wait
  delete db.documentsFail;
  await act(() => vi.advanceTimersByTimeAsync(31_000));
  assert.ok(page.$("#open-documents"));
});

test("documents screen lists each document with its pages and status", async () => {
  const page = await openDocs(docsDb([
    documentRow({}),
    documentRow({ id: 2, title: "Long.txt", kind: "txt", pages: 0, status: "indexing", chunks: 120, chunks_done: 40 }),
    documentRow({ id: 3, title: "Scan.pdf", pages: 1, status: "no_text" }),
  ]));
  assert.equal(page.$("#chat-title").textContent, "Documents");
  assert.ok(!page.$("#input"));
  assert.deepEqual(page.$$(".document-table thead th").map((th) => th.textContent),
    ["Name", "Pages", "Passages", "Size", "Added", "Embedding calls", "Status", "Delete"]);
  const cells = docRows(page).map((row) => [...row.querySelectorAll("td")].map((td) => td.textContent));
  assert.match(cells[0].join("|"), /^12\|30\|240 KB\|.*20 Dec\|31\|Ready\|$/);
  assert.equal(cells[1][0], "–"); // a text file has no pages
  assert.equal(cells[1][5], "Indexing 40 of 120");
  assert.equal(cells[2][5], "No text");
  assert.match(page.$(".documents-panel").textContent, /Passages are sent to Google Gemini, which may use them to improve its products\./);
  page.click(page.$("#library-tab-chats"));
  page.click(page.$("#new-chat"));
  await tick(20);
  assert.ok(!page.$(".documents-panel"));
  assert.ok(page.$("#input"));
});

test("a document says which part of it is pictures that were not read", async () => {
  const page = await openDocs(docsDb([
    documentRow({ picture_pages: 3 }),
    documentRow({ id: 2, title: "One.pdf", pages: 4, picture_pages: 1 }),
    documentRow({ id: 3, title: "Scan.pdf", pages: 1, picture_pages: 1, status: "no_text" }),
    documentRow({ id: 4, title: "Words.pdf", picture_pages: 0 }),
  ]));
  assert.deepEqual(docRows(page).map((row) => row.querySelector(".document-unread")?.textContent),
    ["3 of 12 pages not read: pictures", "1 of 4 pages not read: a picture", undefined, undefined]);
  assert.doesNotMatch(page.$(".documents-panel").textContent, /cannot read text or charts/);
  page.click(docRows(page)[0].querySelector(".document-name"));
  await tick(20);
  assert.match(docRows(page)[0].textContent, /Luma cannot read text or charts inside pictures/);
});

test("documents show placeholder rows until the list has loaded, not while it is refreshed", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const holds = {};
  const page = await boot({ holds, db: docsDb([documentRow({ status: "indexing", chunks_done: 3 })]) });
  const held = deferred();
  holds["GET /api/documents"] = held.promise;
  page.click(page.$("#open-documents"));
  await tick(20);
  assert.equal(page.$$(".document-placeholder").length, 3);
  assert.equal(page.$$(".document-table thead th").length, 8);
  assert.match(page.$(".documents-panel [role=status]").textContent, /Loading documents/);
  assert.doesNotMatch(page.$(".documents-panel").textContent, /No documents yet/);
  held.release();
  await tick(20);
  assert.equal(page.$$(".document-placeholder").length, 0);
  assert.equal(docRows(page).length, 1);
  const again = deferred();
  holds["GET /api/documents"] = again.promise;
  await act(() => vi.advanceTimersByTimeAsync(5_500));
  assert.equal(page.$$(".document-placeholder").length, 0);
  assert.equal(docRows(page).length, 1);
  again.release();
  await tick(20);
});

test("a spinner turns only while a document is worked on", async () => {
  const statuses = ["uploaded", "indexing", "ready", "no_text", "failed"];
  const page = await openDocs(docsDb(statuses.map((status, i) => documentRow({ id: i + 1, status }))));
  assert.deepEqual(docRows(page).map((row) => Boolean(row.querySelector(".spinner"))),
    [true, true, false, false, false]);
  pickDocument(page);
  assert.ok(docRows(page)[0].querySelector(".spinner")); // on its way
  await tick(30);
});

test("documents upload adds a row marked Uploaded", async () => {
  const page = await openDocs(docsDb([]));
  assert.match(page.$(".documents-panel").textContent, /No documents yet/);
  assert.ok(page.$(".library-empty .button.primary")); // the one thing to do is in the empty box
  assert.equal(page.$$(".documents-panel .button.primary").length, 1);
  pickDocument(page);
  assert.match(docRows(page)[0].textContent, /plan\.md.*Uploading/); // already in its place in the list
  await tick(30);
  assert.equal(docRows(page).length, 1);
  assert.match(docRows(page)[0].textContent, /plan\.md.*Uploaded/);
});

test("documents show the server's refusal, and refuse a file over 4 MB themselves", async () => {
  const db = docsDb([], { documentError: [{ detail: "This PDF has more than 50 pages." }, 400] });
  const page = await openDocs(db);
  pickDocument(page);
  await tick(30);
  assert.match(page.$(".documents-panel .notice.error").textContent, /more than 50 pages/);
  const posts = () => db.calls.filter((c) => c === "POST /api/documents").length;
  assert.equal(posts(), 1);
  const big = new File([new Uint8Array(4_000_001)], "big.txt");
  act(() => { fireEvent.change(page.$("#document-file"), { target: { files: [big] } }); });
  await tick(20);
  assert.match(page.$(".documents-panel .notice.error").textContent, /4 MB/);
  assert.equal(posts(), 1);
});

for (const [name, selector] of [["its button again", "#open-documents"], ["the close button", '[aria-label="Close documents"]']]) {
  test(`documents close to a new chat with ${name}`, async () => {
    const page = await boot({ db: docsDb([documentRow({})], {
      conversations: [{ conversation_id: 1, title: "Old chat", created_at: "2026-12-20 10:00:00", updated_at: "2026-12-20 10:00:00" }], messages: { 1: [] },
    }) });
    page.click(page.$(".conversation-select"));
    await tick(20);
    page.click(page.$("#open-documents"));
    await tick(20);
    assert.equal(page.$("#open-documents").getAttribute("aria-pressed"), "true");
    page.click(page.$(selector));
    await tick(20);
    assert.ok(!page.$(".documents-panel"));
    assert.ok(!page.$('[aria-label="Close documents"]'));
    assert.equal(page.$("#open-documents").getAttribute("aria-pressed"), "false");
    assert.equal(page.store.state.activeConversationId, null);
    assert.ok(page.$("#input"));
  });
}

for (const [name, selector] of [["its button again", "#library-tab-news"], ["the close button", '[aria-label="Close news"]']]) {
  test(`news closes to a new chat with ${name}`, async () => {
    const page = await boot({ db: {
      conversations: [{ conversation_id: 1, title: "Old chat", created_at: "2026-12-20 10:00:00", updated_at: "2026-12-20 10:00:00" }], messages: { 1: [] }, news: { articles: [article()] },
    } });
    page.click(page.$(".conversation-select"));
    await tick(20);
    page.click(page.$("#library-tab-news"));
    await tick(20);
    assert.equal(page.$(".library-heading").textContent.startsWith("News"), true);
    page.click(page.$(selector));
    await tick(20);
    assert.equal(page.store.state.library.section, "chats");
    assert.equal(page.$("#library-tab-news").getAttribute("aria-pressed"), "false");
    assert.equal(page.store.state.activeConversationId, null);
    assert.ok(page.$("#new-chat"));
  });
}

test("the other sidebar lists have no close button", async () => {
  const page = await boot();
  page.click(page.$("#library-tab-notes"));
  await tick(20);
  assert.ok(!page.$('.library-panel [aria-label^="Close"]'));
});

test("documents ask before deleting", async () => {
  const page = await openDocs(docsDb([documentRow({})]));
  page.click(page.$('.documents-panel [aria-label="Delete Lease.pdf"]'));
  assert.match(page.$(".dialog").textContent, /Replies that quoted it keep what they quoted\./);
  page.click(page.$(".dialog .cancel"));
  await tick(20);
  assert.equal(docRows(page).length, 1);
  page.click(page.$('.documents-panel [aria-label="Delete Lease.pdf"]'));
  page.click(page.$(".dialog .confirm"));
  await tick(30);
  assert.equal(docRows(page).length, 0);
  assert.ok(page.db.calls.includes("DELETE /api/documents/1"));
});

test("documents can be renamed, retried and searched", async () => {
  const page = await openDocs(docsDb([documentRow({}), documentRow({ id: 2, title: "Bad.pdf", status: "failed" })]));
  page.click(docRows(page)[0].querySelector(".document-name"));
  page.click(docButton(page, "Rename"));
  fireEvent.change(page.$('.documents-panel input[name="title"]'), { target: { value: "Flat lease" } });
  page.click(docButton(page, "Save changes"));
  await tick(30);
  assert.match(docRows(page)[0].textContent, /Flat lease/);
  page.click(docRows(page)[1].querySelector(".document-name"));
  page.click(docButton(page, "Retry"));
  await tick(30);
  assert.match(docRows(page)[1].textContent, /Uploaded/);
  fireEvent.change(page.$("#document-search"), { target: { value: "bad" } });
  await tick(400);
  assert.equal(docRows(page).length, 1);
});

test("documents show more pages", async () => {
  const many = Array.from({ length: 25 }, (_, i) => documentRow({ id: i + 1, title: `Doc ${i + 1}` }));
  const page = await openDocs(docsDb(many));
  assert.equal(docRows(page).length, 20);
  page.click(docButton(page, "Show more"));
  await tick(20);
  assert.equal(docRows(page).length, 25);
  assert.equal(docButton(page, "Show more"), undefined);
});

test("documents being indexed are reloaded until they are ready", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const db = docsDb([documentRow({ status: "indexing", chunks_done: 10 })]);
  const page = await openDocs(db);
  const loads = () => db.calls.filter((c) => c.startsWith("GET /api/documents")).length;
  const before = loads();
  db.documents[0].status = "ready";
  await act(() => vi.advanceTimersByTimeAsync(5_500));
  assert.equal(loads(), before + 1);
  assert.match(docRows(page)[0].textContent, /Ready/);
  await act(() => vi.advanceTimersByTimeAsync(60_000));
  assert.equal(loads(), before + 1); // nothing left to wait for
});

test("documents return to sign-in when the session has ended", async () => {
  const page = await openDocs(docsDb([documentRow({})]));
  page.db.documentsExpired = true;
  pickDocument(page);
  await tick(30);
  assert.equal(page.store.state.view, "auth");
  assert.equal(page.store.state.documents.enabled, false);
  assert.deepEqual(page.store.state.documents.items, []);
});

// ---------- Documents from the chat's attach button ----------
const attachButton = (page) => page.$(".attach-button");
const menuItems = (page) => page.$$('[role="menuitem"]');
const chatLine = (page) => page.$(".document-line");

test("documents from chat: no menu while documents are off", async () => {
  const page = await boot();
  assert.equal(attachButton(page).getAttribute("aria-haspopup"), null);
  const picked = vi.spyOn(page.$(".composer input[type=file]"), "click");
  page.click(attachButton(page));
  assert.equal(menuItems(page).length, 0);
  assert.equal(picked.mock.calls.length, 1);
});

test("documents from chat: Attach to this message still attaches", async () => {
  const page = await boot({ db: docsDb([]) });
  page.click(attachButton(page));
  assert.deepEqual(menuItems(page).map((item) => item.textContent), [
    "Attach to this messageLuma reads it for this reply",
    "Add to DocumentsKept, so you can ask about it in any chat",
  ]);
  const input = page.$('[aria-label="Attach files"]');
  const picked = vi.spyOn(input, "click");
  page.click(menuItems(page)[0]);
  assert.equal(picked.mock.calls.length, 1);
  assert.equal(menuItems(page).length, 0);
  const file = new File(["%PDF-"], "bill.pdf", { type: "application/pdf" });
  act(() => { fireEvent.change(input, { target: { files: [file] } }); });
  await tick(30);
  assert.equal(page.db.uploads.length, 1);
  assert.ok(!page.db.calls.includes("POST /api/documents"));
});

test("documents from chat: Add to Documents attaches nothing and shows its status until Ready", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const page = await boot({ db: docsDb([]) });
  page.click(attachButton(page));
  const picked = vi.spyOn(page.$("#chat-document-file"), "click");
  page.click(menuItems(page)[1]);
  assert.equal(picked.mock.calls.length, 1);
  pickDocument(page, "plan.md", "#chat-document-file");
  assert.match(chatLine(page).textContent, /plan\.md.*Uploading/);
  await tick(30);
  assert.match(chatLine(page).textContent, /plan\.md.*Uploaded/);
  assert.ok(chatLine(page).querySelector(".spinner"));
  assert.equal(page.db.calls.filter((c) => c === "POST /api/documents").length, 1);
  assert.ok(!page.$(".attachment-chip"));
  assert.ok(!page.db.calls.includes("POST /api/conversations"));

  Object.assign(page.db.documents[0], { status: "ready", chunks_done: 30 });
  await act(() => vi.advanceTimersByTimeAsync(31_000));
  assert.match(chatLine(page).textContent, /plan\.md.*Ready/);
  assert.ok(!chatLine(page).querySelector(".spinner"));

  page.click(chatLine(page).querySelector(".link-button"));
  await tick(20);
  assert.equal(docRows(page).length, 1);
  page.click(page.$("#new-chat"));
  await tick(20);
  assert.ok(chatLine(page)); // stays until dismissed
  page.click(chatLine(page).querySelector('[aria-label="Dismiss"]'));
  assert.ok(!chatLine(page));
});

test("documents from chat: a refusal shows its message", async () => {
  const page = await boot({ db: docsDb([], { documentError: [{ detail: "Document storage is full." }, 400] }) });
  pickDocument(page, "plan.md", "#chat-document-file");
  await tick(30);
  assert.match(chatLine(page).textContent, /plan\.md.*Document storage is full\./);
  assert.ok(!chatLine(page).querySelector(".link-button")); // the room goes to the reason
});

test("documents from chat: a document deleted on its screen leaves no line", async () => {
  const page = await boot({ db: docsDb([]) });
  pickDocument(page, "plan.md", "#chat-document-file");
  await tick(30);
  page.click(page.$("#open-documents"));
  await tick(20);
  page.click(page.$('.documents-panel [aria-label="Delete plan.md"]'));
  page.click(page.$(".dialog .confirm"));
  await tick(30);
  page.click(page.$("#new-chat"));
  await tick(20);
  assert.ok(!chatLine(page));
});

test("documents from chat: the menu works by keyboard and Escape closes it", async () => {
  const page = await boot({ db: docsDb([]) });
  page.click(attachButton(page));
  assert.equal(attachButton(page).getAttribute("aria-expanded"), "true");
  assert.equal(document.activeElement, menuItems(page)[0]);
  fireEvent.keyDown(document.activeElement, { key: "ArrowDown" });
  assert.equal(document.activeElement, menuItems(page)[1]);
  fireEvent.keyDown(document.activeElement, { key: "ArrowDown" });
  assert.equal(document.activeElement, menuItems(page)[0]);
  fireEvent.keyDown(document.activeElement, { key: "Escape" });
  assert.equal(menuItems(page).length, 0);
  assert.equal(document.activeElement, attachButton(page));
  page.click(attachButton(page));
  fireEvent.pointerDown(document.body);
  assert.equal(menuItems(page).length, 0);
});

const FROM_DOCS = 'Rent is due on the fifth [1](#doc-7-0 "Lease.pdf · page 3"). So says the web '
  + '[2](https://good.example/a "Page").';

async function passagePage(passages) {
  const page = await replyPage(FROM_DOCS);
  Object.assign(page.db, { documents: [documentRow({ id: 7 })], passages });
  return page;
}

test("a document source opens its passage as plain text", async () => {
  const page = await passagePage({
    "7/0": { title: "Lease.pdf", page: 3, text: "**Rent** is due\non the <b>fifth</b>." },
  });
  assert.equal(page.$("details.sources summary").textContent, "Sources · 2");
  const badge = page.$(".markdown button.citation");
  assert.equal(badge.getAttribute("aria-label"), "Source 1: Lease.pdf · page 3");
  assert.equal(page.$$(".markdown a.citation").length, 1); // the web one is still a link
  badge.focus();
  page.click(badge);
  assert.match(page.$(".dialog").textContent, /Loading/);
  await tick(20);
  const dialog = page.$(".dialog");
  assert.match(dialog.textContent, /Lease\.pdf/);
  assert.match(dialog.textContent, /Page 3/);
  assert.equal(dialog.querySelector(".passage-text").textContent, "**Rent** is due\non the <b>fifth</b>.");
  assert.equal(dialog.querySelectorAll("b, strong").length, 0);
  fireEvent.keyDown(document.activeElement, { key: "Escape" });
  assert.ok(!page.$(".dialog"));
  assert.ok(document.activeElement === badge);
});

const PLANS = "Plans in 2026\n\n| Plan | Price | Seats |\n| --- | --- | --- |\n| Basic | 10 |  |\n| Team |  | 25 |";

test("passageParts reads a table back, and leaves other text alone", () => {
  assert.deepEqual(passageParts(PLANS), [
    { text: "Plans in 2026" },
    { header: ["Plan", "Price", "Seats"], rows: [["Basic", "10", ""], ["Team", "", "25"]] }]);
  assert.deepEqual(passageParts("| a |\n| --- |\n| x \\| y z \\\\ |"), [{ header: ["a"], rows: [["x | y z \\"]] }]);
  assert.deepEqual(passageParts("|  |  |\n| --- | --- |\n| 1 | 2 |"), [{ header: ["", ""], rows: [["1", "2"]] }]);
  for (const text of ["a | b\nc | d", "| a | b |\n| 1 | 2 |", "| a | b |\n| --- |", "| a \\|\n| --- |", "  two\n\n\nlines \n"]) {
    assert.deepEqual(passageParts(text), [{ text }]);
  }
  // A row of another width is not forced into the table, and is not lost.
  assert.deepEqual(passageParts("| a | b |\n| --- | --- |\n| 1 | 2 |\n| odd |\nEnd"), [
    { header: ["a", "b"], rows: [["1", "2"]] }, { text: "| odd |\nEnd" }]);
});

test("a table passage opens as a grid, with its empty cells and no markup", async () => {
  const page = await passagePage({
    "7/0": { title: "Plans.pdf", page: 2, text: `${PLANS}\n| <b>x</b> **y** | 1 | 2 |` } });
  page.click(page.$(".markdown button.citation"));
  await tick(20);
  const body = page.$(".dialog .passage-text");
  assert.equal(body.querySelector("p").textContent, "Plans in 2026");
  assert.deepEqual([...body.querySelectorAll("th")].map((c) => c.textContent), ["Plan", "Price", "Seats"]);
  assert.deepEqual([...body.querySelectorAll("tbody tr")].map((r) => [...r.cells].map((c) => c.textContent)),
    [["Basic", "10", ""], ["Team", "", "25"], ["<b>x</b> **y**", "1", "2"]]);
  assert.equal(body.querySelectorAll("b, strong").length, 0);
  assert.equal(body.tabIndex, 0);
});

test("a table with no column names draws no header row", async () => {
  const page = await passagePage({
    "7/0": { title: "Plans.pdf", page: 2, text: "|  |  |\n| --- | --- |\n| Team | 25 |" } });
  page.click(page.$(".markdown button.citation"));
  await tick(20);
  assert.equal(page.$$(".dialog thead").length, 0);
  assert.equal(page.$$(".dialog td").length, 2);
});

test("a document source in the Sources list opens it too", async () => {
  const page = await passagePage({ "7/0": { title: "notes.txt", page: 0, text: "Hello" } });
  const [row] = page.$$("details.sources li button");
  assert.match(row.textContent, /Lease\.pdf.*Page 3 of your document/);
  page.click(row);
  await tick(20);
  assert.doesNotMatch(page.$(".dialog").textContent, /Page/); // a file without pages
  page.click(page.$(".dialog .passage-close"));
  assert.ok(!page.$(".dialog"));
});

test("a source of a deleted document says so", async () => {
  const page = await passagePage({});
  page.click(page.$(".markdown button.citation"));
  await tick(20);
  assert.match(page.$(".dialog").textContent, /This document was deleted\./);
});

// ---------- Viewing a PDF ----------
/** openPdf answers a document of `pages` pages; the page numbers drawn, and whether it was closed. */
function fakePdf(pages = 8) {
  const seen = { drawn: [], closed: 0 };
  openPdf.mockReset();
  openPdf.mockImplementation(async () => ({
    pages: Array.from({ length: pages }, () => ({ width: 600, height: 800 })),
    draw: (number) => { seen.drawn.push(number); return { done: Promise.resolve(), cancel() {} }; },
    close() { seen.closed += 1; },
  }));
  return seen;
}

async function viewerPage(fields, more) {
  const page = await openDocs(docsDb([documentRow({ has_file: true, ...fields })], more));
  page.click(docRows(page)[0].querySelector(".document-name"));
  return page;
}

test("view: only a document whose file was kept has the button", async () => {
  fakePdf();
  const page = await viewerPage({ has_file: false });
  assert.ok(docButton(page, "Rename"));
  assert.ok(!docButton(page, "View"));
});

test("view: opens the PDF, turns pages and gives focus back", async () => {
  const seen = fakePdf();
  const page = await viewerPage();
  docButton(page, "View").focus();
  page.click(docButton(page, "View"));
  assert.match(page.$(".pdf-viewer").textContent, /Lease\.pdf.*Loading/s);
  await tick(20);
  assert.match(page.$(".pdf-viewer").textContent, /Page 1 of 8/);
  assert.ok(seen.drawn.length > 0 && Math.max(...seen.drawn) <= 3, String(seen.drawn));
  assert.ok(page.$(".pdf-viewer [aria-label='Previous page']").disabled);
  page.click(page.$(".pdf-viewer [aria-label='Next page']"));
  assert.match(page.$(".pdf-viewer").textContent, /Page 2 of 8/);
  assert.ok(page.$$(".pdf-viewer canvas").length <= 4);
  const link = page.$(".pdf-viewer a[download]");
  assert.equal(link.getAttribute("download"), "Lease.pdf");
  fireEvent.keyDown(document.activeElement, { key: "Escape" });
  assert.ok(!page.$(".pdf-viewer"));
  assert.ok(document.activeElement === docButton(page, "View"));
  assert.equal(seen.closed, 1);
});

test("view: a renamed document still downloads as a PDF", async () => {
  fakePdf();
  const page = await viewerPage({ title: "My lease" });
  page.click(docButton(page, "View"));
  await tick(20);
  assert.equal(page.$(".pdf-viewer a[download]").getAttribute("download"), "My lease.pdf");
});

test("view: a source opens the PDF at its page", async () => {
  fakePdf();
  const page = await passagePage({ "7/0": { title: "Lease.pdf", page: 5, text: "Rent", has_file: true } });
  const badge = page.$(".markdown button.citation");
  badge.focus();
  page.click(badge);
  await tick(20);
  page.click(page.$$(".dialog button").find((b) => b.textContent === "Open page 5"));
  await tick(20);
  assert.ok(!page.$(".dialog.passage"));
  assert.match(page.$(".pdf-viewer").textContent, /Page 5 of 8/);
  page.click(page.$(".pdf-viewer [aria-label='Close']"));
  assert.ok(document.activeElement === badge);
});

test("view: a source without a kept file offers no page", async () => {
  const page = await passagePage({ "7/0": { title: "Lease.pdf", page: 5, text: "Rent", has_file: false } });
  page.click(page.$(".markdown button.citation"));
  await tick(20);
  assert.doesNotMatch(page.$(".dialog").textContent, /Open page/);
});

test("view: a missing file and an unreadable one are explained", async () => {
  fakePdf();
  const page = await viewerPage({}, { fileError: [{ detail: "This document's file was not kept." }, 404] });
  page.click(docButton(page, "View"));
  await tick(20);
  assert.match(page.$(".pdf-viewer [role=alert]").textContent, /This document's file was not kept\./);
  page.click(page.$(".pdf-viewer [aria-label='Close']"));
  delete page.db.fileError;
  openPdf.mockRejectedValue(new Error("bad"));
  page.click(docButton(page, "View"));
  await tick(20);
  assert.match(page.$(".pdf-viewer [role=alert]").textContent, /This PDF could not be shown\. Download it instead\./);
  assert.ok(page.$(".pdf-viewer a[download]"));
});

test("view: closed or signed out while it loads, nothing opens later", async () => {
  const seen = fakePdf();
  const held = deferred();
  const db = docsDb([documentRow({ has_file: true })]);
  const page = await boot({ db, holds: { "GET /api/documents/1/file": held.promise } });
  page.click(page.$("#open-documents"));
  await tick(20);
  page.click(docRows(page)[0].querySelector(".document-name"));
  page.click(docButton(page, "View"));
  page.click(page.$(".pdf-viewer [aria-label='Close']"));
  held.release();
  await tick(20);
  assert.ok(!page.$(".pdf-viewer"));
  assert.equal(seen.drawn.length, 0);
  page.click(docButton(page, "View"));
  await tick(20);
  db.documentsExpired = true; // the next request finds the session gone
  await act(() => page.store.actions.loadDocuments());
  assert.ok(!page.$(".pdf-viewer"));
  assert.equal(page.store.state.documents.viewer, null);
});

test("view: only the pages near the screen are drawn", () => {
  const layout = pageLayout(Array.from({ length: 50 }, () => ({ width: 600, height: 800 })), 600);
  assert.equal(layout.length, 50);
  const at = (number) => layout[number - 1].top;
  assert.deepEqual(shownPages(layout, at(1), 700), { current: 1, from: 1, to: 2 });
  assert.deepEqual(shownPages(layout, at(20), 700), { current: 20, from: 19, to: 21 });
  // The end of the document counts as its last page, however short.
  const end = layout[49].top + layout[49].height;
  assert.equal(shownPages(layout, end - 2000, 2000).current, 50);
});

// ---------- Replacing a document ----------
async function replacePage(fields, more) {
  const page = await openDocs(docsDb([documentRow(fields)], more));
  page.click(docRows(page)[0].querySelector(".document-name"));
  return page;
}

const statusOf = (page) => docRows(page)[0].querySelector(".document-status").textContent;

test("replace: the row follows the new version and stays open", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const page = await replacePage();
  assert.ok(docButton(page, "Replace"));
  pickDocument(page, "lease-2027.pdf", ".document-replace");
  assert.equal(statusOf(page), "Uploading…");
  await tick(20);
  assert.deepEqual(page.db.replaced, ["lease-2027.pdf"]);
  assert.equal(statusOf(page), "Updating 0 of 12");
  assert.ok(docRows(page)[0].querySelector(".spinner"));
  Object.assign(page.db.documents[0].replacement, { status: "indexing", chunks_done: 3 });
  await act(() => vi.advanceTimersByTimeAsync(31_000));
  assert.equal(statusOf(page), "Updating 3 of 12");
  page.db.documents = [documentRow({ id: 50, pages: 14 })];
  await act(() => vi.advanceTimersByTimeAsync(6_000));
  assert.equal(statusOf(page), "Ready");
  assert.equal(docRows(page)[0].querySelector("td.number").textContent, "14");
  assert.ok(docButton(page, "Replace")); // still open, under its new id
});

test("replace: a document replaced at once stays open too", async () => {
  const page = await replacePage({ status: "failed" });
  pickDocument(page, "b.pdf", ".document-replace");
  await tick(20);
  assert.equal(statusOf(page), "Uploaded");
  assert.ok(docButton(page, "Replace"));
});

test("replace: a refused file changes nothing and says why", async () => {
  const page = await replacePage({}, { documentError: [{ detail: "This is the same file." }, 400] });
  pickDocument(page, "b.pdf", ".document-replace");
  await tick(20);
  assert.match(page.$(".documents-panel .notice").textContent, /This is the same file\./);
  assert.equal(statusOf(page), "Ready");
  const big = new File([new Uint8Array(4_000_001)], "big.pdf");
  act(() => { fireEvent.change(page.$(".document-replace"), { target: { files: [big] } }); });
  await tick(5);
  assert.match(page.$(".documents-panel .notice").textContent, /Files can be up to 4 MB\./);
});

test("replace: a failed new version can be retried or dropped", async () => {
  const failed = () => ({ id: 50, status: "failed", chunks: 12, chunks_done: 4 });
  const page = await replacePage({ replacement: failed() });
  assert.equal(statusOf(page), "Update failed");
  assert.match(page.$(".document-body").textContent,
    /The new version could not be indexed\. The current one is still used\./);
  page.click(docButton(page, "Retry"));
  await tick(20);
  assert.ok(page.db.calls.includes("POST /api/documents/50/retry"));
  assert.equal(statusOf(page), "Updating 4 of 12");
  page.db.documents[0].replacement = failed();
  await act(() => page.store.actions.loadDocuments());
  page.click(docButton(page, "Keep current version"));
  await tick(20);
  assert.ok(page.db.calls.includes("DELETE /api/documents/50"));
  assert.equal(statusOf(page), "Ready");
  assert.equal(page.db.documents.length, 1);
});

// ---------- Paste, and drag and drop ----------
const pdfFile = (name = "bill.pdf") => new File(["%PDF-"], name, { type: "application/pdf" });
const pngFile = (name = "image.png") => new File(["png"], name, { type: "image/png" });
const uploadCount = (page) => (page.db.uploads || []).length;

/** Paste into the message box. Returns false if the app took it over. */
function paste(page, files, text = {}) {
  let notPrevented;
  act(() => {
    notPrevented = fireEvent.paste(page.$("#input"), { clipboardData: {
      files, types: [...Object.keys(text), ...(files.length ? ["Files"] : [])], getData: (type) => text[type] || "",
    } });
  });
  return notPrevented;
}

function drag(type, target, files, more = {}) {
  let notPrevented;
  act(() => {
    notPrevented = fireEvent[type](target, { dataTransfer: { files, types: files.length ? ["Files"] : ["text/plain"] }, ...more });
  });
  return notPrevented;
}

test("pasting a file into the message attaches it", async () => {
  const page = await boot();
  assert.equal(paste(page, [pngFile()]), false);
  await tick(30);
  assert.equal(uploadCount(page), 1);
  assert.equal(page.$$(".attachment-chip").length, 1);
});

test("pasting a file copied with its name as text attaches it", async () => {
  const page = await boot();
  assert.equal(paste(page, [pdfFile()], { "text/plain": "bill.pdf" }), false);
  await tick(30);
  assert.equal(uploadCount(page), 1);
});

test("pasting text, or cells that also carry a picture, stays a text paste", async () => {
  const page = await boot();
  assert.equal(paste(page, [], { "text/plain": "hello" }), true);
  assert.equal(paste(page, [pngFile()], { "text/plain": "a\tb", "text/html": "<table></table>" }), true);
  await tick(30);
  assert.equal(uploadCount(page), 0);
});

test("dropping files on the chat attaches them, with a hint while they are over it", async () => {
  const page = await boot();
  assert.ok(!page.$(".drop-hint"));
  assert.equal(drag("dragOver", page.$(".chat"), [pdfFile()]), false);
  assert.match(page.$(".drop-hint").textContent, /Drop to attach/);
  drag("dragLeave", page.$(".chat"), [pdfFile()], { relatedTarget: null });
  assert.ok(!page.$(".drop-hint"));
  drag("dragOver", page.$(".chat"), [pdfFile()]);
  assert.equal(drag("drop", page.$("#sidebar"), [pdfFile(), pngFile()]), false); // anywhere in the window
  assert.ok(!page.$(".drop-hint"));
  await tick(30);
  assert.equal(uploadCount(page), 2);
});

test("a dropped file of another type is refused with the reason", async () => {
  const page = await boot();
  drag("drop", page.$(".chat"), [new File(["x"], "app.zip", { type: "application/zip" })]);
  await tick(30);
  assert.equal(uploadCount(page), 0);
  assert.match(page.$(".chat").textContent, /app\.zip: only PNG, JPEG or PDF files can be attached\./);
});

test("dragging text or something from the page itself is left alone", async () => {
  const page = await boot();
  assert.equal(drag("dragOver", page.$(".chat"), []), true);
  drag("dragStart", page.$(".chat"), [pngFile()]);
  drag("dragOver", page.$(".chat"), [pngFile()]);
  assert.ok(!page.$(".drop-hint"));
  drag("drop", page.$(".chat"), [pngFile()]);
  drag("dragEnd", page.$(".chat"), [pngFile()]);
  await tick(30);
  assert.equal(uploadCount(page), 0);
});

test("files dropped on the Documents screen are uploaded there, one after the other", async () => {
  const page = await openDocs(docsDb([]));
  drag("dragOver", page.$(".chat"), [pdfFile()]);
  assert.match(page.$(".drop-hint").textContent, /Drop to upload/);
  drag("drop", page.$(".chat"), [pdfFile("a.pdf"), pdfFile("b.pdf")]);
  await tick(80);
  assert.equal(docRows(page).length, 2);
  assert.equal(uploadCount(page), 0);
});

test("a refused file among several dropped on Documents is named", async () => {
  const page = await openDocs(docsDb([]));
  const big = new File([new Uint8Array(4_000_001)], "big.pdf");
  drag("drop", page.$(".chat"), [big, pdfFile("b.pdf")]);
  await tick(80);
  assert.equal(docRows(page).length, 1);
  assert.match(page.$(".documents-panel .notice.error").textContent, /big\.pdf: Files can be up to 4 MB\./);
});

test("a file dropped on the password screen neither uploads nor leaves the app", async () => {
  const page = await boot();
  page.click(page.$("#open-password"));
  await tick(10);
  assert.equal(drag("dragOver", page.$(".chat"), [pdfFile()]), false);
  assert.ok(!page.$(".drop-hint"));
  assert.equal(drag("drop", page.$(".chat"), [pdfFile()]), false);
  await tick(30);
  assert.equal(uploadCount(page), 0);
});
