import { Fragment, useEffect, useLayoutEffect, useRef, useState } from "react";
import { PROMPT_HINTS, attachmentUrl, isCardResult, isDoneResult, isPdf, isSavedResult, pagesLabel, summarizeBulkTasks } from "../chatStore.js";
import { useStore } from "../StoreContext.js";
import Icon from "./Icon.jsx";
import JournalCard from "./JournalCard.jsx";
import SavedCard from "./SavedCard.jsx";
import DoneCard from "./DoneCard.jsx";
import UndoCard from "./UndoCard.jsx";
import TrackerCard from "./TrackerCard.jsx";
import BookCard from "./BookCard.jsx";
import { CardLabel } from "./draftParts.jsx";
import ClearCard from "./ClearCard.jsx";
import Markdown from "./Markdown.jsx";
import TasksCard from "./TasksCard.jsx";
import { splitTaskMarker } from "../tasksCard.js";
import Notice from "./Notice.jsx";
import Spinner from "./Spinner.jsx";

function ActionButton({ label, icon, onClick, disabled, title }) {
  return (
    <button type="button" className="action" title={title || label} disabled={disabled} onClick={onClick}>
      <Icon name={icon} />
      <span className="label">{label}</span>
    </button>
  );
}

const COPY_STATES = {
  idle: { label: "Copy", icon: "copy", title: "Copy" },
  copied: { label: "Copied", icon: "check", title: "Copied" },
  failed: { label: "Copy failed", icon: "failed", title: "Copy is not available in this browser context" },
};

function CopyButton({ text }) {
  const [result, setResult] = useState("idle"); // "idle" | "copied" | "failed"
  useEffect(() => {
    if (result === "idle") return undefined;
    const timer = setTimeout(() => setResult("idle"), 1500);
    return () => clearTimeout(timer);
  }, [result]);

  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setResult("copied");
    } catch {
      setResult("failed");
    }
  }
  const { label, icon, title } = COPY_STATES[result];
  return <ActionButton label={label} icon={icon} title={title} onClick={copy} />;
}

// Files the user attached. Filenames are plain text; nothing here is Markdown.
function Attachment({ attachment }) {
  const [expired, setExpired] = useState(false);
  if (isPdf(attachment)) {
    // The server sends a PDF as a download, never inline from our own origin.
    return (
      <a
        className="attachment-file"
        href={attachmentUrl(attachment.id)}
        target="_blank"
        rel="noopener noreferrer"
        download={attachment.filename}
      >
        <Icon name="file" />
        <span className="attachment-file-name">{attachment.filename}</span>
        <small>{pagesLabel(attachment.pages)}</small>
      </a>
    );
  }
  return (
    <figure className="attachment">
      {expired ? (
        <div className="attachment-expired">Image expired</div>
      ) : (
        <img
          src={attachmentUrl(attachment.id)}
          alt={attachment.filename}
          loading="lazy"
          onError={() => setExpired(true)}
        />
      )}
      <figcaption>{attachment.filename}</figcaption>
    </figure>
  );
}

function EditBox({ chat, message, busy }) {
  const { actions } = useStore();
  return (
    <div className="edit-box">
      <textarea
        aria-label="Edit message"
        autoFocus
        value={chat.editDraft}
        onChange={(e) => actions.setEditDraft(chat, e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Escape") actions.cancelEdit(chat);
          if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) actions.saveEdit(chat, message);
        }}
      />
      <div className="edit-buttons">
        <button type="button" className="button secondary" onClick={() => actions.cancelEdit(chat)}>
          Cancel
        </button>
        <button
          type="button"
          className="button primary"
          disabled={busy}
          title={busy ? "Wait for the reply to finish" : undefined}
          onClick={() => actions.saveEdit(chat, message)}
        >
          Save &amp; submit
        </button>
      </div>
    </div>
  );
}

// `live` marks what is not saved yet. Only live entries animate in, so swapping
// them for the saved messages does not replay the animation.
function Message({ chat, message, busy, isLast, live = false }) {
  const { actions } = useStore();
  const isUser = message.role === "user";
  const hasId = message.message_id !== null;
  const editing = isUser && chat.editingId !== null && chat.editingId === message.message_id;
  // The buttons are part of every message from the first paint. They are only
  // disabled (never hidden or delayed) while a reply is being produced, or for
  // the instant before a just-saved message has its database id.
  const waiting = busy ? "Wait for the reply to finish" : "";
  const reply = isUser ? null : splitTaskMarker(message.content);

  return (
    <div
      className={`message ${isUser ? "user" : "assistant"}${live ? " live" : ""}`}
      data-message-id={hasId ? String(message.message_id) : undefined}
    >
      {!isUser && <div className="assistant-avatar">✳</div>}
      <div className="message-body">
        {editing ? (
          <EditBox chat={chat} message={message} busy={busy} />
        ) : (
          <>
            {isUser && Boolean(message.attachments?.length) && (
              <div className="attachments">
                {message.attachments.map((a) => <Attachment key={a.id} attachment={a} />)}
              </div>
            )}
            {(!isUser || message.content || !message.attachments?.length) && (
              <div className="bubble">
                {isUser ? message.content : <Markdown text={reply.text} />}
              </div>
            )}
            <div className="actions">
              {isUser ? (
                <>
                  <ActionButton
                    label="Edit"
                    icon="edit"
                    onClick={() => actions.startEdit(chat, message)}
                    disabled={busy || !hasId}
                    title={waiting || "Edit message"}
                  />
                  <CopyButton text={message.content} />
                </>
              ) : (
                <>
                  <CopyButton text={reply.text} />
                  <ActionButton
                    label="Regenerate"
                    icon="regenerate"
                    onClick={() => actions.regenerate(chat, message, isLast)}
                    disabled={busy || !hasId}
                    title={waiting || "Regenerate answer"}
                  />
                </>
              )}
            </div>
            {reply?.show && <TasksCard show={reply.show} />}
            {!isUser && Boolean(message.change_cards?.length) && <ChangeCards chat={chat} message={message} />}
          </>
        )}
      </div>
    </div>
  );
}

/** What the reply is waiting for, until its first text arrives. */
function waitingText(status) {
  switch (status?.step) {
    case "searching": return "Searching the web…";
    case "reading": return status.count === 1 ? "Reading 1 page…"
      : status.count > 1 ? `Reading ${status.count} pages…` : "Reading the pages…";
    case "writing": return "Writing the answer…";
    case "checking": return "Checking the facts…";
    default: return "Thinking…";
  }
}

function StreamingMessage({ gen }) {
  return (
    <div className="message assistant live">
      <div className="assistant-avatar">✳</div>
      <div className="message-body">
        <div className="bubble">
          {gen.text ? <Markdown text={splitTaskMarker(gen.text).text} /> : (
            <div className="thinking" role="status">
              <span className="dots"><span /><span /><span /></span>
              <span>{waitingText(gen.status)}</span>
            </div>
          )}
        </div>
        {/* Same buttons as a saved message, disabled until the reply is saved. */}
        <div className="actions">
          <ActionButton label="Copy" icon="copy" disabled title="Available when the reply is finished" />
          <ActionButton label="Regenerate" icon="regenerate" disabled title="Wait for the reply to finish" />
        </div>
      </div>
    </div>
  );
}

function LiveUndoCard({ chat, index, item }) {
  const { actions } = useStore();
  return <UndoCard item={item} onUndo={() => actions.undoChange(chat, index)} />;
}

// The changes a saved reply made, kept after a reload while the item is as changed.
function ChangeCards({ chat, message }) {
  const { actions } = useStore();
  return (
    <div className="tool-results" aria-label="Changes">
      {message.change_cards.map((item, index) => (
        <UndoCard key={index} item={item}
          onUndo={() => actions.undoLastingChange(chat.conversationId, message.message_id, index)} />
      ))}
    </div>
  );
}

// The finished cards of an earlier reply (pastCards in chatStore.js). `frame`
// stands in for the chat, so each card's buttons act on the frame's own lists.
function PastCards({ chat, messageId }) {
  const frames = chat.pastCards.filter((frame) => frame.messageId === messageId);
  return frames.map((frame, index) => {
    const bulk = summarizeBulkTasks(frame.toolResults);
    return (
      <Fragment key={index}>
        {frame.toolResults.some(isCardResult) && <ToolResults chat={frame} />}
        {bulk && <TaskSummary chat={frame} summary={bulk} />}
        {frame.journalDrafts.length > 0 && (
          <div className="tool-results" aria-label="Journal drafts">
            {frame.journalDrafts.map((d) => <JournalCard key={d.proposal_id} chat={frame} draft={d} />)}
          </div>
        )}
        {frame.trackerDrafts.length > 0 && (
          <div className="tool-results record-grid" aria-label="Record drafts">
            {frame.trackerDrafts.map((d) => <TrackerCard key={d.proposal_id} chat={frame} draft={d} />)}
          </div>
        )}
        {frame.bookDrafts.length > 0 && (
          <div className="tool-results" aria-label="Book drafts">
            {frame.bookDrafts.map((d) => <BookCard key={d.proposal_id} chat={frame} draft={d} />)}
          </div>
        )}
        {frame.clearCards.length > 0 && (
          <div className="tool-results" aria-label="Delete requests">
            {frame.clearCards.map((c) => <ClearCard key={`${c.action}:${c.scope}`} chat={frame} card={c} />)}
          </div>
        )}
      </Fragment>
    );
  });
}

function ToolResults({ chat }) {
  return (
    <div className="tool-results" aria-label="Tool results">
      {chat.toolResults.map((item, index) => {
        if (isSavedResult(item)) return <SavedCard key={index} chat={chat} index={index} item={item} />;
        if (isDoneResult(item)) return <DoneCard key={index} chat={chat} index={index} item={item} />;
        if (isCardResult(item)) return <LiveUndoCard key={index} chat={chat} index={index} item={item} />;
        return null;
      })}
    </div>
  );
}

// What create_tasks saved and what it did not, from its result, not the reply text.
function TaskSummary({ chat, summary }) {
  const { actions } = useStore();
  const { added, updated, failed, repeated, refused, refusal } = summary;
  const missed = failed.length + refused;
  const removed = added.filter((task) => task.removed).length;
  const kept = added.filter((task) => !task.removed && !task.changed_since
    && Number.isSafeInteger(task.task_id));
  const allRemoved = added.length > 0 && removed === added.length;
  const busy = Boolean(chat.bulkUndoing);
  let count = added.length
    ? `${added.length} task${added.length === 1 ? "" : "s"} added`
    : "No tasks added";
  if (removed) count += `, ${removed} removed`;
  if (updated.length) {
    count = added.length ? `${count}, ${updated.length} updated`
      : `${updated.length} task${updated.length === 1 ? "" : "s"} updated`;
  }
  // `undo`: the action that undoes one row (Undo of an added task deletes it).
  const section = (title, items, detail, kind, undo = null) => items.length > 0 && (
    <section className={`summary-section${kind ? ` is-${kind}` : ""}`}>
      <p className="summary-heading">{title}</p>
      <ul className="summary-list">
        {items.map((item, index) => (
          <li key={index} className={item.removed ? "is-removed" : undefined}>
            <span className="summary-item">{item.title || `Task ${item.position}`}</span>
            {item.removed && <small>Removed</small>}
            {item.undone && <small>Change undone</small>}
            {!item.removed && !item.undone
              && detail(item).filter(Boolean).map((line) => <small key={line}>{line}</small>)}
            {undo && !item.removed && !item.undone && Number.isSafeInteger(item.task_id)
              && !item.changed_since && (
              <button type="button" className="button ghost summary-undo"
                disabled={busy || Boolean(item.removing)}
                onClick={() => void undo(chat, item.task_id)}>
                {item.removing ? "Undoing…" : "Undo"}
              </button>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
  return (
    <div className="tool-results" aria-label="Task summary">
      <article className={`pending-card task-summary${missed ? " has-missed" : ""}${allRemoved ? " is-done" : ""}`}>
        <CardLabel done={!missed}>{allRemoved ? "Tasks removed" : "Task list"}</CardLabel>
        <h3 className="pending-title">{missed ? `${count}, ${missed} not added` : count}</h3>
        {refusal && <p className="pending-error">{refusal}</p>}
        {section("Not added", failed, (item) => [item.reason], "missed")}
        {section("Added", added, (item) => [item.due_at_local_display, item.warning], "",
          actions.undoBulkTask)}
        {section("Updated", updated, (item) => [item.due_at_local_display, item.warning], "",
          actions.undoBulkUpdate)}
        {section("Listed twice, saved once", repeated, () => [])}
        {kept.length > 1 && (
          <div className="pending-actions">
            <button type="button" className="button secondary" disabled={busy}
              onClick={() => void actions.undoBulkTasks(chat)}>
              {busy ? "Undoing…" : "Undo all"}
            </button>
          </div>
        )}
      </article>
    </div>
  );
}

// The partial reply of a stopped edit or regeneration. Not part of the chat.
function Draft({ chat, draft }) {
  const { actions } = useStore();
  return (
    <div className="draft" aria-label="Stopped draft">
      <div className="draft-title">Stopped draft</div>
      {draft.prompt && <div className="draft-prompt">Edited message: {draft.prompt}</div>}
      <div className="draft-content"><Markdown text={splitTaskMarker(draft.content).text} /></div>
      <div className="actions">
        <CopyButton text={draft.content} />
        <button
          type="button"
          className="button secondary discard"
          disabled={Boolean(draft.discarding)}
          onClick={() => void actions.discardDraft(chat, draft)}
        >
          {draft.discarding ? "Discarding…" : "Discard"}
        </button>
      </div>
    </div>
  );
}

function LoadError({ chat }) {
  const { state, actions } = useStore();
  return (
    <Notice error onRetry={() => actions.reloadConversation(state.activeConversationId)}>
      {chat.loadError}
    </Notice>
  );
}

function EmptyState() {
  const { state, actions } = useStore();
  return (
    <div className="empty-state">
      <h2>{state.username ? `Hello, ${state.username}` : "Hello"}</h2>
      <p>How can I help you today?</p>
      <div className="prompt-hints">
        {PROMPT_HINTS.map(([prompt, operation]) => (
          <button key={prompt} type="button" className="hint-button" onClick={() => actions.useHint(prompt)}>
            <span>{prompt}</span>
            <span className="hint-operation">{operation}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

function ThreadContent() {
  const store = useStore();
  const chat = store.activeChat();

  if (!chat) return <EmptyState />;
  // A chat that never loaded can still hold a live reply (found by a sync).
  if (!chat.loaded && !chat.messages.length) {
    return chat.loadError
      ? <LoadError chat={chat} />
      : <Notice><Spinner /> Loading chat…</Notice>;
  }

  const gen = chat.generation;
  const bulkTasks = summarizeBulkTasks(chat.toolResults);
  let visible = chat.messages;
  // While regenerating, the old answer (and everything after it) is hidden:
  // the new answer streams into its place. If it fails, it comes back.
  if (gen?.mode === "regenerate") {
    const index = visible.findIndex((m) => m.message_id === gen.assistantMessageId);
    if (index >= 0) visible = visible.slice(0, index);
  }
  const busy = Boolean(gen);
  const failed = Boolean(chat.failedPrompt) && !gen;

  return (
    <>
      {!visible.length && !gen && <EmptyState />}
      <PastCards chat={chat} messageId={null} />
      {visible.map((message, index) => (
        <Fragment key={message.message_id ?? `pending-${index}`}>
          <Message
            chat={chat}
            message={message}
            busy={busy}
            isLast={index === visible.length - 1}
          />
          {/* Hidden while that same message is being rewritten. */}
          {chat.drafts
            .filter((draft) => draft.target_message_id === message.message_id
              && message.message_id !== (gen?.editMessageId ?? gen?.assistantMessageId))
            .map((draft) => <Draft key={draft.draft_id} chat={chat} draft={draft} />)}
          {message.role === "assistant" && message.message_id != null
            && <PastCards chat={chat} messageId={message.message_id} />}
        </Fragment>
      ))}
      {/* Normal messages are saved only when the reply ends, so the question is
          drawn from the generation itself (it also survives a page refresh). */}
      {gen?.mode === "message" && (
        <Message
          key="pending-question"
          chat={chat}
          message={{ message_id: null, role: "user", content: gen.prompt, attachments: gen.attachments }}
          busy
          isLast={false}
          live
        />
      )}
      {gen && <StreamingMessage gen={gen} />}
      {/* A failed reply saved nothing, so its cards would sit under the previous
          reply: the error comes first, then which message they belong to. */}
      {failed && chat.notice && <Notice error={chat.noticeIsError}>{chat.notice}</Notice>}
      {failed && (
        <p className="failed-turn">
          Done before the error, for your message “{chat.failedPrompt}”:
        </p>
      )}
      {/* Always after the reply, so it does not move when the reply is saved. */}
      {chat.toolResults.some(isCardResult) && <ToolResults chat={chat} />}
      {bulkTasks && <TaskSummary chat={chat} summary={bulkTasks} />}
      {chat.journalDrafts.length > 0 && (
        <div className="tool-results" aria-label="Journal drafts">
          {chat.journalDrafts.map((draft) => <JournalCard key={draft.proposal_id} chat={chat} draft={draft} />)}
        </div>
      )}
      {chat.trackerDrafts.length > 0 && (
        <div className="tool-results record-grid" aria-label="Record drafts">
          {chat.trackerDrafts.map((draft) => <TrackerCard key={draft.proposal_id} chat={chat} draft={draft} />)}
        </div>
      )}
      {chat.bookDrafts?.length > 0 && (
        <div className="tool-results" aria-label="Book drafts">
          {chat.bookDrafts.map((draft) => <BookCard key={draft.proposal_id} chat={chat} draft={draft} />)}
        </div>
      )}
      {chat.clearCards.length > 0 && (
        <div className="tool-results" aria-label="Delete requests">
          {chat.clearCards.map((card) => <ClearCard key={`${card.action}:${card.scope}`} chat={chat} card={card} />)}
        </div>
      )}
      {chat.loadError && <LoadError chat={chat} />}
      {chat.notice && !failed && <Notice error={chat.noticeIsError}>{chat.notice}</Notice>}
    </>
  );
}

export default function Thread() {
  const store = useStore();
  const logRef = useRef(null);
  const chat = store.activeChat();

  // Auto-scroll after every render, but only while the user is at the bottom.
  useLayoutEffect(() => {
    if (store.scroll.stickToBottom && logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  });

  return (
    <div
      id="log"
      aria-label="Conversation"
      ref={logRef}
      onScroll={(e) => {
        const log = e.currentTarget;
        store.scroll.stickToBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
      }}
    >
      <div id="thread" className="thread" aria-live="polite">
        <ThreadContent />
        {!chat && store.state.blankError && <Notice error>{store.state.blankError}</Notice>}
      </div>
    </div>
  );
}
