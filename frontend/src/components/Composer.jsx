import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { attachmentUrl, isPdf, pagesLabel } from "../chatStore.js";
import { DOCUMENT_TYPES, documentStatus, isWorking } from "../documentsStore.js";
import { useStore } from "../StoreContext.js";
import Icon from "./Icon.jsx";
import Spinner from "./Spinner.jsx";

// A pending upload the server no longer has shows a marker; it can still be removed.
function PendingImage({ item }) {
  const [expired, setExpired] = useState(false);
  if (isPdf(item)) {
    return (
      <span className="attachment-file">
        <Icon name="file" />
        <span className="attachment-file-name">{item.filename}</span>
        <small>{pagesLabel(item.pages)}</small>
      </span>
    );
  }
  if (expired) return <span className="attachment-expired">Image expired</span>;
  return <img src={attachmentUrl(item.id)} alt={item.filename} onError={() => setExpired(true)} />;
}

/** The attach button; while documents are on, it asks what the file is for. */
function AttachButton({ onAttach }) {
  const { state, actions } = useStore();
  const { enabled, uploading } = state.documents;
  const [open, setOpen] = useState(false);
  const boxRef = useRef(null);
  const buttonRef = useRef(null);
  const documentRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    boxRef.current?.querySelector('[role="menuitem"]')?.focus();
    const outside = (event) => {
      if (!boxRef.current?.contains(event.target)) setOpen(false);
    };
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [open]);

  if (!enabled) {
    return (
      <button type="button" className="attach-button" title="Attach files" aria-label="Add files" onClick={onAttach}>
        <Icon name="paperclip" />
      </button>
    );
  }

  const choose = (action) => {
    setOpen(false);
    buttonRef.current?.focus();
    action();
  };
  const onKeyDown = (event) => {
    if (event.key === "Escape") {
      event.stopPropagation();
      choose(() => {});
    } else if (event.key === "Tab") {
      setOpen(false);
    } else if (["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
      event.preventDefault();
      const items = [...boxRef.current.querySelectorAll('[role="menuitem"]:not(:disabled)')];
      const at = items.indexOf(document.activeElement);
      const next = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: -1 }[event.key];
      items.at(next % items.length).focus();
    }
  };
  return (
    <div className="attach" ref={boxRef}>
      <input id="chat-document-file" ref={documentRef} type="file" className="visually-hidden"
        accept={DOCUMENT_TYPES} tabIndex={-1} aria-label="Document to add"
        onChange={(event) => {
          const [file] = event.target.files;
          event.target.value = "";
          void actions.addDocumentFromChat(file);
        }} />
      <button ref={buttonRef} type="button" className="attach-button" title="Add files" aria-label="Add files"
        aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
        <Icon name="paperclip" />
      </button>
      {open && (
        <div className="attach-menu" role="menu" aria-label="Add files" onKeyDown={onKeyDown}>
          <button type="button" role="menuitem" tabIndex={-1} onClick={() => choose(onAttach)}>
            Attach to this message
            <small>Luma reads it for this reply</small>
          </button>
          <button type="button" role="menuitem" tabIndex={-1} disabled={Boolean(uploading)}
            onClick={() => choose(() => documentRef.current?.click())}>
            Add to Documents
            <small>Kept, so you can ask about it in any chat</small>
          </button>
        </div>
      )}
    </div>
  );
}

/** The document added from the chat, and how far it is. */
function DocumentLine() {
  const { state, actions } = useStore();
  const { added } = state.documents;
  if (!added) return null;
  return (
    <div className={`document-line${added.error ? " is-error" : ""}`} role={added.error ? "alert" : "status"}>
      <Icon name="file" />
      <span className="document-line-title">{added.title}</span>
      <span className="document-line-status">
        {!added.error && isWorking(added) && <Spinner />}{added.error || documentStatus(added)}
      </span>
      {!added.error && (
        <button type="button" className="link-button" onClick={() => void actions.openDocuments()}>Open</button>
      )}
      <button type="button" className="icon-button" title="Dismiss" aria-label="Dismiss" onClick={actions.dismissAdded}>
        <Icon name="failed" />
      </button>
    </div>
  );
}

/** The files in a paste, or none when it is really text: copied cells and rich
 * text bring a picture of themselves along. A copied file may bring its name. */
function pastedFiles(clipboard) {
  const files = [...(clipboard?.files || [])];
  return clipboard?.getData("text/html") && clipboard.getData("text/plain") ? [] : files;
}

export default function Composer() {
  const store = useStore();
  const { state, actions } = store;
  const inputRef = useRef(null);
  const gen = store.activeChat()?.generation;
  const generating = Boolean(gen);
  const chat = store.activeChat();
  const pending = chat?.pending ?? [];
  const fileRef = useRef(null);
  // A touch keyboard has no Shift+Enter, so there Enter makes a new line.
  const touch = Boolean(globalThis.matchMedia?.("(pointer: coarse)").matches);

  useEffect(() => {
    inputRef.current?.focus();
  }, [state.inputFocusSeq]);

  // Grow with the text, up to 200px.
  useLayoutEffect(() => {
    const input = inputRef.current;
    if (!input) return;
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
  }, [state.input]);

  return (
    <form
      id="form"
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        void actions.submitComposer();
      }}
    >
      <DocumentLine />
      <div className="composer-box">
        <input
          ref={fileRef}
          type="file"
          className="visually-hidden"
          accept="image/png,image/jpeg,application/pdf"
          multiple
          tabIndex={-1}
          aria-label="Attach files"
          onChange={(e) => {
            const files = [...e.target.files];
            e.target.value = "";
            void actions.uploadAttachments(files);
          }}
        />
        <AttachButton onAttach={() => fileRef.current?.click()} />
        <div className="composer-main">
          {pending.length > 0 && (
            <ul className="attachment-chips" aria-label="Attached files">
              {pending.map((item) => (
                <li className="attachment-chip" key={item.key}>
                  {item.id === null ? (
                    <span className="attachment-uploading" role="status">Uploading {item.filename}…</span>
                  ) : (
                    <PendingImage item={item} />
                  )}
                  <button
                    type="button"
                    aria-label={`Remove ${item.filename}`}
                    title="Remove"
                    onClick={() => actions.removePendingAttachment(chat, item)}
                  >
                    <Icon name="failed" />
                  </button>
                </li>
              ))}
            </ul>
          )}
          <textarea
          id="input"
          ref={inputRef}
          rows={1}
          autoComplete="off"
          placeholder="Message Luma…"
          aria-label="Message"
          value={state.input}
          onChange={(e) => actions.setInput(e.target.value)}
          onPaste={(e) => {
            const files = pastedFiles(e.clipboardData);
            if (!files.length) return;
            e.preventDefault();
            void actions.uploadAttachments(files);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !touch && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              e.currentTarget.form.requestSubmit();
            }
          }}
          />
        </div>
        {/* The send button turns into Stop while THIS conversation is generating. */}
        <button
          id="send"
          className={`send-button${generating ? " stop" : ""}`}
          type={generating ? "button" : "submit"}
          title={generating ? "Stop generating" : "Send"}
          aria-label={generating ? "Stop generating" : "Send message"}
          disabled={generating ? Boolean(gen.finishing || gen.stopRequested) : !actions.canSubmit()}
          onClick={generating ? actions.stopActiveGeneration : undefined}
        >
          <Icon name={generating ? "stop" : "send"} />
        </button>
      </div>
      {!touch && <p className="composer-note">Enter to send · Shift+Enter for a new line</p>}
    </form>
  );
}
