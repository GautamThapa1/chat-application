import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { attachmentUrl, isPdf, pagesLabel } from "../chatStore.js";
import { useStore } from "../StoreContext.js";
import Icon from "./Icon.jsx";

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
        <button
          type="button"
          className="attach-button"
          title="Attach files"
          aria-label="Add files"
          onClick={() => fileRef.current?.click()}
        >
          <Icon name="paperclip" />
        </button>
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
