import { useState } from "react";
import { useStore } from "../StoreContext.js";
import { CardActions, CardLabel, TextEditor } from "./draftParts.jsx";

const formOf = (result) => ({ title: result.title || "", content: result.content || "" });

/** A memory the reply saved: already kept, so the card offers Edit and Undo. */
export default function MemoryCard({ chat, index, item }) {
  const { actions } = useStore();
  const [form, setForm] = useState(null);
  const editing = Boolean(item.editing) && form;
  const busy = Boolean(item.saving || item.undoing);
  return (
    <article className={`pending-card memory-card${item.undone ? " is-done is-removal" : ""}`}>
      <CardLabel done>{item.undone ? "Memory removed" : "Memory saved"}</CardLabel>
      {editing ? <TextEditor form={form} setForm={setForm} /> : (
        <div className="pending-body">
          {item.result.title && <h3 className="pending-title">{item.result.title}</h3>}
          {item.result.content && <p className="pending-text">{item.result.content}</p>}
        </div>
      )}
      {item.editError && <p className="pending-error" role="alert">{item.editError}</p>}
      {!item.undone && (editing ? (
        <CardActions
          busy={busy}
          yes={item.saving ? "Saving…" : "Save changes"}
          onYes={() => void actions.saveMemory(chat, index, form)}
          no="Cancel"
          onNo={() => actions.editMemory(chat, index, false)}
        />
      ) : (
        <div className="pending-actions">
          <button type="button" className="button secondary" disabled={busy}
            onClick={() => {
              setForm(formOf(item.result));
              actions.editMemory(chat, index, true);
            }}>
            Edit
          </button>
          <button type="button" className="button secondary" disabled={busy}
            onClick={() => void actions.undoMemory(chat, index)}>
            {item.undoing ? "Undoing…" : "Undo"}
          </button>
        </div>
      ))}
    </article>
  );
}
