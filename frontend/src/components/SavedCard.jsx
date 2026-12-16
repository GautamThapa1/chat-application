import { useState } from "react";
import { useStore } from "../StoreContext.js";
import { CardActions, CardLabel, TextEditor } from "./draftParts.jsx";
import { TaskFields, dueText, localInput } from "./library/TaskList.jsx";

// By tool: the card's class and its label while kept and once undone.
const KINDS = {
  save_memory: { kind: "memory", saved: "Memory saved", removed: "Memory removed" },
  save_note: { kind: "note", saved: "Note added", removed: "Note removed" },
  create_task: { kind: "task", saved: "Task added", removed: "Task removed" },
};

const isTask = (item) => item.tool === "create_task";

function formOf(item) {
  if (isTask(item)) return { title: item.result.title || "", due_at_local: localInput(item.result) };
  return { title: item.result.title || "", content: item.result.content || "" };
}

/** What the card shows: a note or memory's text, or a task's deadline. */
function Saved({ item }) {
  const { title, content } = item.result;
  // A day with no time was set for 9 am by the server, which says so.
  const noTime = /\(no time given\)$/.test(item.result.due_at_local_display || "");
  const day = isTask(item) ? dueText(item.result) : "";
  const due = day && noTime ? `${day} (no time given)` : day;
  return (
    <div className="pending-body">
      {title && <h3 className="pending-title">{title}</h3>}
      {isTask(item) ? (
        <div className="pending-meta"><span>{due ? `Due ${due}` : "No deadline"}</span></div>
      ) : content && <p className="pending-text">{content}</p>}
    </div>
  );
}

/** Something the assistant added: already kept, so the card offers Edit and Undo. */
export default function SavedCard({ chat, index, item }) {
  const { actions } = useStore();
  const [form, setForm] = useState(null);
  const [start, setStart] = useState(null); // the form as opened, to see what changed
  const { kind, saved, removed } = KINDS[item.tool];
  const editing = Boolean(item.editing) && form;
  const busy = Boolean(item.saving || item.undoing);
  const save = () => {
    const fields = { ...form };
    // A deadline the user did not touch is left as it is.
    if (isTask(item) && form.due_at_local === start.due_at_local) delete fields.due_at_local;
    void actions.saveSaved(chat, index, fields);
  };
  const open = () => {
    const values = formOf(item);
    setForm(values);
    setStart(values);
    actions.editSaved(chat, index, true);
  };
  return (
    <article className={`pending-card saved-card ${kind}-card${item.undone ? " is-done is-removal" : ""}`}>
      <CardLabel done>{item.undone ? removed : saved}</CardLabel>
      {!editing && <Saved item={item} />}
      {editing && (isTask(item)
        ? <TaskFields form={form} setForm={setForm} />
        : <TextEditor form={form} setForm={setForm} />)}
      {item.editError && <p className="pending-error" role="alert">{item.editError}</p>}
      {!item.undone && (editing ? (
        <CardActions
          busy={busy}
          yes={item.saving ? "Saving…" : "Save changes"}
          onYes={save}
          no="Cancel"
          onNo={() => actions.editSaved(chat, index, false)}
        />
      ) : (
        <div className="pending-actions">
          <button type="button" className="button secondary" disabled={busy} onClick={open}>
            Edit
          </button>
          {!item.result.changed_since && (
            <button type="button" className="button secondary" disabled={busy}
              onClick={() => void actions.undoSaved(chat, index)}>
              {item.undoing ? "Undoing…" : "Undo"}
            </button>
          )}
        </div>
      ))}
    </article>
  );
}
