import { UNDO_TOOLS, undoKind } from "../chatStore.js";
import { CardLabel } from "./draftParts.jsx";
import { dueText } from "./library/TaskList.jsx";

const LABELS = {
  update_note: "Note updated",
  update_memory: "Memory updated",
  update_task: "Task deadline updated",
};

const due = (task) => {
  const text = dueText(task);
  return text ? `Due ${text}` : "No deadline";
};

/** A note or memory: the new text, with what it replaced shown small above. */
function TextChange({ before, after }) {
  return (
    <>
      <div className="pending-before">
        <span className="pending-before-label">Was</span>
        <span className="pending-before-title">{before.title}</span>
        {before.content && <span className="pending-before-text">{before.content}</span>}
      </div>
      <div className="pending-body">
        <h3 className="pending-title">{after.title}</h3>
        {after.content && <p className="pending-text">{after.content}</p>}
      </div>
    </>
  );
}

/** A task: its old name if it was renamed, and the old deadline struck out
 * before the new one if it moved. */
function TaskChange({ before, after }) {
  const moved = due(before) !== due(after);
  return (
    <>
    {before.title !== after.title && (
      <div className="pending-before">
        <span className="pending-before-label">Was</span>
        <span className="pending-before-title">{before.title}</span>
      </div>
    )}
    <div className="pending-body">
      <h3 className="pending-title">{after.title}</h3>
      {(moved || dueText(after)) && (
        <div className="pending-meta">
          <span>
            {moved && (
              <>
                <s className="pending-was">{due(before)}</s>
                <span className="pending-arrow" aria-label="changed to"> → </span>
              </>
            )}
            {due(after)}
          </span>
        </div>
      )}
    </div>
    </>
  );
}

/** One of the assistant's updates, already made; Undo writes back what it replaced. */
export default function UndoCard({ item, onUndo }) {
  const { before, after } = item.result.undo;
  const kind = undoKind(item);
  const label = item.result.status === UNDO_TOOLS[kind].renamed ? "Task updated" : LABELS[kind];
  const Change = kind === "update_task" ? TaskChange : TextChange;
  return (
    <article className={`pending-card undo-card${item.undone ? " is-done" : ""}`}>
      <CardLabel done>{item.undone ? "Change undone" : label}</CardLabel>
      <Change before={before} after={after} />
      {item.undoError && <p className="pending-error" role="alert">{item.undoError}</p>}
      {!item.undone && !item.gone && (
        <div className="pending-actions">
          <button type="button" className="button secondary" disabled={Boolean(item.undoing)}
            onClick={() => void onUndo()}>
            {item.undoing ? "Undoing…" : "Undo"}
          </button>
        </div>
      )}
    </article>
  );
}
