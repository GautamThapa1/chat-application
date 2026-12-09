import { useStore } from "../StoreContext.js";
import { CardLabel } from "./draftParts.jsx";

/** A task the assistant marked done; Undo opens it again. */
export default function DoneCard({ chat, index, item }) {
  const { actions } = useStore();
  return (
    <article className={`pending-card done-card${item.undone ? " is-done" : ""}`}>
      <CardLabel done>{item.undone ? "Task open again" : "Task completed"}</CardLabel>
      <div className="pending-body">
        <h3 className="pending-title">{item.result.title}</h3>
      </div>
      {item.undoError && <p className="pending-error" role="alert">{item.undoError}</p>}
      {!item.undone && !item.gone && (
        <div className="pending-actions">
          <button type="button" className="button secondary" disabled={Boolean(item.undoing)}
            onClick={() => void actions.undoDone(chat, index)}>
            {item.undoing ? "Undoing…" : "Undo"}
          </button>
        </div>
      )}
    </article>
  );
}
