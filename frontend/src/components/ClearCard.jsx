import { useStore } from "../StoreContext.js";
import { CardActions, CardLabel } from "./draftParts.jsx";

const NOUNS = {
  clear_notes: ["note", "notes"],
  clear_tasks: ["task", "tasks"],
  clear_memories: ["memory", "memories"],
  clear_journal: ["journal entry", "journal entries"],
};

/** "12 tasks", "1 food record", "3 records". */
function amount(card, count) {
  const [one, many] = NOUNS[card.action]
    || [`${card.scope ? `${card.scope} ` : ""}record`, `${card.scope ? `${card.scope} ` : ""}records`];
  return `${count} ${count === 1 ? one : many}`;
}

// A single delete: one note, task or memory, named by its title.
const SINGLE = { delete_note: "note", delete_task: "task", delete_memory: "memory" };
const capital = (word) => word[0].toUpperCase() + word.slice(1);

/** A delete that happens only when the user presses Delete all (or Delete). */
export default function ClearCard({ chat, card }) {
  const { actions } = useStore();
  const single = SINGLE[card.action];
  const label = single
    ? (card.done ? `${capital(single)} deleted` : `Delete ${single}`)
    : (card.done ? `Deleted ${amount(card, card.deleted)}` : "Delete all");
  const title = single ? `Delete ${single} “${card.title}”?` : `Delete all ${amount(card, card.count)}?`;
  return (
    <article className={`pending-card clear-card is-removal${card.done ? " is-done" : ""}`}>
      <CardLabel done={Boolean(card.done)}>{label}</CardLabel>
      <div className="pending-body">
        <h3 className="pending-title">{title}</h3>
        {!card.done && <p className="pending-text">This can't be undone.</p>}
      </div>
      {card.error && <p className="pending-error" role="alert">{card.error}</p>}
      {!card.done && (
        <CardActions
          busy={card.busy}
          yes={single ? "Delete" : "Delete all"}
          yesKind="danger"
          onYes={() => void actions.answerClearCard(chat, card, true)}
          no="Keep"
          onNo={() => void actions.answerClearCard(chat, card, false)}
        />
      )}
    </article>
  );
}
