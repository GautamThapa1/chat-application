import { useStore } from "../StoreContext.js";
import { CardActions, CardLabel, Day } from "./draftParts.jsx";

/** "★★★★☆" for a rating of 1 to 5; nothing for 0. */
export const stars = (rating) => (rating ? "★".repeat(rating) + "☆".repeat(5 - rating) : "");

/** A book the user finished, saved only when they press Save. */
export default function BookCard({ chat, draft }) {
  const { actions } = useStore();
  return (
    <article className={`pending-card book-card${draft.done ? " is-done" : ""}`}>
      <CardLabel done={Boolean(draft.done)}>{draft.done || "Book read"}</CardLabel>
      <h3 className="pending-title">{draft.title}</h3>
      <div className="pending-meta">
        {draft.author && <span>{draft.author}</span>}
        <span>finished <Day iso={draft.finished_on} /></span>
        {draft.rating > 0 && <span aria-label={`${draft.rating} out of 5`}>{stars(draft.rating)}</span>}
      </div>
      {draft.error && <p className="pending-error" role="alert">{draft.error}</p>}
      {!draft.done && (
        <CardActions
          busy={draft.busy}
          yes="Save"
          onYes={() => void actions.answerBookDraft(chat, draft, true)}
          no="Dismiss"
          onNo={() => void actions.answerBookDraft(chat, draft, false)}
        />
      )}
    </article>
  );
}
