import { useState } from "react";
import { useStore } from "../StoreContext.js";
import { CardActions, CardLabel, Day } from "./draftParts.jsx";

// CATEGORIES in backend/service/tracker_units.py.
const CATEGORIES = ["food", "transport", "shopping", "bills", "health", "entertainment", "workout", "reading", "other"];
const SUFFIX = { km: " km", min: " min", pages: " pages", count: " times" };
const HEADINGS = { create: "New record", edit: "Change record", delete: "Delete record" };
const YES = { create: "Save", edit: "Apply", delete: "Delete record" };
const NO = { create: "Dismiss", edit: "Keep as is", delete: "Keep" };

// Records store "money" without a currency: one label for all of it, fixed at
// build time (VITE_TRACKER_CURRENCY; TRACKER_CURRENCY is the service's).
const CURRENCY = (import.meta.env.VITE_TRACKER_CURRENCY ?? "Rs").trim();

/** "Rs 1,250.5", "5 km", "28 min". */
export const formatAmount = ({ unit, amount }) => {
  const text = amount.toLocaleString("en-US", { maximumFractionDigits: 2 });
  if (unit === "money") return CURRENCY ? `${CURRENCY} ${text}` : text;
  return text + (SUFFIX[unit] || "");
};

const formOf = (draft) => ({
  category: draft.category, event_date: draft.event_date, note: draft.note,
  amounts: draft.amounts.map((a) => ({ unit: a.unit, amount: String(a.amount) })),
});

/** Form values back to record fields. */
const fieldsOfForm = (form) => ({
  ...form, amounts: form.amounts.map((a) => ({ unit: a.unit, amount: Number(a.amount) })),
});

export const amountsText = (amounts) => amounts.map(formatAmount).join(", ");

/** The amounts, large: the thing being recorded. A change shows the old value struck out. */
function Record({ fields, before }) {
  const changed = (name) => before && String(before[name] ?? "") !== String(fields[name] ?? "");
  return (
    <div className="pending-body">
      <p className="pending-amount">
        {before && amountsText(before.amounts) !== amountsText(fields.amounts) && (
          <>
            <s className="pending-was">{amountsText(before.amounts)}</s>
            <span className="pending-arrow" aria-label="changes to">→</span>
          </>
        )}
        {fields.amounts.map((amount) => (
          <span key={amount.unit} className="pending-figure">{formatAmount(amount)}</span>
        ))}
      </p>
      {fields.note && <p className="pending-note">{fields.note}</p>}
      <div className="pending-meta">
        <span className="pending-category">
          {changed("category") && <s className="pending-was">{before.category}</s>}
          {fields.category}
        </span>
        <span>
          {changed("event_date") && <s className="pending-was"><Day iso={before.event_date} /></s>}
          <Day iso={fields.event_date} />
        </span>
        {changed("note") && before.note && <span>was “{before.note}”</span>}
      </div>
    </div>
  );
}

function Editor({ form, setForm }) {
  const setAmount = (unit, value) => setForm({
    ...form, amounts: form.amounts.map((a) => (a.unit === unit ? { ...a, amount: value } : a)),
  });
  return (
    <div className="journal-form">
      {form.amounts.map((a) => (
        <label key={a.unit}>
          {a.unit === "money" ? (CURRENCY ? `Amount (${CURRENCY})` : "Amount")
            : `Amount (${SUFFIX[a.unit].trim()})`}
          <input name={`amount-${a.unit}`} type="number" min="0" step="0.01" value={a.amount}
            onChange={(event) => setAmount(a.unit, event.target.value)} />
        </label>
      ))}
      <label>
        Category
        <select name="category" value={form.category}
          onChange={(event) => setForm({ ...form, category: event.target.value })}>
          {CATEGORIES.map((name) => <option key={name} value={name}>{name}</option>)}
        </select>
      </label>
      <label>
        Date
        <input name="event_date" type="date" value={form.event_date}
          onChange={(event) => setForm({ ...form, event_date: event.target.value })} />
      </label>
      <label>
        Note
        <input name="note" maxLength={200} value={form.note}
          onChange={(event) => setForm({ ...form, note: event.target.value })} />
      </label>
    </div>
  );
}

export { Editor as TrackerEditor, formOf as trackerFormOf, fieldsOfForm as trackerFieldsOf };

/** A tracker record that is saved only when the user confirms it. */
export default function TrackerCard({ chat, draft }) {
  const { actions } = useStore();
  const [form, setForm] = useState(null); // set while editing
  const confirm = () => {
    const edits = form && fieldsOfForm(form);
    void actions.answerTrackerDraft(chat, draft, true, edits);
  };
  const before = draft.action === "edit" ? draft.before : null;
  const removing = draft.action === "delete";
  return (
    <article className={`pending-card tracker-card${draft.done ? " is-done" : ""}${removing ? " is-removal" : ""}`}>
      <CardLabel done={Boolean(draft.done)}>{draft.done || HEADINGS[draft.action]}</CardLabel>
      {form && !draft.done
        ? <Editor form={form} setForm={setForm} />
        : <Record fields={draft} before={before} />}
      {draft.error && <p className="pending-error" role="alert">{draft.error}</p>}
      {!draft.done && (
        <CardActions
          busy={draft.busy}
          yes={YES[draft.action]}
          yesKind={removing ? "danger" : "primary"}
          onYes={confirm}
          edit="Edit"
          onEdit={!form && !removing ? () => setForm(formOf(draft)) : null}
          no={NO[draft.action]}
          onNo={() => void actions.answerTrackerDraft(chat, draft, false)}
        />
      )}
    </article>
  );
}
