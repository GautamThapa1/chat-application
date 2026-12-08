import { useState } from "react";
import { useStore } from "../StoreContext.js";

// CATEGORIES in backend/service/tracker_units.py.
const CATEGORIES = ["food", "transport", "shopping", "bills", "health", "entertainment", "workout", "reading", "other"];
const SUFFIX = { km: " km", min: " min", pages: " pages", count: " times" };
const HEADINGS = { create: "New record", edit: "Change record" };
const YES = { create: "Save", edit: "Apply" };
const NO = { create: "Dismiss", edit: "Keep as is" };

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

function Record({ fields }) {
  return (
    <div className="tool-result-content">
      <strong>{fields.amounts.map(formatAmount).join(" · ")}</strong>
      <div>{[fields.category, fields.event_date, fields.note].filter(Boolean).join(" · ")}</div>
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

/** A tracker record that is saved only when the user confirms it. */
export default function TrackerCard({ chat, draft }) {
  const { actions } = useStore();
  const [form, setForm] = useState(null); // set while editing
  const confirm = () => {
    const edits = form && {
      ...form, amounts: form.amounts.map((a) => ({ unit: a.unit, amount: Number(a.amount) })),
    };
    void actions.answerTrackerDraft(chat, draft, true, edits);
  };
  return (
    <div className="tool-result tracker-card">
      <div className="tool-result-title">{draft.done || HEADINGS[draft.action]}</div>
      {draft.action === "edit" && draft.before && (
        <>
          <small>Now</small>
          <Record fields={draft.before} />
          <small>After the change</small>
        </>
      )}
      {form && !draft.done ? <Editor form={form} setForm={setForm} /> : <Record fields={draft} />}
      {draft.error && <div role="alert">{draft.error}</div>}
      {!draft.done && (
        <div className="actions">
          <button type="button" className="button primary" disabled={draft.busy} onClick={confirm}>
            {YES[draft.action]}
          </button>
          {!form && (
            <button type="button" className="button secondary" disabled={draft.busy}
              onClick={() => setForm(formOf(draft))}>
              Edit
            </button>
          )}
          <button type="button" className="button secondary" disabled={draft.busy}
            onClick={() => void actions.answerTrackerDraft(chat, draft, false)}>
            {NO[draft.action]}
          </button>
        </div>
      )}
    </div>
  );
}
