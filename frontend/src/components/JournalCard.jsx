import { useState } from "react";
import { useStore } from "../StoreContext.js";

const HEADINGS = { create: "Journal entry (draft)", edit: "Change journal entry", delete: "Delete journal entry" };
const YES = { create: "Save", edit: "Apply", delete: "Delete entry" };
const NO = { create: "Dismiss", edit: "Keep as is", delete: "Keep" };

const fieldsOf = (draft) => ({
  title: draft.title, content: draft.content, event_date: draft.event_date,
  category: draft.category, tags: draft.tags,
});

function Entry({ fields }) {
  return (
    <div className="tool-result-content">
      <strong>{fields.title}</strong>
      <div>{[fields.event_date, fields.category, fields.tags.join(", ")].filter(Boolean).join(" · ")}</div>
      <div>{fields.content}</div>
    </div>
  );
}

function Editor({ form, setForm }) {
  const input = (name, label, props = {}) => (
    <label>
      {label}
      <input name={name} value={form[name]} {...props}
        onChange={(event) => setForm({ ...form, [name]: event.target.value })} />
    </label>
  );
  return (
    <div className="journal-form">
      {input("title", "Title", { maxLength: 200 })}
      {input("event_date", "Date", { type: "date" })}
      <label>
        Category
        <select name="category" value={form.category}
          onChange={(event) => setForm({ ...form, category: event.target.value })}>
          <option value="work">work</option>
          <option value="personal">personal</option>
        </select>
      </label>
      {input("tags", "Tags (comma separated)")}
      <label>
        Text
        <textarea name="content" value={form.content} maxLength={10000}
          onChange={(event) => setForm({ ...form, content: event.target.value })} />
      </label>
    </div>
  );
}

/** A journal change that happens only when the user confirms it. */
export default function JournalCard({ chat, draft }) {
  const { actions } = useStore();
  const [form, setForm] = useState(null); // set while editing
  const confirm = () => {
    const edits = form && {
      ...form, tags: form.tags.split(",").map((tag) => tag.trim()).filter(Boolean),
    };
    void actions.answerJournalDraft(chat, draft, true, edits);
  };
  return (
    <div className="tool-result journal-card">
      <div className="tool-result-title">{draft.done || HEADINGS[draft.action]}</div>
      {draft.action === "edit" && draft.before && (
        <>
          <small>Now</small>
          <Entry fields={draft.before} />
          <small>After the change</small>
        </>
      )}
      {form && !draft.done ? <Editor form={form} setForm={setForm} /> : <Entry fields={draft} />}
      {draft.error && <div role="alert">{draft.error}</div>}
      {!draft.done && (
        <div className="actions">
          <button type="button" className={`button ${draft.action === "delete" ? "danger" : "primary"}`}
            disabled={draft.busy} onClick={confirm}>
            {YES[draft.action]}
          </button>
          {draft.action !== "delete" && !form && (
            <button type="button" className="button secondary" disabled={draft.busy}
              onClick={() => setForm({ ...fieldsOf(draft), tags: draft.tags.join(", ") })}>
              Edit
            </button>
          )}
          <button type="button" className="button secondary" disabled={draft.busy}
            onClick={() => void actions.answerJournalDraft(chat, draft, false)}>
            {NO[draft.action]}
          </button>
        </div>
      )}
    </div>
  );
}
