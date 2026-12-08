import { useState } from "react";
import { useStore } from "../StoreContext.js";
import { CardActions, CardLabel, Day } from "./draftParts.jsx";

const HEADINGS = { create: "Journal entry (draft)", edit: "Change journal entry", delete: "Delete journal entry" };
const YES = { create: "Save", edit: "Apply", delete: "Delete entry" };
const NO = { create: "Dismiss", edit: "Keep as is", delete: "Keep" };

const fieldsOf = (draft) => ({
  title: draft.title, content: draft.content, event_date: draft.event_date,
  category: draft.category, tags: draft.tags,
});
const formOf = (draft) => ({ ...fieldsOf(draft), tags: draft.tags.join(", ") });
/** Form values back to entry fields. */
const fieldsOfForm = (form) => ({
  ...form, tags: form.tags.split(",").map((tag) => tag.trim()).filter(Boolean),
});
export { Editor as JournalEditor, formOf as journalFormOf, fieldsOfForm as journalFieldsOf };
// An entry opened for the user to edit by hand changes nothing yet.
const OPENED = { heading: "Edit journal entry", yes: "Save changes", no: "Cancel" };

function Entry({ fields }) {
  return (
    <div className="pending-body">
      <h3 className="pending-title">{fields.title}</h3>
      {fields.content && <p className="pending-text">{fields.content}</p>}
      <div className="pending-meta">
        <Day iso={fields.event_date} />
        {fields.category && <span className="pending-category">{fields.category}</span>}
        {fields.tags.map((tag) => <span key={tag} className="pending-tag">{tag}</span>)}
      </div>
    </div>
  );
}

/** The entry as it is now, shown small above the proposed change. */
function Before({ fields }) {
  return (
    <div className="pending-before">
      <span className="pending-before-label">Now</span>
      <span className="pending-before-title">{fields.title}</span>
      {fields.content && <span className="pending-before-text">{fields.content}</span>}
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
      <div className="form-wide">{input("title", "Title", { maxLength: 200 })}</div>
      {input("event_date", "Date", { type: "date" })}
      <label>
        Category
        <select name="category" value={form.category}
          onChange={(event) => setForm({ ...form, category: event.target.value })}>
          <option value="work">work</option>
          <option value="personal">personal</option>
        </select>
      </label>
      <div className="form-wide">{input("tags", "Tags, separated by commas")}</div>
      <label className="form-wide">
        Text
        <textarea name="content" rows={5} value={form.content} maxLength={10000}
          onChange={(event) => setForm({ ...form, content: event.target.value })} />
      </label>
    </div>
  );
}

/** A journal change that happens only when the user confirms it. */
export default function JournalCard({ chat, draft }) {
  const { actions } = useStore();
  const opened = draft.action === "edit" && draft.unchanged;
  const [form, setForm] = useState(() => (opened ? formOf(draft) : null)); // set while editing
  const confirm = () => {
    const edits = form && fieldsOfForm(form);
    void actions.answerJournalDraft(chat, draft, true, edits);
  };
  const removing = draft.action === "delete";
  return (
    <article className={`pending-card journal-card${draft.done ? " is-done" : ""}${removing ? " is-removal" : ""}`}>
      <CardLabel done={Boolean(draft.done)}>
        {draft.done || (opened ? OPENED.heading : HEADINGS[draft.action])}
      </CardLabel>
      {draft.action === "edit" && draft.before && !opened && <Before fields={draft.before} />}
      {form && !draft.done ? <Editor form={form} setForm={setForm} /> : <Entry fields={draft} />}
      {draft.error && <p className="pending-error" role="alert">{draft.error}</p>}
      {!draft.done && (
        <CardActions
          busy={draft.busy}
          yes={opened ? OPENED.yes : YES[draft.action]}
          yesKind={removing ? "danger" : "primary"}
          onYes={confirm}
          edit="Edit"
          onEdit={!removing && !form ? () => setForm(formOf(draft)) : null}
          no={opened ? OPENED.no : NO[draft.action]}
          onNo={() => void actions.answerJournalDraft(chat, draft, false)}
        />
      )}
    </article>
  );
}
