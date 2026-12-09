import { useState } from "react";
import { useStore } from "../../StoreContext.js";
import Markdown from "../Markdown.jsx";
import { JournalEditor, journalFieldsOf, journalFormOf } from "../JournalCard.jsx";
import { EditForm, ItemActions, ItemRow, plainPreview } from "./parts.jsx";

const MONTH = new Intl.DateTimeFormat("en-GB", { month: "long", year: "numeric" });
const WEEKDAY = new Intl.DateTimeFormat("en-GB", { weekday: "short" });

const localDate = (iso) => {
  const [year, month, day] = iso.split("-").map(Number);
  return new Date(year, month - 1, day);
};

function Editing({ entry }) {
  const { actions } = useStore();
  const [form, setForm] = useState(() => journalFormOf(entry));
  return (
    <EditForm section="journal" id={entry.entry_id}
      onSave={() => void actions.saveLibraryEdit("journal", entry.entry_id, journalFieldsOf(form))}>
      <JournalEditor form={form} setForm={setForm} />
    </EditForm>
  );
}

function Entry({ entry }) {
  const { state, actions } = useStore();
  const editing = state.library.journal.editing === entry.entry_id;
  const date = localDate(entry.event_date);
  return (
    <ItemRow
      section="journal"
      item={entry}
      lead={
        <span className="journal-day" aria-hidden="true">
          <span className="journal-day-number">{date.getDate()}</span>
          <span className="journal-day-name">{WEEKDAY.format(date)}</span>
        </span>
      }
      title={entry.title}
      onDelete={() => void actions.deleteLibraryItem("journal", entry.entry_id)}
      meta={
        <>
          <span className="library-preview">{plainPreview(entry.content)}</span>
          <span className="library-date">{entry.category}</span>
        </>
      }
    >
      {editing ? <Editing entry={entry} /> : (
        <>
          <Markdown text={entry.content} />
          {entry.tags.length > 0 && (
            <p className="library-tags">
              {entry.tags.map((tag) => <span key={tag} className="pending-tag">{tag}</span>)}
            </p>
          )}
          <ItemActions section="journal" id={entry.entry_id} />
        </>
      )}
    </ItemRow>
  );
}

/** Entries by month, newest first, with the day of the month in the margin. */
export default function JournalList() {
  const { state } = useStore();
  const groups = [];
  for (const entry of state.library.journal.items) {
    const month = MONTH.format(localDate(entry.event_date));
    if (groups.at(-1)?.month !== month) groups.push({ month, entries: [] });
    groups.at(-1).entries.push(entry);
  }
  return groups.map(({ month, entries }) => (
    <section key={month} className="library-section" aria-label={month}>
      <h3 className="library-group">{month}</h3>
      <ul className="library-list">
        {entries.map((entry) => <Entry key={entry.entry_id} entry={entry} />)}
      </ul>
    </section>
  ));
}
