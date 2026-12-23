import { useState } from "react";
import { useStore } from "../../StoreContext.js";
import { formatDay } from "../draftParts.jsx";
import {
  TrackerEditor, amountsText, formatAmount, trackerFieldsOf, trackerFormOf,
} from "../TrackerCard.jsx";
import { EditForm, ItemActions, ItemRow } from "./parts.jsx";

const MONTH = new Intl.DateTimeFormat("en-GB", { month: "long" });

function Editing({ record }) {
  const { actions } = useStore();
  const [form, setForm] = useState(() => trackerFormOf(record));
  return (
    <EditForm section="trackers" id={record.record_id}
      onSave={() => void actions.saveLibraryEdit("trackers", record.record_id, trackerFieldsOf(form))}>
      <TrackerEditor form={form} setForm={setForm} />
    </EditForm>
  );
}

function Record({ record }) {
  const { state, actions } = useStore();
  const editing = state.library.trackers.editing === record.record_id;
  return (
    <ItemRow
      section="trackers"
      item={record}
      title={[amountsText(record.amounts), record.note].filter(Boolean).join(" · ")}
      onDelete={() => void actions.deleteLibraryItem("trackers", record.record_id)}
      meta={
        <span className="library-date">
          <span className="pending-category">{record.category}</span>, {formatDay(record.event_date)}
        </span>
      }
    >
      {editing ? <Editing record={record} /> : (
        <>
          {record.note && <p className="library-note">{record.note}</p>}
          <ItemActions section="trackers" id={record.record_id} />
        </>
      )}
    </ItemRow>
  );
}

/** This month's totals per unit; units are never added together. */
function MonthTotals() {
  const { state } = useStore();
  const { month, monthTotals } = state.library.trackers;
  if (!month || !monthTotals.length) return null;
  const [year, number] = month.split("-").map(Number);
  return (
    <div className="tracker-month">
      <p className="tracker-month-label">So far in {MONTH.format(new Date(year, number - 1, 1))}</p>
      <p className="tracker-month-figures">
        {monthTotals.map((total) => (
          <span key={total.unit} className="tracker-figure">{formatAmount(total)}</span>
        ))}
      </p>
    </div>
  );
}

export default function TrackerList() {
  const { state } = useStore();
  return (
    <>
      <MonthTotals />
      <ul className="library-list">
        {state.library.trackers.items.map((record) => <Record key={record.record_id} record={record} />)}
      </ul>
    </>
  );
}
