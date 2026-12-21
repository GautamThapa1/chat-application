import { useState } from "react";
import { useStore } from "../../StoreContext.js";
import { formatDay } from "../draftParts.jsx";
import { EditForm, ItemActions, ItemRow } from "./parts.jsx";

/** "Tue 8 Dec, 5 pm" in the task's own timezone. */
export function dueText(task) {
  if (task.due_at_utc) {
    const due = new Date(task.due_at_utc);
    if (Number.isNaN(due.getTime())) return "";
    let timeZone = task.timezone || undefined;
    try {
      new Intl.DateTimeFormat("en-GB", { timeZone });
    } catch {
      timeZone = undefined; // an unknown zone: show the browser's time
    }
    const sameYear = due.getFullYear() === new Date().getFullYear();
    const day = new Intl.DateTimeFormat("en-GB", {
      timeZone, weekday: "short", day: "numeric", month: "short", ...(sameYear ? {} : { year: "numeric" }),
    }).format(due).replace(/^(\w+),/, "$1"); // "Thu, 7 Jan 2027" -> "Thu 7 Jan 2027"
    const time = new Intl.DateTimeFormat("en-US", { timeZone, hour: "numeric", minute: "2-digit" })
      .format(due).replace(":00", "").toLowerCase();
    return `${day}, ${time}`;
  }
  return task.legacy_due_date ? formatDay(task.legacy_due_date) : "";
}

/** "Mon 21 Dec": the day a task was added. `created_at` is UTC ("2026-12-21 10:00:00"); the day
 * is the one in the task's own timezone. Empty when it cannot be read. */
export function addedText(task) {
  const added = new Date(`${String(task.created_at || "").replace(" ", "T")}Z`);
  if (Number.isNaN(added.getTime())) return "";
  let timeZone = task.timezone || undefined;
  try {
    new Intl.DateTimeFormat("en-GB", { timeZone });
  } catch {
    timeZone = undefined; // an unknown zone: show the browser's day
  }
  const year = (date) => new Intl.DateTimeFormat("en-GB", { timeZone, year: "numeric" }).format(date);
  return new Intl.DateTimeFormat("en-GB", {
    timeZone, weekday: "short", day: "numeric", month: "short",
    ...(year(added) === year(new Date()) ? {} : { year: "numeric" }),
  }).format(added).replace(/^(\w+),/, "$1");
}

/** When a task was added, muted like a note's date; nothing if it is unknown. */
export function Added({ task }) {
  const text = addedText(task);
  return text ? <span className="library-date">Added {text}</span> : null;
}

export function Due({ task }) {
  const text = dueText(task);
  if (!text) return null;
  const overdue = !task.completed && task.due_at_utc && new Date(task.due_at_utc) < new Date();
  return (
    <span className={`due${overdue ? " overdue" : ""}`}>
      {overdue ? `Overdue: ${text}` : `Due ${text}`}
    </span>
  );
}

const pad = (n) => String(n).padStart(2, "0");

/** The deadline as a datetime-local value in the browser's time, or "". */
export function localInput(task) {
  const due = task.due_at_utc ? new Date(task.due_at_utc) : null;
  if (!due || Number.isNaN(due.getTime())) return "";
  return `${due.getFullYear()}-${pad(due.getMonth() + 1)}-${pad(due.getDate())}`
    + `T${pad(due.getHours())}:${pad(due.getMinutes())}`;
}

/** A task's title and deadline fields, for the sidebar and the chat card. */
export function TaskFields({ form, setForm, legacyDate = "" }) {
  return (
    <div className="journal-form">
      <label className="form-wide">
        Task
        <input name="title" value={form.title} maxLength={200}
          onChange={(event) => setForm({ ...form, title: event.target.value })} />
      </label>
      <label className="form-wide">
        Due
        <input name="due_at_local" type="datetime-local" value={form.due_at_local}
          onChange={(event) => setForm({ ...form, due_at_local: event.target.value })} />
      </label>
      {legacyDate && (
        <p className="library-note">Was due {formatDay(legacyDate)}. Pick a time to change it.</p>
      )}
    </div>
  );
}

/** Title and deadline. The server reads the deadline in the user's timezone. */
function Editing({ task }) {
  const { actions } = useStore();
  const [start] = useState(() => localInput(task));
  const [form, setForm] = useState(() => ({ title: task.title, due_at_local: start }));
  const save = () => {
    const fields = { title: form.title };
    if (form.due_at_local !== start) fields.due_at_local = form.due_at_local;
    void actions.saveLibraryEdit("tasks", task.task_id, fields);
  };
  return (
    <EditForm section="tasks" id={task.task_id} onSave={save}>
      <TaskFields form={form} setForm={setForm} legacyDate={start ? "" : task.legacy_due_date} />
    </EditForm>
  );
}

/** A task: the checkbox ticks it; the title opens it (Edit inside), like every library row. */
function Task({ task }) {
  const { state, actions } = useStore();
  const editing = state.library.tasks.editing === task.task_id;
  return (
    <ItemRow
      section="tasks"
      item={task}
      className={`task${task.completed ? " done" : ""}`}
      lead={<TaskBox task={task} />}
      title={task.title}
      meta={<><Added task={task} /><Due task={task} /></>}
      onDelete={() => void actions.deleteTask(task.task_id)}
    >
      {editing ? <Editing task={task} /> : <ItemActions section="tasks" id={task.task_id} />}
    </ItemRow>
  );
}

/** When a task is due, for sorting: undated tasks go last. */
const dueTime = (task) => {
  const time = task.due_at_utc ? Date.parse(task.due_at_utc)
    : task.legacy_due_date ? Date.parse(`${task.legacy_due_date}T23:59:59`) : NaN;
  return Number.isNaN(time) ? Infinity : time;
};

const FILTERS = [["pending", "Pending"], ["completed", "Completed"], ["all", "All"]];
const EMPTY = { pending: "No pending tasks.", completed: "No completed tasks yet." };

/** The pending tasks by when they are due, then the completed ones, as `show` asks. */
function groupTasks(tasks, show) {
  const now = Date.now();
  const today = new Date().toDateString();
  const when = (task) => {
    const time = dueTime(task);
    if (time === Infinity) return "No deadline";
    if (time < now) return "Overdue";
    return new Date(time).toDateString() === today ? "Today" : "Upcoming";
  };
  const pending = tasks.filter((task) => !task.completed).sort((a, b) => dueTime(a) - dueTime(b));
  const groups = show === "completed" ? [] : ["Overdue", "Today", "Upcoming", "No deadline"]
    .map((label) => [label, pending.filter((task) => when(task) === label)]);
  if (show !== "pending") groups.push(["Completed", tasks.filter((task) => task.completed)]);
  return groups.filter(([, found]) => found.length);
}

/** The Pending / Completed / All chips and the groups below them; `row` draws one task. */
export function TaskGroups({ tasks, show, onShow, row }) {
  const done = tasks.filter((task) => task.completed).length;
  const counts = { pending: tasks.length - done, completed: done, all: tasks.length };
  const groups = groupTasks(tasks, show);
  return (
    <>
      <div className="news-chips" role="group" aria-label="Which tasks">
        {FILTERS.map(([value, label]) => (
          <button key={value} type="button" className="news-chip" aria-pressed={show === value}
            onClick={() => onShow(value)}>
            {label} <span className="news-chip-count">{counts[value]}</span>
          </button>
        ))}
      </div>
      {!groups.length && EMPTY[show] && <p className="library-empty">{EMPTY[show]}</p>}
      {groups.map(([label, found]) => (
        <section key={label} className="library-section" aria-label={`${label} tasks`}>
          <h3 className={`library-group${label === "Overdue" ? " overdue" : ""}`}>{label}</h3>
          <ul className="library-list">{found.map(row)}</ul>
        </section>
      ))}
    </>
  );
}

/** The checkbox that completes a task or opens it again. */
export function TaskBox({ task }) {
  const { actions } = useStore();
  return (
    <input
      type="checkbox"
      className="task-box"
      aria-label={task.title}
      checked={task.completed}
      onChange={() => void (task.completed
        ? actions.reopenTask(task.task_id)
        : actions.completeTask(task.task_id))}
    />
  );
}

/** Filtered by the chips, soonest due on top; the checkbox marks a task done or open again. */
export default function TaskList() {
  const { state } = useStore();
  const [show, setShow] = useState("pending");
  const { items } = state.library.tasks;
  if (!items.length) return null;
  return (
    <TaskGroups tasks={items} show={show} onShow={setShow}
      row={(task) => <Task key={task.task_id} task={task} />} />
  );
}
