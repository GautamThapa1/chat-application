import { useStore } from "../../StoreContext.js";
import Icon from "../Icon.jsx";
import { formatDay } from "../draftParts.jsx";

/** "Tue 8 Dec, 5 pm" in the task's own timezone. */
function dueText(task) {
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

function Due({ task }) {
  const text = dueText(task);
  if (!text) return null;
  const overdue = !task.completed && task.due_at_utc && new Date(task.due_at_utc) < new Date();
  return (
    <span className={`due${overdue ? " overdue" : ""}`}>
      {overdue ? `Overdue: ${text}` : `Due ${text}`}
    </span>
  );
}

function Task({ task }) {
  const { state, actions } = useStore();
  const busy = state.library.tasks.busyId === task.task_id;
  const boxId = `task-${task.task_id}`;
  return (
    <li className={`library-item task${task.completed ? " done" : ""}`}>
      <div className="library-item-row">
        <input
          id={boxId}
          type="checkbox"
          className="task-box"
          aria-label={task.title}
          checked={task.completed}
          disabled={busy}
          onChange={() => void (task.completed
            ? actions.reopenTask(task.task_id)
            : actions.completeTask(task.task_id))}
        />
        <label htmlFor={boxId} className="library-item-label">
          <span className="library-item-title">{task.title}</span>
          <Due task={task} />
        </label>
        <button
          type="button"
          className="library-item-delete"
          title="Delete"
          aria-label={`Delete ${task.title}`}
          disabled={busy}
          onClick={() => void actions.deleteTask(task.task_id)}
        >
          <Icon name="trash" />
        </button>
      </div>
    </li>
  );
}

/** When a task is due, for sorting: undated tasks go last. */
const dueTime = (task) => {
  const time = task.due_at_utc ? Date.parse(task.due_at_utc)
    : task.legacy_due_date ? Date.parse(`${task.legacy_due_date}T23:59:59`) : NaN;
  return Number.isNaN(time) ? Infinity : time;
};

/** Open tasks first, soonest due on top, then done ones; the checkbox marks a task done or open again. */
export default function TaskList() {
  const { state } = useStore();
  const { items } = state.library.tasks;
  const groups = [
    ["Open", items.filter((task) => !task.completed).sort((a, b) => dueTime(a) - dueTime(b))],
    ["Done", items.filter((task) => task.completed)],
  ].filter(([, tasks]) => tasks.length);
  return groups.map(([label, tasks]) => (
    <section key={label} className="library-section" aria-label={`${label} tasks`}>
      <h3 className="library-group">{label}</h3>
      <ul className="library-list">
        {tasks.map((task) => <Task key={task.task_id} task={task} />)}
      </ul>
    </section>
  ));
}
