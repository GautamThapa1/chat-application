import { useEffect, useState } from "react";
import { useStore } from "../StoreContext.js";
import { Added, Due, TaskBox, TaskGroups } from "./library/TaskList.jsx";
import Notice from "./Notice.jsx";
import Spinner from "./Spinner.jsx";

/** The tasks as they are now, under a reply that shows them. */
export default function TasksCard({ show: first }) {
  const { state, actions } = useStore();
  const [show, setShow] = useState(first);
  const { items, loaded, loading, error } = state.library.tasks;
  // A fresh list when the card appears, and again after anything changes the tasks.
  useEffect(() => {
    if (!state.library.tasks.loading) void actions.loadSection("tasks");
  }, []);
  useEffect(() => {
    if (!loaded && !state.library.tasks.loading && !state.library.tasks.error) {
      void actions.loadSection("tasks");
    }
  }, [loaded]);
  return (
    <article className="pending-card tasks-card" aria-label="Your tasks" aria-busy={loading}>
      {error && <Notice error onRetry={() => void actions.loadSection("tasks")}>{error}</Notice>}
      {!items.length && loading && <p role="status"><Spinner /> Loading…</p>}
      {!items.length && loaded && <p className="library-empty">No tasks yet.</p>}
      {items.length > 0 && (
        <TaskGroups tasks={items} show={show} onShow={setShow} row={(task) => (
          <li key={task.task_id} className={`library-item task${task.completed ? " done" : ""}`}>
            <div className="library-item-row">
              <TaskBox task={task} />
              <span className="tasks-card-text">
                <span className="library-item-title">{task.title}</span>
                <span className="library-item-meta"><Added task={task} /><Due task={task} /></span>
              </span>
            </div>
          </li>
        )} />
      )}
    </article>
  );
}
