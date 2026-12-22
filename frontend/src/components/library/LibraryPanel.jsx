import { useStore } from "../../StoreContext.js";
import Icon from "../Icon.jsx";
import Notice from "../Notice.jsx";
import Spinner from "../Spinner.jsx";
import BooksList from "./BooksList.jsx";
import JournalList from "./JournalList.jsx";
import NewsList from "./NewsList.jsx";
import { SECTION_LABELS } from "./SectionTabs.jsx";
import TaskList from "./TaskList.jsx";
import TextItemList from "./TextItemList.jsx";
import TrackerList from "./TrackerList.jsx";

const EMPTY = {
  notes: "No notes yet. Ask Luma to save one.",
  tasks: "No tasks yet. Ask Luma to remind you of something.",
  journal: "No journal entries yet. Tell Luma about your day.",
  trackers: "Nothing tracked yet. Tell Luma something like “ran 5 km”.",
  books: "No books yet. Tell Luma when you finish one.",
  news: "No news fetched yet.",
  memories: "Luma remembers things only when you ask it to.",
};

function List({ section }) {
  if (section === "tasks") return <TaskList />;
  if (section === "journal") return <JournalList />;
  if (section === "trackers") return <TrackerList />;
  if (section === "books") return <BooksList />;
  if (section === "news") return <NewsList />;
  return <TextItemList section={section} />;
}

/** One library section: heading with a count, then its list. */
export default function LibraryPanel({ section }) {
  const { state, actions } = useStore();
  const list = state.library[section];
  const count = list.loaded ? list.total : null;
  const firstLoad = list.loading && !list.items.length;
  return (
    <div
      id="library-panel"
      className="library-panel"
      role="tabpanel"
      aria-labelledby={`library-tab-${section}`}
      aria-busy={list.loading}
    >
      <div className="library-top">
        <h2 className="library-heading">
          {SECTION_LABELS[section]}
          {count !== null && <span className="library-count">{count}</span>}
        </h2>
        {section === "news" && (
          <button type="button" className="icon-button" title="Close" aria-label="Close news"
            onClick={actions.closeNews}>
            <Icon name="failed" />
          </button>
        )}
      </div>
      {list.notice && (
        <div className="sidebar-error"><Notice>{list.notice}</Notice></div>
      )}
      {list.error && (
        <div className="sidebar-error">
          <Notice error onRetry={() => void actions.loadSection(section)}>{list.error}</Notice>
        </div>
      )}
      <div className="library-scroll">
        {firstLoad && <p className="library-empty" role="status"><Spinner /> Loading…</p>}
        {list.loaded && !list.items.length && <p className="library-empty">{EMPTY[section]}</p>}
        <List section={section} />
        {list.items.length > 0 && list.items.length < list.total && (
          <button type="button" className="button ghost library-more" disabled={list.loading}
            onClick={() => void actions.loadSection(section, { more: true })}>
            Show more
          </button>
        )}
      </div>
    </div>
  );
}
