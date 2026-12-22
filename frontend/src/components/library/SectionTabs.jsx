import { useRef } from "react";
import { LIBRARY_SECTIONS } from "../../chatStore.js";
import { useStore } from "../../StoreContext.js";
import Icon from "../Icon.jsx";

export const SECTION_LABELS = {
  chats: "Chats", notes: "Notes", tasks: "Tasks", journal: "Journal",
  trackers: "Trackers", books: "Books", news: "News", memories: "Memories",
};

const ICONS = {
  chats: "chat", notes: "note", tasks: "tasks", journal: "book",
  trackers: "chart", books: "shelf", news: "news", memories: "memory",
};

/** The row of icons that picks what the sidebar lists. Arrow keys move along it. */
export default function SectionTabs() {
  const { state, actions } = useStore();
  const current = state.library.section;
  const refs = useRef({});
  // Books show only while the server has them switched on. News is a bar of
  // its own below the icons, shown only while news is on.
  const sections = LIBRARY_SECTIONS.filter((name) => (
    name !== "news" && (name !== "books" || state.library.booksEnabled)
  ));
  const newsOn = state.library.newsEnabled;

  const move = (event) => {
    const at = Math.max(sections.indexOf(current), 0);
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    let next;
    if (step) next = sections[(at + step + sections.length) % sections.length];
    else if (event.key === "Home") next = sections[0];
    else if (event.key === "End") next = sections[sections.length - 1];
    else return;
    event.preventDefault();
    void actions.openSection(next);
    refs.current[next]?.focus();
  };

  return (
    <>
    <div id="library-tabs" className="library-tabs" role="tablist" aria-label="Show in sidebar">
      {sections.map((name) => {
        const selected = name === current;
        return (
          <button
            key={name}
            ref={(element) => { refs.current[name] = element; }}
            type="button"
            role="tab"
            id={`library-tab-${name}`}
            className="library-tab"
            aria-label={SECTION_LABELS[name]}
            aria-selected={selected}
            aria-controls="library-panel"
            title={SECTION_LABELS[name]}
            tabIndex={selected ? 0 : -1}
            onClick={() => void actions.openSection(name)}
            onKeyDown={move}
          >
            <Icon name={ICONS[name]} />
            {/* Shown on touch screens only, which have no hover title. */}
            <span className="library-tab-label" aria-hidden="true">{SECTION_LABELS[name]}</span>
          </button>
        );
      })}
    </div>
    {newsOn && (
      <button
        type="button"
        id="library-tab-news"
        className="news-bar"
        aria-pressed={current === "news"}
        aria-controls="library-panel"
        onClick={() => (current === "news" ? actions.closeNews() : void actions.openSection("news"))}
      >
        <Icon name={ICONS.news} />
        <span>{SECTION_LABELS.news}</span>
      </button>
    )}
    {state.documents.enabled && (
      <button
        type="button"
        id="open-documents"
        className="news-bar"
        aria-pressed={state.documents.open}
        onClick={() => (state.documents.open ? actions.startNewChat() : void actions.openDocuments())}
      >
        <Icon name="file" />
        <span>Documents</span>
      </button>
    )}
    </>
  );
}
