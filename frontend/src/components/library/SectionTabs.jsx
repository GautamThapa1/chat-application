import { useRef } from "react";
import { LIBRARY_SECTIONS } from "../../chatStore.js";
import { useStore } from "../../StoreContext.js";
import Icon from "../Icon.jsx";

export const SECTION_LABELS = {
  chats: "Chats", notes: "Notes", tasks: "Tasks", journal: "Journal",
  trackers: "Trackers", memories: "Memories",
};

const ICONS = {
  chats: "chat", notes: "note", tasks: "tasks", journal: "book",
  trackers: "chart", memories: "memory",
};

/** The row of icons that picks what the sidebar lists. Arrow keys move along it. */
export default function SectionTabs() {
  const { state, actions } = useStore();
  const current = state.library.section;
  const refs = useRef({});

  const move = (event) => {
    const at = LIBRARY_SECTIONS.indexOf(current);
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    let next;
    if (step) next = LIBRARY_SECTIONS[(at + step + LIBRARY_SECTIONS.length) % LIBRARY_SECTIONS.length];
    else if (event.key === "Home") next = LIBRARY_SECTIONS[0];
    else if (event.key === "End") next = LIBRARY_SECTIONS[LIBRARY_SECTIONS.length - 1];
    else return;
    event.preventDefault();
    void actions.openSection(next);
    refs.current[next]?.focus();
  };

  return (
    <div id="library-tabs" className="library-tabs" role="tablist" aria-label="Show in sidebar">
      {LIBRARY_SECTIONS.map((name) => {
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
          </button>
        );
      })}
    </div>
  );
}
