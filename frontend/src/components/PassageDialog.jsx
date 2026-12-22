import { useEffect, useRef } from "react";
import { useStore } from "../StoreContext.js";
import Spinner from "./Spinner.jsx";

/** One passage of the user's document, opened from a source in a reply. The
 * text comes from a file, so it is shown as it is: never Markdown or HTML. */
export default function PassageDialog() {
  const { state, actions } = useStore();
  const closeRef = useRef(null);
  const textRef = useRef(null);
  const { loading, error, title, page, text } = state.documents.passage;

  // Give focus back to the source afterwards.
  useEffect(() => {
    const previous = document.activeElement;
    closeRef.current?.focus();
    return () => previous?.focus?.();
  }, []);

  function onKeyDown(event) {
    if (event.key === "Escape") {
      event.stopPropagation(); // do not also close the drawer underneath
      actions.closePassage();
    } else if (event.key === "Tab") { // keep focus inside: the text (to scroll) and Close
      event.preventDefault();
      const next = document.activeElement === closeRef.current ? textRef.current : closeRef.current;
      (next || closeRef.current).focus();
    }
  }

  return (
    <div className="dialog-backdrop" onClick={actions.closePassage}>
      <div className="dialog passage" role="dialog" aria-modal="true" aria-label={title || "Source"}
        aria-busy={Boolean(loading)} onClick={(event) => event.stopPropagation()} onKeyDown={onKeyDown}>
        {title && <h2>{title}</h2>}
        {page > 0 && <p className="library-note">Page {page}</p>}
        {loading && <p role="status"><Spinner /> Loading…</p>}
        {error && <p role="alert">{error}</p>}
        {text && <p ref={textRef} className="passage-text" tabIndex={0}>{text}</p>}
        <div className="dialog-buttons">
          <button ref={closeRef} type="button" className="button secondary passage-close"
            onClick={actions.closePassage}>Close</button>
        </div>
      </div>
    </div>
  );
}
