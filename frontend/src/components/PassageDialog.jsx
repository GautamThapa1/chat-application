import { useEffect, useRef } from "react";
import { passageParts } from "../passageTable.js";
import { useStore } from "../StoreContext.js";
import Spinner from "./Spinner.jsx";

function Grid({ header, rows }) {
  return (
    <table>
      {header.some(Boolean) && (
        <thead><tr>{header.map((name, i) => <th key={i} scope="col">{name}</th>)}</tr></thead>
      )}
      <tbody>
        {rows.map((row, i) => <tr key={i}>{row.map((cell, j) => <td key={j}>{cell}</td>)}</tr>)}
      </tbody>
    </table>
  );
}

/** One passage of the user's document, opened from a source in a reply. The
 * text comes from a file, so it is shown as it is, tables as a grid: never
 * Markdown or HTML. */
export default function PassageDialog() {
  const { state, actions } = useStore();
  const closeRef = useRef(null);
  const textRef = useRef(null);
  const openRef = useRef(null);
  const { loading, error, title, page, text, id, has_file: hasFile } = state.documents.passage;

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
    } else if (event.key === "Tab") { // keep focus inside: the text (to scroll) and the buttons
      event.preventDefault();
      const stops = [textRef.current, openRef.current, closeRef.current].filter(Boolean);
      const at = stops.indexOf(document.activeElement);
      stops.at((at + (event.shiftKey ? -1 : 1)) % stops.length).focus();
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
        {text && (
          <div ref={textRef} className="passage-text" tabIndex={0}>
            {passageParts(text).map((part, i) => (
              part.rows ? <Grid key={i} {...part} /> : <p key={i}>{part.text}</p>))}
          </div>
        )}
        <div className="dialog-buttons">
          {hasFile && page > 0 && (
            <button ref={openRef} type="button" className="button secondary"
              onClick={() => void actions.viewDocument(id, title, page)}>Open page {page}</button>
          )}
          <button ref={closeRef} type="button" className="button secondary passage-close"
            onClick={actions.closePassage}>Close</button>
        </div>
      </div>
    </div>
  );
}
