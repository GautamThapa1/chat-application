import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useStore } from "../StoreContext.js";
import Icon from "./Icon.jsx";
import Spinner from "./Spinner.jsx";

const GAP = 16; // above, between and below the pages
const MAX_WIDTH = 900; // a page at 100%, on a wide screen
const ZOOMS = [0.5, 0.75, 1, 1.25, 1.5, 2, 3];
const UNREADABLE = "This PDF could not be shown. Download it instead.";

/** Where each page sits, `width` pixels wide: [{top, height}]. */
export function pageLayout(pages, width) {
  let top = GAP;
  return pages.map((page) => {
    const height = Math.round((width * page.height) / page.width);
    const place = { top, height };
    top += height + GAP;
    return place;
  });
}

/** The page being read, and the ones to draw: those on the screen and one on each side. */
export function shownPages(layout, scrollTop, viewHeight) {
  const bottom = scrollTop + viewHeight;
  const middle = scrollTop + viewHeight / 2;
  const seen = layout.map((place, i) => [place, i + 1])
    .filter(([place]) => place.top < bottom && place.top + place.height > scrollTop)
    .map(([, number]) => number);
  const first = seen[0] ?? 1;
  const last = seen.at(-1) ?? first;
  const end = layout.at(-1).top + layout.at(-1).height;
  let current = first;
  if (scrollTop > 0 && bottom >= end) current = layout.length;
  else if (scrollTop > 0) current = layout.findLastIndex((place) => place.top <= middle) + 1 || 1;
  return { current, from: Math.max(1, first - 1), to: Math.min(layout.length, last + 1) };
}

function Page({ pdf, number, width, place, drawn }) {
  const canvasRef = useRef(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!drawn) return undefined;
    const canvas = canvasRef.current;
    let live = true;
    const drawing = pdf.draw(number, canvas, width);
    drawing.done.then(() => live && setFailed(false), () => live && setFailed(true));
    return () => {
      live = false;
      drawing.cancel();
      canvas.width = 0; // gives the memory back at once
    };
  }, [pdf, number, width, drawn]);
  return (
    <div className="pdf-page" style={{ top: place.top, width, height: place.height }}
      role="img" aria-label={`Page ${number}`}>
      {drawn && <canvas ref={canvasRef} />}
      {drawn && failed && <p>This page could not be shown.</p>}
    </div>
  );
}

/** The user's PDF over the whole window, at the page a source points to. */
export default function PdfViewer() {
  const { state, actions } = useStore();
  const { title, page, loading, error, file } = state.documents.viewer;
  const dialogRef = useRef(null);
  const closeRef = useRef(null);
  const scrollRef = useRef(null);
  const targetRef = useRef({ page, part: 0 }); // where to scroll once laid out
  const [pdf, setPdf] = useState(null);
  const [unreadable, setUnreadable] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [view, setView] = useState({ width: 0, height: 0 });
  const [scrollTop, setScrollTop] = useState(0);

  // Give focus back to what opened it afterwards.
  useEffect(() => {
    const previous = document.activeElement;
    closeRef.current?.focus();
    return () => previous?.focus?.();
  }, []);

  useEffect(() => {
    if (!file) return undefined;
    let live = true;
    let opened = null;
    import("../pdf.js").then(({ openPdf }) => live && openPdf(file)).then((found) => {
      opened = found || null;
      if (live) setPdf(opened);
      else opened?.close();
    }).catch(() => live && setUnreadable(true));
    return () => {
      live = false;
      opened?.close();
    };
  }, [file]);

  const url = useMemo(() => (file && URL.createObjectURL ? URL.createObjectURL(file) : ""), [file]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);

  useLayoutEffect(() => {
    const box = scrollRef.current;
    if (!pdf || !box) return undefined;
    const measure = () => setView({ width: box.clientWidth || 640, height: box.clientHeight || 700 });
    measure();
    if (typeof ResizeObserver === "undefined") return undefined;
    const observer = new ResizeObserver(measure);
    observer.observe(box);
    return () => observer.disconnect();
  }, [pdf]);

  const width = Math.round(Math.min(view.width - 2 * GAP, MAX_WIDTH) * zoom);
  const layout = useMemo(() => (pdf && width > 0 ? pageLayout(pdf.pages, width) : null), [pdf, width]);
  const shown = layout && shownPages(layout, scrollTop, view.height);

  function goTo(number, part = 0) {
    const place = layout[Math.min(Math.max(number, 1), layout.length) - 1];
    scrollRef.current.scrollTop = place.top - GAP + part * place.height;
    setScrollTop(scrollRef.current.scrollTop);
  }

  // First at the page asked for; after a zoom or a turned phone, at the same place.
  useLayoutEffect(() => {
    if (layout) goTo(targetRef.current.page, targetRef.current.part);
  }, [layout]); // eslint-disable-line react-hooks/exhaustive-deps

  function onScroll(event) {
    const top = event.currentTarget.scrollTop;
    setScrollTop(top);
    const at = Math.max(layout.findLastIndex((place) => place.top - GAP <= top), 0);
    targetRef.current = { page: at + 1, part: Math.max((top + GAP - layout[at].top) / layout[at].height, 0) };
  }

  function turn(step) {
    const number = shown.current + step;
    targetRef.current = { page: number, part: 0 };
    goTo(number);
  }

  function onKeyDown(event) {
    if (event.key === "Escape") {
      event.stopPropagation();
      actions.closeViewer();
    } else if (event.key === "Tab") { // keep focus inside
      const stops = [...dialogRef.current.querySelectorAll("button:not(:disabled), a[href], [tabindex='0']")];
      const at = stops.indexOf(document.activeElement);
      const next = event.shiftKey ? at - 1 : at + 1;
      if (at < 0 || next < 0 || next >= stops.length) {
        event.preventDefault();
        stops.at(event.shiftKey ? -1 : 0)?.focus();
      }
    }
  }

  const step = ZOOMS.indexOf(zoom);
  const problem = error || (unreadable && UNREADABLE);
  const button = (label, icon, onClick, disabled) => (
    <button type="button" className="icon-button" title={label} aria-label={label}
      disabled={disabled} onClick={onClick}><Icon name={icon} /></button>
  );
  return (
    <div ref={dialogRef} className="pdf-viewer" role="dialog" aria-modal="true" aria-label={title}
      aria-busy={!pdf && !problem} onKeyDown={onKeyDown}>
      <header className="pdf-bar">
        <h2 title={title}>{title}</h2>
        {shown && !problem && (
          <>
            <div className="pdf-group">
              {button("Previous page", "up", () => turn(-1), shown.current <= 1)}
              <span className="pdf-count" aria-live="polite">Page {shown.current} of {layout.length}</span>
              {button("Next page", "down", () => turn(1), shown.current >= layout.length)}
            </div>
            <div className="pdf-group pdf-zoom">
              {button("Zoom out", "minus", () => setZoom(ZOOMS[step - 1]), step === 0)}
              <span className="pdf-count">{Math.round(zoom * 100)}%</span>
              {button("Zoom in", "plus", () => setZoom(ZOOMS[step + 1]), step === ZOOMS.length - 1)}
            </div>
          </>
        )}
        {file && (
          <a className="button secondary pdf-download" href={url || "#"}
            download={/\.pdf$/i.test(title) ? title : `${title}.pdf`}>Download</a>
        )}
        <button ref={closeRef} type="button" className="icon-button" title="Close" aria-label="Close"
          onClick={actions.closeViewer}><Icon name="failed" /></button>
      </header>
      {problem && <p className="pdf-message" role="alert">{problem}</p>}
      {!problem && !pdf && (
        <p className="pdf-message" role="status"><Spinner /> {loading ? "Loading…" : "Opening…"}</p>
      )}
      {!problem && pdf && (
        <div ref={scrollRef} className="pdf-scroll" tabIndex={0} aria-label="Pages" role="region" onScroll={onScroll}>
          {layout && (
            <div className="pdf-pages" style={{ width, height: layout.at(-1).top + layout.at(-1).height + GAP }}>
              {layout.map((place, i) => (
                <Page key={i} pdf={pdf} number={i + 1} width={width} place={place}
                  drawn={i + 1 >= shown.from && i + 1 <= shown.to} />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
