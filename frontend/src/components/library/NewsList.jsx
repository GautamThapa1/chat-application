import { useStore } from "../../StoreContext.js";
import { formatDay } from "../draftParts.jsx";
import { ItemRow, plainPreview } from "./parts.jsx";

/** The day an article came out (unix seconds), as the local date formatDay reads. */
function dayOf(seconds) {
  if (!seconds) return "";
  const date = new Date(seconds * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

// A GitHub releases feed titles itself "Release notes from <repo>".
const sourceName = (source) => String(source || "").replace(/^Release notes from /, "");

const isWebLink = (url) => /^https?:\/\//i.test(url || "");

function Article({ article }) {
  return (
    <ItemRow
      section="news"
      item={article}
      title={article.title}
      meta={(
        <>
          <span className="library-preview">{plainPreview(article.text)}</span>
          <span className="library-date">
            {[sourceName(article.source), formatDay(dayOf(article.published_at))].filter(Boolean).join(" · ")}
          </span>
        </>
      )}
      className="news-item"
    >
      {/* Article text is untrusted: plain text nodes only, never HTML or Markdown. */}
      <p className="library-note news-text">{article.text}</p>
      {isWebLink(article.url) && (
        <div className="library-actions">
          <a className="button secondary" href={article.url} target="_blank" rel="noopener noreferrer">
            Open article
          </a>
        </div>
      )}
    </ItemRow>
  );
}

function Chip({ source, label, count }) {
  const { state, actions } = useStore();
  return (
    <button type="button" className="news-chip" aria-pressed={state.library.news.source === source}
      onClick={() => void actions.chooseNewsSource(source)}>
      {label} <span className="news-chip-count">{count}</span>
    </button>
  );
}

/** What was fetched, read-only: source chips, a status line, then the stored articles. */
export default function NewsList() {
  const { state } = useStore();
  const { items, status, sources, total } = state.library.news;
  const chips = sources.length > 1;
  return (
    <>
      {chips && (
        <div className="news-chips" role="group" aria-label="News source">
          <Chip source="" label="All" count={sources.reduce((sum, s) => sum + s.count, 0)} />
          {sources.map((s) => <Chip key={s.name} source={s.name} label={sourceName(s.name)} count={s.count} />)}
        </div>
      )}
      {status && (
        <p className="library-note news-status">
          {[!chips && status.feeds.join(" · "),
            status.lastRun ? `Last run ${formatDay(status.lastRun)}` : "No run yet",
            chips ? `${status.indexed} indexed` : `${total} stored · ${status.indexed} indexed`,
          ].filter(Boolean).join(" — ")}
        </p>
      )}
      <ul className="library-list">
        {items.map((article) => <Article key={article.id} article={article} />)}
      </ul>
    </>
  );
}
