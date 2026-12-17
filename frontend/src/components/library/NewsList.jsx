import { useStore } from "../../StoreContext.js";
import { formatDay } from "../draftParts.jsx";
import { ItemRow } from "./parts.jsx";

/** The day an article came out (unix seconds), as the local date formatDay reads. */
function dayOf(seconds) {
  if (!seconds) return "";
  const date = new Date(seconds * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

const isWebLink = (url) => /^https?:\/\//i.test(url || "");

function Article({ article }) {
  return (
    <ItemRow
      section="news"
      item={article}
      title={article.title}
      meta={<span className="library-date">{formatDay(dayOf(article.published_at))}</span>}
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

/** What was fetched, read-only: a status strip, then the stored articles. */
export default function NewsList() {
  const { state } = useStore();
  const { items, status, total } = state.library.news;
  return (
    <>
      {status && (
        <p className="library-note news-status">
          {[status.feeds.join(" · "), status.lastRun ? `Last run ${formatDay(status.lastRun)}` : "No run yet",
            `${total} stored · ${status.indexed} indexed`].filter(Boolean).join(" — ")}
        </p>
      )}
      <ul className="library-list">
        {items.map((article) => <Article key={article.id} article={article} />)}
      </ul>
    </>
  );
}
