import { memo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

// Replies can be steered by text the model read, so nothing here loads a remote
// resource. Raw HTML is not rendered (do not add rehype-raw), and react-markdown
// drops unsafe link protocols such as javascript:.
// A citation is a numbered link with a title, `[1](url "article")`, written by
// the server's code (backend/llm/citations.py; web_search.py writes `<url>`).
const CITATION = /\[(\d+)\]\((?:<(https?:\/\/[^<>]*)>|(https?:\/\/[^\s)]+)) "((?:\\.|[^"\\])*)"\)/g;

function citedSources(text) {
  const found = new Map();
  for (const [, n, bracketed, plain, title] of String(text || "").matchAll(CITATION)) {
    const url = bracketed || plain;
    if (!found.has(n)) found.set(n, { n, url, title: title.replace(/\\(.)/g, "$1") });
  }
  return [...found.values()];
}

const siteOf = (url) => {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return "";
  }
};

const isCitation = (title, children) => Boolean(title) && /^\d+$/.test(String(children));

function Link({ node, children, ...props }) {
  const cited = isCitation(props.title, children);
  return (
    <a {...props} target="_blank" rel="noopener noreferrer"
      {...(cited ? { className: "citation", "aria-label": `Source ${children}: ${props.title}` } : {})}>
      {children}
    </a>
  );
}

/** The pill under a reply with citations: how many sources, listed on demand. */
function Sources({ sources }) {
  // web_search.py ends the title of a page from an untrusted site with this.
  const unconfirmed = sources.filter((source) => source.title.endsWith(" · unconfirmed")).length;
  return (
    <details className="sources">
      <summary>
        Sources · {sources.length}
        {unconfirmed > 0 && ` · ${unconfirmed} unconfirmed`}
      </summary>
      <ol>
        {sources.map((source) => (
          <li key={source.n}>
            <a href={source.url} target="_blank" rel="noopener noreferrer">
              <span className="source-n" aria-hidden="true">{source.n}</span>
              <span className="source-text">
                <span className="source-site">{siteOf(source.url)}</span>
                <span className="source-title">{source.title}</span>
              </span>
            </a>
          </li>
        ))}
      </ol>
    </details>
  );
}

const components = {
  a: Link,
  // An image address could carry chat data to another server: show its text only.
  img: ({ alt }) => <span>{alt}</span>,
  table: ({ node, ...props }) => <div className="table-scroll"><table {...props} /></div>,
};

// Memoised, so a streaming reply does not re-parse every earlier message.
function Markdown({ text }) {
  const sources = citedSources(text);
  return (
    <div className="markdown">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {text}
      </ReactMarkdown>
      {sources.length > 0 && <Sources sources={sources} />}
    </div>
  );
}

export default memo(Markdown);
