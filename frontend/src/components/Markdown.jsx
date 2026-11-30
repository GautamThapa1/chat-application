import { memo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

// Replies can be steered by text the model read, so nothing here loads a remote
// resource. Raw HTML is not rendered (do not add rehype-raw), and react-markdown
// drops unsafe link protocols such as javascript:.
const components = {
  a: ({ node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
  // An image address could carry chat data to another server: show its text only.
  img: ({ alt }) => <span>{alt}</span>,
  table: ({ node, ...props }) => <div className="table-scroll"><table {...props} /></div>,
};

// Memoised, so a streaming reply does not re-parse every earlier message.
function Markdown({ text }) {
  return (
    <div className="markdown">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {text}
      </ReactMarkdown>
    </div>
  );
}

export default memo(Markdown);
