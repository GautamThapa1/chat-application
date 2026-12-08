import { libraryId } from "../../chatStore.js";
import { useStore } from "../../StoreContext.js";
import Markdown from "../Markdown.jsx";
import { formatDay } from "../draftParts.jsx";
import { ItemRow, isoDay, plainPreview } from "./parts.jsx";

/** Notes or memories: title, a short preview, and the full text when opened. */
export default function TextItemList({ section }) {
  const { state, actions } = useStore();
  return (
    <ul className="library-list">
      {state.library[section].items.map((item) => {
        const id = libraryId(section, item);
        return (
          <ItemRow
            key={id}
            section={section}
            item={item}
            title={item.title}
            meta={
              <>
                <span className="library-preview">{plainPreview(item.content)}</span>
                <span className="library-date">{formatDay(isoDay(item.created_at))}</span>
              </>
            }
            onDelete={() => void actions.deleteLibraryItem(section, id)}
          >
            <Markdown text={item.content} />
          </ItemRow>
        );
      })}
    </ul>
  );
}
