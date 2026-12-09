import { useState } from "react";
import { libraryId } from "../../chatStore.js";
import { useStore } from "../../StoreContext.js";
import Markdown from "../Markdown.jsx";
import { TextEditor, formatDay } from "../draftParts.jsx";
import { EditForm, ItemActions, ItemRow, isoDay, plainPreview } from "./parts.jsx";

// The longest title each HTTP route takes (notes.py, memories.py).
const TITLE_MAX = { notes: 200, memories: 120 };

function Editing({ section, id, item }) {
  const { actions } = useStore();
  const [form, setForm] = useState(() => ({ title: item.title, content: item.content }));
  return (
    <EditForm section={section} id={id}
      onSave={() => void actions.saveLibraryEdit(section, id, form)}>
      <TextEditor form={form} setForm={setForm} titleMax={TITLE_MAX[section]} />
    </EditForm>
  );
}

/** Notes or memories: title, a short preview, and the full text when opened. */
export default function TextItemList({ section }) {
  const { state, actions } = useStore();
  const list = state.library[section];
  return (
    <ul className="library-list">
      {list.items.map((item) => {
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
            {list.editing === id ? <Editing section={section} id={id} item={item} /> : (
              <>
                <Markdown text={item.content} />
                <ItemActions section={section} id={id} withDelete={false} />
              </>
            )}
          </ItemRow>
        );
      })}
    </ul>
  );
}
