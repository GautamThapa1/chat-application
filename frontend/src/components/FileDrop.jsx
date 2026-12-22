import { useEffect, useRef, useState } from "react";
import { useStore } from "../StoreContext.js";

const hasFiles = (event) => [...(event.dataTransfer?.types || [])].includes("Files");

/** Files dragged in from the computer: a hint while they are over the window,
 * then attached to the message or, on the Documents screen, uploaded there. */
export default function FileDrop() {
  const { state, actions } = useStore();
  const [over, setOver] = useState(false);
  const blocked = state.admin.open || state.password.open || state.confirm || state.documents.passage;
  const target = blocked ? "" : state.documents.open ? "documents" : "chat";
  const latest = useRef(null);
  latest.current = { target, actions };

  useEffect(() => {
    let own = false; // something dragged from this page, such as a picture in a reply
    const onStart = () => { own = true; };
    const onEnd = () => { own = false; };
    const onOver = (event) => {
      if (own || !hasFiles(event)) return;
      event.preventDefault(); // else the browser opens the file and leaves the app
      event.dataTransfer.dropEffect = latest.current.target ? "copy" : "none";
      setOver(true);
    };
    const onLeave = (event) => {
      if (!event.relatedTarget) setOver(false); // left the window, not just an element
    };
    const onDrop = (event) => {
      setOver(false);
      if (own || !hasFiles(event)) return;
      event.preventDefault();
      const files = [...event.dataTransfer.files];
      const { target: to, actions: act } = latest.current;
      if (to === "chat") void act.uploadAttachments(files);
      else if (to === "documents") void act.uploadDocuments(files);
    };
    const events = {
      dragstart: onStart, dragend: onEnd, dragenter: onOver, dragover: onOver, dragleave: onLeave, drop: onDrop,
    };
    for (const [name, run] of Object.entries(events)) window.addEventListener(name, run);
    return () => {
      for (const [name, run] of Object.entries(events)) window.removeEventListener(name, run);
    };
  }, []);

  if (!over || !target) return null;
  return (
    <div className="drop-hint" role="status">
      <strong>{target === "chat" ? "Drop to attach to your message" : "Drop to upload to Documents"}</strong>
      <span>{target === "chat" ? "PNG, JPEG or PDF, up to 4 MB each" : "PDF, text or Markdown, up to 4 MB each"}</span>
    </div>
  );
}
