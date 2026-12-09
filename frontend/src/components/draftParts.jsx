// Pieces shared by the chat cards (journal, tracker, memory) and the sidebar editors.

const DAY = new Intl.DateTimeFormat("en-GB", { weekday: "short", day: "numeric", month: "short" });
const DAY_YEAR = new Intl.DateTimeFormat("en-GB", {
  weekday: "short", day: "numeric", month: "short", year: "numeric",
});

/** "2026-12-08" -> "Tue 8 Dec" (the year only when it is not this year). */
export function formatDay(iso) {
  const [year, month, day] = String(iso || "").split("-").map(Number);
  if (!year || !month || !day) return iso || "";
  const date = new Date(year, month - 1, day); // local date: no time zone shift
  return (year === new Date().getFullYear() ? DAY : DAY_YEAR).format(date);
}

/** A date as readable text, with the exact day kept for machines. */
export function Day({ iso }) {
  return iso ? <time dateTime={iso}>{formatDay(iso)}</time> : null;
}

/** What the card is, and whether it is still waiting for the user. */
export function CardLabel({ children, done }) {
  return (
    <p className={`pending-label${done ? " is-done" : ""}`}>
      <span className="pending-dot" aria-hidden="true" />
      {children}
    </p>
  );
}

/** Confirm (the one primary action), then the quiet ones. */
export function CardActions({ busy, yes, yesKind = "primary", onYes, edit, onEdit, no, onNo }) {
  return (
    <div className="pending-actions">
      <button type="button" className={`button ${yesKind}`} disabled={busy} onClick={onYes}>
        {yes}
      </button>
      {onEdit && (
        <button type="button" className="button secondary" disabled={busy} onClick={onEdit}>
          {edit}
        </button>
      )}
      <button type="button" className="button secondary" disabled={busy} onClick={onNo}>
        {no}
      </button>
    </div>
  );
}

/** Title and text fields, for a memory or a note. */
export function TextEditor({ form, setForm, titleMax = 120 }) {
  return (
    <div className="journal-form">
      <label className="form-wide">
        Title
        <input name="title" value={form.title} maxLength={titleMax}
          onChange={(event) => setForm({ ...form, title: event.target.value })} />
      </label>
      <label className="form-wide">
        Text
        <textarea name="content" rows={4} value={form.content} maxLength={10000}
          onChange={(event) => setForm({ ...form, content: event.target.value })} />
      </label>
    </div>
  );
}
