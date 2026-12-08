// Pieces shared by the journal and tracker draft cards.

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
