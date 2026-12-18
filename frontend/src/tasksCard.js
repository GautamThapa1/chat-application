// A reply that shows tasks ends with a marker line; the card is drawn from the
// live task list, so the reply itself never goes stale.
const MARKER = /\n*\[\[tasks:(pending|completed|all)\]\]/g;

export function splitTaskMarker(content) {
  const text = String(content || "");
  const found = [...text.matchAll(MARKER)];
  return { text: text.replace(MARKER, ""), show: found.length ? found.at(-1)[1] : null };
}
