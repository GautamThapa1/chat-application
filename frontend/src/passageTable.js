// The tables in a passage of a document. backend/rag/passages.py writes one as
// `| a | b |`, `| --- | --- |` and rows, with `\` as `\\` and `|` as `\|`.
// Anything else is text, shown as it is.

function cells(line) {
  if (!line.startsWith("| ") || !line.endsWith(" |") || line.length < 4) return null;
  const found = [];
  let cell = "";
  for (let i = 2; i < line.length; i += 1) {
    if (line[i] === "\\" && (line[i + 1] === "\\" || line[i + 1] === "|")) {
      i += 1;
      cell += line[i];
    } else if (line[i] === "|") {
      found.push(cell.trim());
      cell = "";
    } else {
      cell += line[i];
    }
  }
  return cell ? null : found; // the last pipe was escaped: not a row
}

/** [{ text } or { header, rows }], in order. */
export function passageParts(text) {
  const lines = text.split("\n");
  const parts = [];
  let plain = [];
  const endText = () => {
    const joined = plain.join("\n").replace(/^\n+/, "").trimEnd();
    if (joined) parts.push({ text: joined });
    plain = [];
  };
  for (let i = 0; i < lines.length; i += 1) {
    const header = cells(lines[i]);
    const under = header && i + 1 < lines.length ? cells(lines[i + 1]) : null;
    if (!under || under.length !== header.length || !under.every((mark) => mark === "---")) {
      plain.push(lines[i]);
      continue;
    }
    endText();
    const rows = [];
    i += 1;
    for (let row; i + 1 < lines.length; i += 1) {
      row = cells(lines[i + 1]);
      if (row?.length !== header.length) break;
      rows.push(row);
    }
    parts.push({ header, rows });
  }
  if (!parts.length) return text ? [{ text }] : [];
  endText();
  return parts;
}
