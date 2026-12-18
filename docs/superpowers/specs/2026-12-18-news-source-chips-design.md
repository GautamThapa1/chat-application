# News tab: source chips and roomier rows

Approved 2026-12-18.

**Why:** make the News list easy to scan, and stop one feed burying another.

**Goals:** a chip per stored source plus All, with counts; titles on up to two lines, a
two-line preview and the source name on each row.
**Non-goals:** a wider sidebar, new feeds, any change to what the model reads.

## Approaches
- **Chips filtering one list (chosen).** Filtered and counted in records, so paging stays right.
- Collapsible section per source: shows both at once, but 20-per-page paging across sources
  fills the sections unevenly.

## Design
- Chips come from the stored articles' `source` (the feed's own title; "Release notes from x"
  shows as `x`). Shown only with two or more sources. No feed address is sent.
- `ListNews` takes `source` (empty = all) and returns `sources` with counts. `total` is the
  filtered count; `indexed` stays overall. `NewsRequest` keeps `Page`'s field numbers.
- With chips, the status line is last run and indexed count; without, it is as before.
- A chosen source that has been purged falls back to All.

## Steps (tests first)
1. Records: `list_articles(limit, offset, source)`, proto, servicer.
2. Route: `GET /api/news?source=`, pass `sources` through.
3. Store and `NewsList.jsx`, CSS.
4. Full tests, build, browser check.
