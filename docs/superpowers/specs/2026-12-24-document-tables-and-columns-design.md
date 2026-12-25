# Tables and side-by-side columns in documents

**Approved by the user on 2026-12-24** (PDF and Markdown first; spreadsheets were offered and not chosen).

## Why

A question such as "how many seats does Team include?" must get the right cell. Checked 2026-12-24 with
made-up files on the current code:

- An empty PDF cell disappears: Team, no price, 25 seats is stored as `Team 25`.
- Side-by-side columns can be mixed line by line: `The tenant must pay The landlord repairs`.
- A 120-row Markdown table became 4 passages: only the first had the column names, two others began mid-row.

## What it does

- **Tables** in PDFs, with ruled lines or only aligned text, and Markdown tables, are kept as rows and
  columns. An empty cell stays empty.
- **Passages** of a table break only between rows. Each repeats the caption and the column names. A row
  too long for one passage is split between cells, repeating its first cell and the column names.
- **A table that continues on the next page** keeps its column names there. A passage never spans pages, so
  its page number stays right.
- **Page columns** are read one after the other. A full-width heading stays where it is.
- **When unsure**, a page is read as plain text. No text on the page may be lost.
- **The source window** draws a table as a grid. All text stays plain text.
- **Text without tables or columns** gives the same passages as today, so its search quality does not move.

## Not included

CSV, Excel and Word; scans and tables inside pictures; sums over a whole table; reading existing documents
again (delete and upload one to get the new passages: reading all again would use the daily embeddings).

## Approaches

Measured on two system PDFs with a tenth of a CPU, like a small host (import included):

| | Dense page | Peak memory | Tables |
|---|---|---|---|
| **pypdfium2, own table rules (chosen)** | 0.4 s | 25 MB | we write them; gives exact character boxes and lines |
| pypdf positions (my first idea) | 2.1 s | 40 to 71 MB | we write them; gives no text widths, so gaps are guesses |
| pdfplumber | 3.7 s | 47 MB | ruled ones right at once; borderless mode made a table of plain prose |

At 50 dense pages pdfplumber needs about 3 minutes and an upload stops at 2. Its borderless mode is not
usable, so we would write those rules anyway. The price of the choice: ruled tables are our code too.
The timings are a simulation on this computer, not Render. **The finished code, 2026-12-25**, in the Docker image with
512 MB and a tenth of a CPU: 50 dense pages (tables and two-column prose, 600 KB) in 25 s, the reader's peak 28 MB,
and the service answered a list request within 0.41 s meanwhile. The other services were not running beside it.

## Safety

pypdfium2 runs native code, is not thread-safe, and reads files we do not trust. So every PDF is read in a
short-lived child process that gets no secrets, has a memory limit and is killed when it takes too long. The
service itself then loads no PDF parser. `DOCUMENT_LAYOUT=0` returns to plain reading without a deploy.

## Checked live, 2026-12-25

- **Search** (`evaluate_documents.py tables --live`, 80 embeddings): 24 of 24 table and column questions find
  their answer in the top 5, with the layout on or off. The library is small, so this shows no loss and proves no gain; the
  gain is in the passages (24 whole answers with the layout, 8 without). `evaluate_documents.py run` was not run.
- **Assistant** (`gemini-3.5-flash-lite`): the two table cases passed 2 of 2 each before the prompt's rule about
  tables and 2 of 2 after. The rule is a precaution: no failure was seen that it fixes. In the one summary run after
  it, the model read all 10 pages (one more call) instead of 8.
- **Browser** (Compose, Firefox): upload, a cell on page 3 of a long table and its source as a grid (wide and narrow),
  a two-column page, replacing a PDF, a broken PDF.
