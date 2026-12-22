# Documents with RAG: design

2026-12-18, revised 2026-12-22. Status: waiting for review. Current system:
[architecture.md](../../architecture.md).

**Decided by the user on 2026-12-22:** a separate RAG service; embeddings are stored and searched in
Qdrant; the service's own database is the source of truth and keeps a backup copy of each embedding;
the RAG service calls Gemini for embeddings itself. The records service is not involved.

## Intent

Each user uploads documents and asks Luma questions about them; answers come from those documents
and show their sources. The user also wants hands-on experience with a real vector database and a
service built around it.

## Goals and non-goals

**Goals:** upload (from a Documents screen or the chat), list, rename and delete documents; retrieval
by meaning and keywords; reading a document in order ("summarise this"); numbered sources showing
document, page and passage; a way to measure retrieval quality.

**Not in this version:** keeping or downloading original files, scanned PDFs (no OCR), Word or
spreadsheet files, sharing documents between users, moving news or notes to the RAG service,
summarising a long document completely in one reply.

**Must never happen:** one user seeing another's passages; a deleted document still answering
through search; an answer from part of a document presented as covering all of it.

## Who does what

| Part | Job |
|---|---|
| **RAG service** (`backend/rag/`, port 50054) | Extract text, split, embed (Gemini), index (Qdrant), search and merge, serve passages |
| **`rag.db`** (SQLCipher, that service only) | Source of truth: documents, chunk text, owner, status, and a backup copy of each vector |
| **Qdrant** | Stores and searches the vectors |
| **Web app** | Signed-in routes, the `documents` specialist, chat model calls. Never touches Qdrant |
| **Records, chat, auth** | Unchanged. Chat drops saved graph states when a document is deleted, as for notes |

```mermaid
flowchart TD
    B[Browser] -->|upload, list, ask| W[Web app]
    W -->|gRPC: token and user| S[RAG service]
    S -->|text, status, backup vectors| D[(rag.db)]
    S -->|embed chunks and questions| G[Gemini embeddings]
    S -->|store and search vectors| Q[(Qdrant)]
    W -->|answer from passages| M[Gemini chat model]
```

**Alternatives turned down:** documents inside records (no separate service, no use of Qdrant); text
in records with only the index in the RAG service (one document split across two services that may not
call each other).

**Shared code:** the keyword matching that records uses today moves to a small library,
`backend/text_match.py`, so records and the RAG service use the same one. Documents code gets its own
files; `chatStore.js` and `gemini_chat.py`, already the largest, only gain hooks.

**Rule this changes:** "only the web app calls outside APIs". The RAG service may also call Gemini
(embeddings only) and Qdrant. Auth, chat and records still may not. It still calls no other service.

## Storage

- `documents`: id, a random key, user, title, type, pages, size, status, content hash.
- `document_chunks`: id, a random point id, document, user, number, page, text, vector, model,
  whether it is in Qdrant, failed attempts.
- `embed_usage`: embeddings per user per Pacific day, so a restart does not reset the limits.
- **Qdrant:** one collection, `document_chunks`, 768 dimensions, cosine. A point has the vector,
  `user_id`, the document's key and `chunk_no`. No text and no titles.
- **Random ids for Qdrant:** Render wipes its disk on each restart and `rag.db` comes back from a
  backup up to a minute old, so counting ids could be given out twice and match an old point.
- The backup vector is never searched. It exists so Qdrant can be refilled without Gemini. 10,000
  chunks take about 30 MB.
- The original file is read once and discarded.

## Upload and indexing

1. `POST /api/documents` reads a bounded body and passes the file to the RAG service, which checks its
   content, not its name.
2. The service extracts the text (`pypdf`, or UTF-8 for text and Markdown), splits it with the
   existing `split_text` (about 1,500 characters, 200 overlap, page number kept) and stores it.
3. Its worker embeds chunks, saves each vector in `rag.db`, then writes it to Qdrant, taking turns
   between users.
4. Status: **Uploaded** (waiting), **Indexing** (with "n of m"), **Ready** (every chunk was in
   Qdrant), **No text** (scanned), **Failed** (with Retry).

Uploading the same content again returns the existing document. Only Ready documents are searched.
When the embedding model changes, documents stay Ready and keywords still find them while their
chunks are embedded again. Renaming does not embed again.

## Keeping Qdrant in step

One mechanism, **reconcile**: compare the point ids in Qdrant with the chunks in `rag.db`, delete
points with no chunk, and write again those that are missing, from the backup vectors. It creates the
collection if needed. It runs when the service starts and after any Qdrant error, so it covers a
wiped or replaced cluster, a restored database and a delete that failed halfway.

Every search result is checked against `rag.db` (owner, document exists, Ready) before it is used, so
a leftover point can never surface.

## Answering

- The router gets `transfer_to_documents` only while documents are on and the user has at least one;
  checked each turn.
- The specialist has three read-only tools:

| Tool | For | Returns |
|---|---|---|
| `list_documents` | "Which documents do I have?", finding the one meant | id, title, pages, status |
| `search_documents(query, document_id?)` | A question about content | About 6 passages |
| `read_document(document_id, from_passage?)` | "Summarise this" | Passages in order, about 12,000 characters a call |

- The web app sends the question's text; the RAG service embeds it, takes the best results by meaning
  (Qdrant, filtered by user) and by keywords (`rag.db`), drops weak ones and merges them by reciprocal
  rank.
- **Weak matches:** vector search always returns its nearest passages, and one shared word counts as
  a keyword match, so without cut-offs nothing would ever be "not found". Both cut-offs are set from
  the evaluation, before the specialist is built.
- **Partial reading:** when a reply read a document in order but not to its end, code adds
  `Based on pages 1 to 8 of 40 of "Lease".` The model cannot drop it.
- The model cites `[n]`; code turns each into a source badge that opens the passage. Other links
  are removed.
- No match gives a fixed "I couldn't find that in your documents.", and says how many documents are
  still being indexed if any are.
- Document text is untrusted data. The specialist cannot write or delete anything.

## Delete

- Delete removes the document, its chunks and backup vectors from `rag.db` at once, then its points
  from Qdrant (reconcile finishes the job if that fails), and drops the user's saved graph states,
  which hold passages.
- **Replies already in a chat keep what they quoted**, and later turns can read them; deleting the
  chat removes them. The delete dialog says so.

## Interface

A **Documents** button under News. The main area lists documents (title, pages, date, status) with
Upload, search by title, rename and delete with a confirmation. It reuses the library rows, chips
and dialogs.

In the chat, the attach button offers **Attach to this message** (as today: sent once, not kept as a
document) and **Add to Documents** (stored and indexed, nothing attached). A line above the input
shows the new document's status.

## Limits (settings, with these defaults)

| Limit | Default |
|---|---|
| File types | PDF, `.txt`, `.md` |
| File size | 4 MB |
| Pages per PDF | 50 |
| Chunks per document | 300 (longer files are refused, not cut) |
| Documents per user | 50 |
| Chunks per user | 2,000 |
| Chunks, all users | 10,000 |
| Embeddings per day, per user | 300 |
| Embeddings per day, all users | 700 |

So any one document can be indexed the same day (about 7 minutes for the longest, while the shared
allowance lasts), and one user cannot use up the day for the others. The project's
free quota is 1,000 embedding requests a day, 100 a minute and 30,000 tokens a minute (checked in AI
Studio on 2026-12-22). The other 300 a day cover notes, memories, journal, questions and news.

A question costs about one router call, two specialist calls and one question embedding. Reading a
long document costs up to five specialist calls.

## Failure behaviour

| Failure | What the user sees |
|---|---|
| Qdrant unreachable, or the question cannot be embedded | Keyword results only |
| Qdrant unreachable while indexing | Stays Indexing; its vectors are kept, so no embedding is repeated |
| Qdrant wiped or deleted | Keyword results until it is refilled, with no Gemini calls |
| Gemini quota used up while indexing | Stays Indexing; resumes later |
| RAG service down | The Documents screen says it is unavailable, and the chat is not offered documents. Everything else works |
| `DOCUMENTS_ENABLED` off | No Documents button; nothing else changes. Stored documents are kept |

## Running it

- **Web app:** `DOCUMENTS_ENABLED` (off by default), `RAG_TARGET`, `DOCUMENT_MAX_BYTES`.
- **RAG service:** `RAG_DB_PATH`, `RAG_BIND`, `DATABASE_KEY`, `INTERNAL_SERVICE_TOKEN`,
  `GEMINI_API_KEY`, `GEMINI_EMBEDDING_MODEL`, `QDRANT_URL`, `QDRANT_API_KEY`, the `DOCUMENT_*` limits,
  and the shared `BACKUP_S3_*` (its file is `rag.db.enc`).
- **Local:** `rag` and `qdrant` containers in Compose. Qdrant sits on the internal network only, with
  its own volume.
- **Render:** the service runs in the same container as the others, only while `DOCUMENTS_ENABLED` is
  on, and is restarted on its own if it stops. Memory on the free plan is measured in the first task.
  Vectors go to Qdrant Cloud's free tier (1 GB RAM, 4 GB disk), which is suspended after a week unused
  and deleted after four; a new cluster is refilled by reconcile.
- Run exactly **one** RAG service process: its worker and reconcile assume it.
- Tests use the Qdrant client's in-memory mode; CI needs no server.

## Privacy

Passages go to Gemini when indexed and when used in an answer. On Gemini's free tier Google may use
that content to improve its products, so the Documents screen says so next to Upload. Vectors go to
Qdrant; they hold no readable text, but can reveal something about it, so they are treated as private.
Never log titles or text. An answer is saved in chat history, so later turns with tools read it, as
with web answers.

## Testing and measuring

- Unit and API tests, including two users who must never see each other's passages, and a deleted
  document that must not answer.
- `scripts/evaluate_documents.py`: fixed documents, questions with known passages, and questions the
  documents cannot answer. Report how often the right passage is in the top 5 for keywords, vectors
  and both, and how often an unanswerable question correctly finds nothing. It sets both cut-offs.
- **Measured 2026-12-22** (`gemini-embedding-001`, 33 passages, 26 answerable and 14 unanswerable
  questions): right passage in the top 5 for 62% by keywords, 100% by vectors, 100% by both with the
  chosen cut-offs, `DOCUMENT_MIN_SCORE` 0.57 and `DOCUMENT_MIN_KEYWORD` 0.6 (92% without cut-offs).
  Unrelated questions then find nothing (6 of 6). Questions on a document's own topic that it does not
  answer score like real ones (8 of 8 find something), so no cut-off can catch them: the specialist
  must say so. Keywords alone (Qdrant or Gemini down) use a lower cut-off, 0.3.
- Routing evaluation before and after the router change ("search my notes" must still go to notes).

## Build order

Each step works and can be reviewed on its own.

1. The service, then upload (also from the chat), list, rename and delete. No AI, no Qdrant.
2. Embedding and Qdrant.
3. Search, measured and tuned.
4. Asking, with sources.
5. Usage page, docs and a full check.

## To check during the build

- That Render's free plan has room for one more Python process (first task).
- That a 4 MB upload passes the Vercel proxy.
- How much the S3 backup grows per document.
