"""Uploaded documents for the live evaluations of the chat, without the RAG
service: a small in-process DocumentsPort searched by keywords only.

Search quality has its own evaluation (evaluate_documents.py).
"""

from backend.llm import ports
from backend.text_match import keyword_score

_PASSAGES_PER_READ = 8


class EvalDocuments:
    """`documents`: [{"title", "pages": [text, ...]}], the same for any user."""

    def __init__(self, documents: list[dict]):
        self._documents = dict(enumerate(documents, 1))

    def _passages(self, document_id: int) -> list[dict]:
        document = self._documents.get(document_id)
        if document is None:
            raise ports.InvalidInput("Document not found.")
        return [{"document_id": document_id, "chunk_no": n, "page": n + 1,
                 "title": document["title"], "text": text}
                for n, text in enumerate(document["pages"])]

    def document_titles(self, user_id: int) -> list[str]:
        return [d["title"] for d in self._documents.values()]

    def list_documents(self, user_id: int) -> list[dict]:
        return [{"document_id": i, "title": d["title"], "pages": len(d["pages"]),
                 "status": "ready"} for i, d in self._documents.items()]

    def search_documents(self, user_id: int, query: str, document_id: int = 0,
                         limit: int = 6) -> dict:
        ids = [document_id] if document_id else list(self._documents)
        scored = [(keyword_score(query, p["title"], p["text"]), p)
                  for i in ids for p in self._passages(i)]
        best = sorted((pair for pair in scored if pair[0] > 0), key=lambda pair: -pair[0])
        return {"passages": [p for _, p in best[:limit]], "pending": 0}

    def read_document(self, user_id: int, document_id: int, from_chunk: int = 0,
                      max_chars: int = 12000) -> dict:
        passages = self._passages(document_id)
        return {"title": passages[0]["title"], "pages": len(passages),
                "total_chunks": len(passages),
                "passages": passages[from_chunk:from_chunk + _PASSAGES_PER_READ]}


# What the routing cases' user has uploaded: the router reads only the titles.
FOR_ROUTING = [{"title": title, "pages": ["Rent."]}
               for title in ("Lease", "juniper-house-handbook.pdf", "Gas boiler manual.pdf")]


def use(documents: list[dict]) -> None:
    """Give the library these documents; an empty list switches documents off."""
    ports.set_default_documents(EvalDocuments(documents) if documents else None)
