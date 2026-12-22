"""Which index searches the passage vectors: a Qdrant server, or none.

With QDRANT_URL=:memory: there is no Qdrant and the vectors rag.db keeps are
compared directly. That suits a small library (a user holds at most 2,000
passages) on a host with little memory: nothing is held between searches, and
the Qdrant library is never loaded."""

from __future__ import annotations

import os

import numpy as np

from backend.rag import store

IN_PROCESS = ":memory:"


class WrongSize(RuntimeError):
    """The collection exists with another vector size."""


class StoredIndex:
    """What VectorIndex offers, over rag.db. Its rows are the index, so there is
    nothing to write, and a deleted passage is gone from it at once."""

    def __init__(self, model: str) -> None:
        self._model = model

    def ensure(self) -> None:
        pass

    def upsert(self, points: list[dict]) -> None:
        pass

    def delete_document(self, document_key: str) -> None:
        pass

    def delete_points(self, point_ids: list[str]) -> None:
        pass

    def point_ids(self) -> set[str]:
        return {row[0] for row in store.read(lambda conn: conn.execute(
            "SELECT point_id FROM document_chunks WHERE vector IS NOT NULL").fetchall())}

    def search(self, user_id: int, vector: list[float], limit: int,
               min_score: float | None = None,
               document_key: str | None = None) -> list[tuple[str, float]]:
        """(point id, cosine similarity), best first, among this user's passages only."""
        query = np.asarray(vector, dtype=np.float32)
        rows = store.read(lambda conn: conn.execute(
            """SELECT c.point_id, c.vector
                 FROM document_chunks c JOIN documents d ON d.id = c.document_id
                WHERE d.replaces IS NULL AND c.user_id = ? AND c.vector_model = ? AND length(c.vector) = ?
                  AND (? IS NULL OR d.document_key = ?) ORDER BY c.id""",
            (user_id, self._model, query.nbytes, document_key, document_key)).fetchall())
        if not rows:
            return []
        stored = np.frombuffer(b"".join(row["vector"] for row in rows),
                               dtype=np.float32).reshape(len(rows), -1)
        lengths = np.linalg.norm(stored, axis=1) * np.linalg.norm(query)
        scores = np.divide(stored @ query, lengths, out=np.zeros(len(rows), np.float32),
                           where=lengths > 0)
        best = np.argsort(-scores, kind="stable")[:limit]
        return [(rows[i]["point_id"], float(scores[i])) for i in best
                if min_score is None or scores[i] >= min_score]


def from_env(model: str):
    if os.environ["QDRANT_URL"].strip() == IN_PROCESS:
        return StoredIndex(model)
    from backend.rag import vector_index  # loads the Qdrant library

    return vector_index.from_env()
