"""Word and meaning matching for journal search.

The caller embeds the topic (records calls no outside API) and passes the
vector in. Keyword scoring is shared with the RAG service (backend/text_match.py).
"""

import hashlib
import math

import numpy as np

from backend.text_match import keyword_score
from shared_common.common import spans

MIN_SIMILARITY: float | None = None
_FORMAT = "<f4"


def content_hash(title: str, content: str) -> str:
    """The same hash chat's embeddings use (title, blank line, content)."""
    return hashlib.sha256(f"{title}\n\n{content}".encode("utf-8")).hexdigest()


def clean_vector(values) -> list[float]:
    try:
        vector = [float(value) for value in values]
    except (TypeError, ValueError):
        raise ValueError("Embedding must contain numeric values.") from None
    if not vector or any(not math.isfinite(value) for value in vector):
        raise ValueError("Embedding must contain finite values.")
    return vector


def pack(vector: list[float]) -> bytes:
    return np.asarray(vector, dtype=_FORMAT).tobytes()


@spans.step("compare_vectors")
def cosine_similarities(query: list[float], blobs: list[bytes]) -> list[float]:
    if not blobs:
        return []
    matrix = np.frombuffer(b"".join(blobs), dtype=_FORMAT).reshape(len(blobs), len(query))
    target = np.asarray(query, dtype=_FORMAT)
    lengths = np.linalg.norm(matrix, axis=1) * np.linalg.norm(target)
    scores = np.divide(matrix @ target, lengths, out=np.zeros(len(blobs), dtype=_FORMAT),
                       where=lengths > 0)
    return scores.tolist()


def is_relevant(similarity: float | None, score: float) -> bool:
    if score > 0:
        return True
    if similarity is None:
        return False
    return MIN_SIMILARITY is None or similarity >= MIN_SIMILARITY


@spans.step("rank_keywords")
def keyword_scores(rows, query: str) -> dict[int, float]:
    """Row id to score, for the rows that match at all (chat's search_text)."""
    scores = {row["id"]: keyword_score(query, row["title"], row["content"]) for row in rows}
    return {row_id: score for row_id, score in scores.items() if score > 0}


def rank_by_keywords(rows, query: str) -> list[dict]:
    """Matching rows, best first; equal scores keep their id order."""
    scores = keyword_scores(rows, query)
    matches = [dict(row) for row in rows if row["id"] in scores]
    return sorted(matches, key=lambda row: (-scores[row["id"]], row["id"]))
