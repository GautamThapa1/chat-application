"""Word and meaning matching for journal search.

Kept in step with chat's search_text.py and vectors.py, which records may not
import (tests/test_layout.py). The caller embeds the topic (records calls no
outside API) and passes the vector in.
"""

import hashlib
import math
import re

import numpy as np

MIN_SIMILARITY: float | None = None
_FORMAT = "<f4"
_STOPWORDS = frozenset(
    "a about all am an and any are as at be been but by can could did do does for "
    "from had has have how i if in is it its me my no not of on or our should so "
    "tell that the their them there these they this those to was we were what when "
    "where which who why will with would you your".split()
)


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


def cosine_similarities(query: list[float], blobs: list[bytes]) -> list[float]:
    if not blobs:
        return []
    matrix = np.frombuffer(b"".join(blobs), dtype=_FORMAT).reshape(len(blobs), len(query))
    target = np.asarray(query, dtype=_FORMAT)
    lengths = np.linalg.norm(matrix, axis=1) * np.linalg.norm(target)
    scores = np.divide(matrix @ target, lengths, out=np.zeros(len(blobs), dtype=_FORMAT),
                       where=lengths > 0)
    return scores.tolist()


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def _forms(word: str) -> set[str]:
    forms = {word}
    if len(word) > 3 and word.endswith("s"):
        forms.add(word[:-1])
        if word.endswith("es"):
            forms.add(word[:-2])
    return forms


def keyword_score(query: str, title: str, content: str) -> float:
    """1.0 if the whole query appears, else the share of its words that do."""
    phrase = query.strip().casefold()
    if not phrase:
        return 0.0
    if phrase in title.casefold() or phrase in content.casefold():
        return 1.0
    terms = [w for w in dict.fromkeys(_words(query)) if w not in _STOPWORDS]
    if not terms:
        return 0.0
    present = set().union(*(_forms(word) for word in _words(f"{title}\n{content}")))
    return sum(bool(_forms(term) & present) for term in terms) / len(terms)


def is_relevant(similarity: float | None, score: float) -> bool:
    if score > 0:
        return True
    if similarity is None:
        return False
    return MIN_SIMILARITY is None or similarity >= MIN_SIMILARITY


def keyword_scores(rows, query: str) -> dict[int, float]:
    """Row id to score, for the rows that match at all (chat's search_text)."""
    scores = {row["id"]: keyword_score(query, row["title"], row["content"]) for row in rows}
    return {row_id: score for row_id, score in scores.items() if score > 0}


def rank_by_keywords(rows, query: str) -> list[dict]:
    """Matching rows, best first; equal scores keep their id order."""
    scores = keyword_scores(rows, query)
    matches = [dict(row) for row in rows if row["id"] in scores]
    return sorted(matches, key=lambda row: (-scores[row["id"]], row["id"]))
