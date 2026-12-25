"""Search by meaning (Qdrant) and by keywords (rag.db), merged by rank.

Every passage returned is read from rag.db for this user and only from a ready
document, so a leftover or foreign point in Qdrant can never surface."""

from __future__ import annotations

import logging
import time
from typing import Callable

from backend.rag import documents, limits, store
from backend.text_match import keyword_score
from shared_common.common import spans

logger = logging.getLogger(__name__)

CANDIDATES = 20  # taken from each side
_RANK_OFFSET = 60  # the usual constant of reciprocal rank fusion
MAX_QUERY_CHARS = 2000
_KEYWORDS_ALONE = 0.3


def _by_meaning(user_id: int, query: str, key: str | None, index, embed,
                on_index_error) -> list[str] | None:
    """Point ids, best first; None if Gemini or Qdrant fails."""
    if index is None or embed is None:
        return None
    try:
        vector = embed(query)
    except Exception as exc:
        logger.warning("Could not embed a question (%s); using keywords.", type(exc).__name__)
        return None
    try:
        documents.count_question(user_id, documents.quota_day(time.time()))
    except Exception as exc:  # the answer matters more than its count
        logger.warning("Could not count a question (%s).", type(exc).__name__)
    try:
        with spans.step("vector_search"):
            hits = index.search(user_id, vector, CANDIDATES, limits.min_score(), key)
    except Exception as exc:
        logger.warning("Qdrant search failed (%s); using keywords.", type(exc).__name__)
        if on_index_error:
            on_index_error()
        return None
    return [point_id for point_id, _ in hits]


def _by_keywords(passages: list[dict], query: str, floor: float) -> list[str]:
    scored = [(keyword_score(query, p["title"], p["text"]), p["point_id"]) for p in passages]
    best = sorted((s for s in scored if s[0] > 0 and s[0] >= floor), key=lambda s: -s[0])
    return [point_id for _, point_id in best[:CANDIDATES]]


def merge(*rankings: list[str]) -> list[str]:
    """Reciprocal rank fusion: high in one list or present in both comes first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, point_id in enumerate(ranking, 1):
            scores[point_id] = scores.get(point_id, 0) + 1 / (_RANK_OFFSET + rank)
    return sorted(scores, key=lambda point_id: -scores[point_id])


def search(user_id: int, query: str, document_id: int, limit: int, index,
           embed: Callable[[str], list[float]] | None,
           on_index_error: Callable[[], None] | None = None) -> list[dict]:
    """The best passages for a question; `document_id` 0 means all documents."""
    query = query.strip()
    if not query or len(query) > MAX_QUERY_CHARS:
        raise store.InvalidInput("Ask a question of up to 2,000 characters.")
    key = documents.document_key(user_id, document_id) if document_id else None
    with spans.step("load_passages"):
        passages = documents.ready_passages(user_id, document_id)
    if not passages:
        return []
    known = {p["point_id"]: p for p in passages}
    meaning = _by_meaning(user_id, query, key, index, embed, on_index_error)
    floor = limits.min_keyword()
    if meaning is None:  # keywords alone: a weaker match is better than none
        floor = min(floor, _KEYWORDS_ALONE)
    with spans.step("keyword_search"):
        words = _by_keywords(passages, query, floor)
    ranked = merge(meaning or [], words)
    return [known[point_id] for point_id in ranked if point_id in known][:limit]
