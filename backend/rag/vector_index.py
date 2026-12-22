"""The Qdrant collection of passage vectors. It holds no text and no titles, and
rag.db can refill it, so nothing here is a source of truth."""

from __future__ import annotations

import os

from qdrant_client import QdrantClient, models

from backend.llm.embeddings import EMBEDDING_DIMENSIONS

COLLECTION = "document_chunks"
_PAGE = 1000
_BATCH = 100
_PAYLOAD = ("user_id", "document_key", "chunk_no")


class WrongSize(RuntimeError):
    """The collection exists with another vector size."""


def _match(key: str, value) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


class VectorIndex:
    def __init__(self, client: QdrantClient) -> None:
        self.client = client

    def ensure(self) -> None:
        """Create the collection if it is missing; never replace one."""
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(COLLECTION, vectors_config=models.VectorParams(
                size=EMBEDDING_DIMENSIONS, distance=models.Distance.COSINE))
        size = self.client.get_collection(COLLECTION).config.params.vectors.size
        if size != EMBEDDING_DIMENSIONS:
            raise WrongSize(f"{size} instead of {EMBEDDING_DIMENSIONS}")
        # Qdrant Cloud refuses to filter on a field without an index.
        for field, kind in (("user_id", models.PayloadSchemaType.INTEGER),
                            ("document_key", models.PayloadSchemaType.KEYWORD)):
            self.client.create_payload_index(COLLECTION, field, field_schema=kind)

    def upsert(self, points: list[dict]) -> None:
        for start in range(0, len(points), _BATCH):
            self.client.upsert(COLLECTION, wait=True, points=[
                models.PointStruct(id=p["point_id"], vector=p["vector"],
                                   payload={name: p[name] for name in _PAYLOAD})
                for p in points[start:start + _BATCH]])

    def delete_document(self, document_key: str) -> None:
        self.client.delete(COLLECTION, wait=True, points_selector=models.FilterSelector(
            filter=models.Filter(must=[_match("document_key", document_key)])))

    def delete_points(self, point_ids: list[str]) -> None:
        if point_ids:
            self.client.delete(COLLECTION, wait=True,
                               points_selector=models.PointIdsList(points=list(point_ids)))

    def point_ids(self) -> set[str]:
        found, offset = set(), None
        while True:
            points, offset = self.client.scroll(
                COLLECTION, limit=_PAGE, offset=offset, with_payload=False, with_vectors=False)
            found.update(str(point.id) for point in points)
            if offset is None:
                return found

    def search(self, user_id: int, vector: list[float], limit: int,
               min_score: float | None = None,
               document_key: str | None = None) -> list[tuple[str, float]]:
        """(point id, score), best first, among this user's points only."""
        must = [_match("user_id", user_id)]
        if document_key is not None:
            must.append(_match("document_key", document_key))
        hits = self.client.query_points(
            COLLECTION, query=vector, query_filter=models.Filter(must=must), limit=limit,
            score_threshold=min_score, with_payload=False).points
        return [(str(hit.id), hit.score) for hit in hits]


def from_env() -> VectorIndex:
    return VectorIndex(QdrantClient(
        url=os.environ["QDRANT_URL"], api_key=os.getenv("QDRANT_API_KEY") or None,
        timeout=10, check_compatibility=False))  # the check would call it before start
