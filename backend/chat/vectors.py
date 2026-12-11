"""Storing and comparing embedding vectors.

Each user has few items, so search compares the query with every one of the
user's vectors in memory; no vector index is needed.
"""

import numpy as np

_FORMAT = "<f4"  # little-endian 32-bit floats


def pack(vector: list[float]) -> bytes:
    return np.asarray(vector, dtype=_FORMAT).tobytes()


def cosine_similarities(query: list[float], blobs: list[bytes]) -> list[float]:
    """Similarity of `query` to each packed vector of the same size.

    A zero vector has no direction, so it scores 0.
    """
    if not blobs:
        return []
    matrix = np.frombuffer(b"".join(blobs), dtype=_FORMAT).reshape(len(blobs), len(query))
    target = np.asarray(query, dtype=_FORMAT)
    lengths = np.linalg.norm(matrix, axis=1) * np.linalg.norm(target)
    scores = np.divide(
        matrix @ target, lengths, out=np.zeros(len(blobs), dtype=_FORMAT),
        where=lengths > 0,
    )
    return scores.tolist()
