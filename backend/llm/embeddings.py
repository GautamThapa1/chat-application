"""Shared Google GenAI embedding configuration and helpers."""

import hashlib
import math
import os
from typing import Any

from google.genai import types

from shared_common.common import spans

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
# Stored vectors are only compared with queries of the same size, so changing
# this leaves existing items to keyword search until they are embedded again.
EMBEDDING_DIMENSIONS = 768
EMBEDDING_MODEL_ENV = "GEMINI_EMBEDDING_MODEL"
DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"


def embedding_model() -> str:
    return os.getenv(EMBEDDING_MODEL_ENV, DEFAULT_EMBEDDING_MODEL)


def note_embedding_text(title: str, content: str) -> str:
    return f"{title}\n\n{content}"


def note_content_hash(title: str, content: str) -> str:
    value = note_embedding_text(title, content).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def validate_embedding_vector(values: list[float]) -> list[float]:
    try:
        vector = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("Embedding must contain numeric values.") from exc
    if not vector or any(not math.isfinite(value) for value in vector):
        raise ValueError("Embedding must contain finite values.")
    return vector


def _embedding_values(response: Any) -> list[float]:
    embeddings = response.embeddings
    if not embeddings or embeddings[0].values is None:
        raise ValueError("The embedding model returned no vector.")

    try:
        values = [float(value) for value in embeddings[0].values]
    except (TypeError, ValueError) as exc:
        raise ValueError("The embedding model returned an invalid vector.") from exc

    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("The embedding model returned an invalid vector.")
    return values


def _embed_config(task_type: str, dimensions: int) -> types.EmbedContentConfig:
    return types.EmbedContentConfig(
        task_type=task_type, output_dimensionality=dimensions
    )


def embed_text(
    client,
    text: str,
    *,
    task_type: str,
    model: str | None = None,
    dimensions: int = EMBEDDING_DIMENSIONS,
) -> list[float]:
    with spans.step("embed"):
        response = client.models.embed_content(
            model=model or embedding_model(),
            contents=text,
            config=_embed_config(task_type, dimensions),
        )
    return _embedding_values(response)


async def embed_text_async(
    client,
    text: str,
    *,
    task_type: str,
    model: str | None = None,
    dimensions: int = EMBEDDING_DIMENSIONS,
) -> list[float]:
    response = await client.models.embed_content(
        model=model or embedding_model(),
        contents=text,
        config=_embed_config(task_type, dimensions),
    )
    return _embedding_values(response)
