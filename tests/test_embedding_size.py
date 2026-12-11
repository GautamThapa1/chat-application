"""Embeddings are requested at one fixed size, for documents and queries alike."""

import asyncio
from types import SimpleNamespace

from backend.llm import embeddings


class _Models:
    def __init__(self):
        self.configs = []

    def embed_content(self, *, model, contents, config):
        self.configs.append(config)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0])])


class _AsyncModels(_Models):
    async def embed_content(self, **kwargs):
        return _Models.embed_content(self, **kwargs)


def test_embeddings_default_to_768_dimensions():
    client = SimpleNamespace(models=_Models())
    embeddings.embed_text(client, "text", task_type=embeddings.DOCUMENT_TASK_TYPE)
    embeddings.embed_text(client, "text", task_type=embeddings.QUERY_TASK_TYPE)
    assert [c.output_dimensionality for c in client.models.configs] == [768, 768]


def test_async_embeddings_use_the_same_size():
    client = SimpleNamespace(models=_AsyncModels())
    asyncio.run(embeddings.embed_text_async(
        client, "text", task_type=embeddings.DOCUMENT_TASK_TYPE))
    assert client.models.configs[0].output_dimensionality == 768


def test_another_size_can_be_requested_for_measurement():
    client = SimpleNamespace(models=_Models())
    embeddings.embed_text(
        client, "text", task_type=embeddings.DOCUMENT_TASK_TYPE, dimensions=3072)
    assert client.models.configs[0].output_dimensionality == 3072
