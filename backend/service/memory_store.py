"""Persistence for user memories: thin wrappers over text_items."""

from backend.service import text_items
from backend.service.text_items import MEMORY


def save_memory_idempotent_in_transaction(conn, user_id: int, title: str, content: str) -> dict:
    return text_items.save_in_transaction(conn, MEMORY, user_id, title, content)


def save_memory(user_id: int, title: str, content: str) -> int:
    return text_items.save(MEMORY, user_id, title, content)


def save_memory_idempotent(user_id: int, title: str, content: str, idempotency_key: str) -> dict:
    return text_items.save_idempotent(MEMORY, user_id, title, content, idempotency_key)


def list_memories(user_id: int, limit: int = 20, offset: int = 0) -> tuple[list[dict], int]:
    return text_items.list_items(MEMORY, user_id, limit, offset)


def search_memories(user_id: int, keyword: str) -> list[dict]:
    return text_items.search(MEMORY, user_id, keyword)




def update_memory(user_id: int, memory_id: int, title: str, content: str) -> bool:
    return text_items.update(MEMORY, user_id, memory_id, title, content)


def update_memory_idempotent(
    user_id: int, memory_id: int, title: str, content: str, idempotency_key: str,
    expected: dict | None = None,
) -> dict:
    return text_items.update_idempotent(
        MEMORY, user_id, memory_id, title, content, idempotency_key, expected
    )




def delete_memory(user_id: int, memory_id: int) -> bool:
    return text_items.delete(MEMORY, user_id, memory_id)


def delete_memory_idempotent(user_id: int, memory_id: int, idempotency_key: str) -> dict:
    return text_items.delete_idempotent(MEMORY, user_id, memory_id, idempotency_key)


def get_pending_memory_embeddings(limit: int = 20, lease_owner: str | None = None) -> list[dict]:
    return text_items.get_pending(limit, lease_owner, kind=MEMORY)


def record_memory_embedding_failure(memory_id: int, error: str) -> None:
    text_items.record_failure(memory_id, error)


def upsert_memory_embedding(
    user_id: int, memory_id: int, embedding: list[float], model: str, content_hash: str
) -> bool:
    return text_items.upsert_embedding(
        MEMORY, user_id, memory_id, embedding, model, content_hash
    )




def search_memories_hybrid(
    user_id: int, keyword: str, query_embedding: list[float], model: str, limit: int = 20
) -> list[dict]:
    return text_items.search_hybrid(
        MEMORY, user_id, keyword, query_embedding, model, limit
    )


def clear_memories_idempotent(
    user_id: int, idempotency_key: str, *, confirmation: tuple[int, str | None] | None = None,
) -> dict:
    """Delete every memory of the user (their vectors go by cascade).

    Runs only with the user's "Delete all" on a card (clear_cards.confirm)."""
    from backend.service import db

    if confirmation is None or not idempotency_key:
        raise ValueError("Clearing memories needs a confirmation and an idempotency key.")

    def execute(conn) -> dict:
        db._consume_confirmation(conn, user_id, "clear_memories", confirmation)
        return {"deleted_count": text_items.clear_in_transaction(conn, MEMORY, user_id)}

    return db.run_idempotent_request(user_id, idempotency_key, "clear_memories", {}, execute)
