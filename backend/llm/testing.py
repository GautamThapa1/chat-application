"""Test helpers for code that uses the LLM library without a service behind it."""

from __future__ import annotations

from typing import Any


class FakeChatData:
    """An in-memory ``ports.ChatData`` holding just enough to run simple turns.

    Notes and tasks are kept in lists; the rest is empty. Anything a test needs
    beyond that raises, so a test never passes by silently skipping a write.
    """

    def __init__(self, timezone: str = "UTC") -> None:
        self.notes: list[dict[str, Any]] = []
        self.tasks: list[dict[str, Any]] = []
        self.timezone = timezone

    def save_note_idempotent(self, user_id: int, title: str, content: str,
                             idempotency_key: str) -> dict:
        self.notes.append({"user_id": user_id, "title": title, "content": content})
        return {"id": len(self.notes), "title": title, "content": content, "created_at": ""}

    def search_notes(self, user_id: int, keyword: str) -> list[dict]:
        return [
            {"id": index, "title": note["title"], "content": note["content"]}
            for index, note in enumerate(self.notes, start=1)
            if note["user_id"] == user_id and keyword.lower() in
            f"{note['title']} {note['content']}".lower()
        ]

    def get_tasks(self, user_id: int) -> list[dict]:
        return [task for task in self.tasks if task["user_id"] == user_id]

    def user_timezone(self, user_id: int) -> str:
        return self.timezone

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)

        def missing(*args, **kwargs):
            raise NotImplementedError(f"FakeChatData has no {name}; add it for this test.")

        return missing
