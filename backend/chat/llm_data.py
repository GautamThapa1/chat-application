"""What chat still serves the LLM library (plan 2b): the turn seed, the
web-search quota, delete cards, the user's timezone and the journal-question
state. Notes, memories and tasks live in records; the web app reaches them
itself. ``data_rpc`` serves these methods over ``CallData``.

Importing this module registers chat's checkpoint provider as the library's
default (code that runs outside a turn, tests).
"""

from __future__ import annotations

from backend.chat import checkpoint_store, clear_cards, db, journal
from backend.llm import ports


class ChatDataAdapter:
    def turn_seed(self, user_id: int, conversation_id: int, anchor: int, prompt: str,
                  attachment_ids: list[str], mode: str) -> str:
        return db.turn_seed(user_id, conversation_id, anchor, prompt, attachment_ids, mode)

    def reserve_web_search(self, user_id: int, daily_limit: int, monthly_limit: int,
                           now: int | None = None, user_monthly_limit: int = 100,
                           credits: int = 1, extra: bool = False) -> bool:
        return db.reserve_web_search(
            user_id, daily_limit, monthly_limit, now, user_monthly_limit, credits, extra)

    def clear_card_request(self, user_id: int, conversation_id: int, action: str,
                           scope: str = "", ttl_seconds: int = 600) -> None:
        return clear_cards.request(user_id, conversation_id, action, scope, ttl_seconds)

    def user_timezone(self, user_id: int) -> str:
        return db.get_user_timezone(user_id)

    def journal_load_question(self, user_id: int, conversation_id: int) -> dict | None:
        return journal.load_question(user_id, conversation_id)

    def journal_save_question(self, user_id: int, conversation_id: int, state: dict) -> None:
        return journal.save_question(user_id, conversation_id, state)


ports.set_default_checkpoints(checkpoint_store.turn_checkpoint)
