"""Card answers in the test process: the web app's proposals module over
chat's own checkpoint saver and turn markers (no sockets)."""

from backend.chat import db
from backend.chat.checkpoint_store import agent_saver


class LocalBackend:
    def saver(self, who):
        return agent_saver()

    def marker(self, who, conversation_id: int) -> dict | None:
        return db.turn_marker(who.user_id, conversation_id)

    def clear_marker(self, who, conversation_id: int, request_id: str) -> None:
        db.clear_turn_marker(who.user_id, conversation_id, request_id)
