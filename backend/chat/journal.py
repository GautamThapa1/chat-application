"""The journal in chat: each chat's journal question state
(`journal_questions`, for "more" and follow-ups). Entries live in records,
and the web app saves journal cards there (plan 2b).
"""

import json

from backend.chat import db


def create_tables(conn) -> None:
    """Chat's journal tables inside init_db()'s transaction: the per-chat
    question state. Entries live in records."""
    # Pending changes now wait in the agent's graph state (record proposals).
    conn.execute("DROP TABLE IF EXISTS journal_drafts")
    # The chat's latest journal question, for "more" and follow-ups. IDs and
    # the user's own questions only; entry text is re-read from the entries.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS journal_questions (
            conversation_id INTEGER PRIMARY KEY,
            user_id         INTEGER NOT NULL,
            state           TEXT NOT NULL,
            FOREIGN KEY (conversation_id, user_id)
                REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE
        )
    """)




# --------------------------------------------------------------------------- #
# The chat's latest question
# --------------------------------------------------------------------------- #
def _read(work):
    conn = db.get_connection()
    try:
        return work(conn)
    finally:
        conn.close()


def _write(work):
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return work(conn)
    finally:
        conn.close()


def clear_questions(user_id: int) -> None:
    """The journal was deleted: its saved questions name entries that are gone."""
    _write(lambda conn: conn.execute(
        "DELETE FROM journal_questions WHERE user_id = ?", (user_id,)))


def save_question(user_id: int, conversation_id: int, state: dict) -> None:
    _write(lambda conn: conn.execute(
        """INSERT INTO journal_questions (conversation_id, user_id, state)
           VALUES (?, ?, ?)
           ON CONFLICT(conversation_id) DO UPDATE SET state = excluded.state
            WHERE user_id = excluded.user_id""",
        (conversation_id, user_id, json.dumps(state)),
    ))


def load_question(user_id: int, conversation_id: int) -> dict | None:
    row = _read(lambda conn: conn.execute(
        "SELECT state FROM journal_questions WHERE conversation_id = ? AND user_id = ?",
        (conversation_id, user_id),
    ).fetchone())
    return None if row is None else json.loads(row["state"])
