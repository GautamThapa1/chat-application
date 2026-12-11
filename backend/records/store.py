"""The records database: only the records service opens it."""

from __future__ import annotations

import os

from backend import sqlcipher

DB_PATH = os.getenv("RECORDS_DB_PATH", "records.db")


def get_connection():
    return sqlcipher.connect(DB_PATH)


def init_db() -> None:
    conn = get_connection()
    try:
        with conn:
            # A retried write returns its first answer (same user and key).
            conn.execute("""
                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    user_id       INTEGER NOT NULL,
                    key           TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at    INTEGER NOT NULL,
                    PRIMARY KEY (user_id, key)
                )
            """)
    finally:
        conn.close()
