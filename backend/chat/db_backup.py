"""The chat database's backups: the shared ``backend.db_backup`` on chat's file.

The object names stay app.db.enc and owner.json, so existing backups restore.
"""

from __future__ import annotations

from backend import db_backup as _shared
from backend.chat import db

DEFAULT_INTERVAL_SECONDS = _shared.DEFAULT_INTERVAL_SECONDS
S3Store = _shared.S3Store


class DatabaseBackup(_shared.DatabaseBackup):
    def __init__(self, store, *, prefix: str = "",
                 interval: float = DEFAULT_INTERVAL_SECONDS):
        super().__init__(store, prefix=prefix, interval=interval,
                         name="app.db", owner_name="owner.json",
                         path=lambda: db.DB_PATH, connect=db.get_connection)


def from_env() -> DatabaseBackup | None:
    return _shared.from_env(DatabaseBackup)
