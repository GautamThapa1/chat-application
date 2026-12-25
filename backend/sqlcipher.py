"""SQLCipher connections, shared by every service that keeps a database.

The key comes from DATABASE_KEY (or the project's .env). SQLCipher spends about
100 ms turning the passphrase into a key on every open; the result depends only
on the passphrase and the file's salt, so it is derived once per process and
file and the database is opened with the raw key afterwards. A plaintext SQLite
file at the path is encrypted in place on first open.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
from pathlib import Path

import sqlcipher3
from dotenv import load_dotenv

from shared_common.common import spans

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def database_key(env_path: Path | None = None) -> str:
    load_dotenv(env_path or ENV_PATH)
    key = os.getenv("DATABASE_KEY")
    if not key:
        raise RuntimeError("Set DATABASE_KEY before opening the database.")
    return key


def apply_key(conn, key: str) -> None:
    """Apply the SQLCipher key and check it by reading the schema."""
    escaped_key = key.replace("'", "''")
    conn.execute(f"PRAGMA key = '{escaped_key}'")
    conn.execute("SELECT count(*) FROM sqlite_master").fetchone()


def _is_plaintext_database(path: str) -> bool:
    # Check whether the database is a plaintext SQLite file.
    # so we know if we are migrating encrypted or unencrypted database
    try:
        with open(path, "rb") as database_file:
            return database_file.read(16) == b"SQLite format 3\x00"
    except FileNotFoundError:
        return False


def _migrate_plaintext_database(path: str, key: str) -> None:
    # use a temporary database to migrate our old database to newer one
    path_obj = Path(path)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{path_obj.name}.",
        suffix=".encrypted",
        dir=path_obj.parent,
    )
    os.close(descriptor)
    try:
        conn = sqlcipher3.connect(temporary_path)
        try:
            apply_key(conn, key)
            conn.execute(
                "ATTACH DATABASE ? AS plaintext KEY ''",
                (str(path_obj.resolve()),),
            )
            conn.execute("SELECT sqlcipher_export('main', 'plaintext')").fetchone()
            conn.execute("DETACH DATABASE plaintext")
        finally:
            conn.close()

        conn = sqlcipher3.connect(temporary_path)
        try:
            apply_key(conn, key)
        finally:
            conn.close()

        source = sqlite3.connect(path)
        try:
            checkpoint = source.execute(
                "PRAGMA wal_checkpoint(TRUNCATE)"
            ).fetchone()
            if checkpoint and checkpoint[0] != 0:
                raise RuntimeError("Could not safely checkpoint the database.")
        finally:
            source.close()

        for suffix in ("-wal", "-shm"):
            try:
                os.unlink(str(path_obj) + suffix)
            except FileNotFoundError:
                pass
        os.replace(temporary_path, path)
    finally:
        for suffix in ("", "-wal", "-shm", "-journal"):
            try:
                os.unlink(temporary_path + suffix)
            except FileNotFoundError:
                pass


# SQLCipher spends about 100 ms turning the passphrase into a key on every
# open. The result depends only on the passphrase and the file's salt, so derive
# it once and open with the raw key afterwards (SQLCipher 4 default settings).
_KDF_ITERATIONS = 256_000
_raw_keys: dict[tuple[str, bytes], str] = {}


def _raw_database_key(passphrase: str, path: str) -> str | None:
    try:
        with open(path, "rb") as database_file:
            salt = database_file.read(16)
    except OSError:
        return None
    if len(salt) < 16:
        return None
    cache_key = (hashlib.sha256(passphrase.encode()).hexdigest(), salt)
    if cache_key not in _raw_keys:
        derived = hashlib.pbkdf2_hmac(
            "sha512", passphrase.encode(), salt, _KDF_ITERATIONS, 32
        )
        _raw_keys[cache_key] = f"x'{derived.hex()}{salt.hex()}'"
    return _raw_keys[cache_key]


def _open_with_key(path: str, key: str):
    conn = sqlcipher3.connect(path)
    try:
        apply_key(conn, key)
    except sqlcipher3.DatabaseError:
        conn.close()
        raise
    return conn


def connect(path: str, env_path: Path | None = None):
    """An open connection to the encrypted database at `path`."""
    with spans.step("open_db"):
        return _connect(path, env_path)


def _connect(path: str, env_path: Path | None):
    key = database_key(env_path)
    if _is_plaintext_database(path):
        _migrate_plaintext_database(path, key)

    conn = None
    raw_key = _raw_database_key(key, path)
    if raw_key is not None:
        try:
            conn = _open_with_key(path, raw_key)
        except sqlcipher3.DatabaseError:
            pass  # not a default-format database: let SQLCipher derive the key
    if conn is None:
        try:
            conn = _open_with_key(path, key)
        except sqlcipher3.DatabaseError as exc:
            raise RuntimeError(
                "Could not open the database with DATABASE_KEY; check the key "
                "or database integrity."
            ) from exc

    conn.row_factory = sqlcipher3.Row
    conn.execute("PRAGMA foreign_keys = ON")  # no orphan rows; ON DELETE CASCADE works
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn
