"""Attachments (PNG, JPEG and PDF): storage, quotas and ownership checks.

All SQL for the ``attachments`` table lives here. A row with a NULL
``message_id`` is a pending upload that was never sent.
"""

import hashlib
import io
import logging
import os
import time

import pypdf

from backend.service import db

logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", "4000000"))
MAX_IMAGES_PER_MESSAGE = int(os.getenv("MAX_IMAGES_PER_MESSAGE", "3"))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "10"))
ATTACHMENT_USER_QUOTA_BYTES = int(os.getenv("ATTACHMENT_USER_QUOTA_BYTES", "50000000"))
ATTACHMENT_GLOBAL_QUOTA_BYTES = int(
    os.getenv("ATTACHMENT_GLOBAL_QUOTA_BYTES", "500000000")
)
ATTACHMENT_RETENTION_DAYS = int(os.getenv("ATTACHMENT_RETENTION_DAYS", "90"))
ORPHAN_TTL_SECONDS = int(os.getenv("ORPHAN_TTL_SECONDS", "3600"))

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
_PDF_MAGIC = b"%PDF-"

_COLUMNS = (
    "attachment_id, user_id, conversation_id, message_id, mime, filename,"
    " size_bytes, sha256, data, created_at"
)


def create_tables(conn) -> None:
    """Create or migrate the table inside init_db()'s transaction.

    The first release allowed only PNG and JPEG in a CHECK constraint, which
    SQLite cannot alter in place: that table is rebuilt (rows and ids kept)
    with the PDF type and a ``pages`` column. Nothing references this table.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'attachments'"
    ).fetchone()
    migrate = row is not None and "application/pdf" not in row[0]
    if migrate:
        logger.info("Migrating table attachments: adding PDFs (rows kept)")
        conn.execute("ALTER TABLE attachments RENAME TO attachments_old")
        # The old indexes keep their names and follow the renamed table, which
        # would make CREATE INDEX IF NOT EXISTS below skip them.
        conn.execute("DROP INDEX IF EXISTS idx_attachments_user")
        conn.execute("DROP INDEX IF EXISTS idx_attachments_message")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS attachments (
            attachment_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL,
            conversation_id INTEGER NOT NULL,
            message_id      INTEGER REFERENCES messages(message_id) ON DELETE CASCADE,
            mime            TEXT NOT NULL
                CHECK (mime IN ('image/png', 'image/jpeg', 'application/pdf')),
            filename        TEXT NOT NULL,
            size_bytes      INTEGER NOT NULL,
            sha256          TEXT NOT NULL,
            data            BLOB NOT NULL,
            created_at      INTEGER NOT NULL,
            pages           INTEGER,
            FOREIGN KEY (conversation_id, user_id)
                REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE
        )
    """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_attachments_user ON attachments(user_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_attachments_message ON attachments(message_id)"
    )
    if migrate:
        conn.execute(
            f"INSERT INTO attachments ({_COLUMNS}) SELECT {_COLUMNS} FROM attachments_old"
        )
        # Keep the AUTOINCREMENT counter so an id that was ever used is never reused.
        seq = conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = 'attachments_old'"
        ).fetchone()
        if seq is not None:
            updated = conn.execute(
                "UPDATE sqlite_sequence SET seq = MAX(seq, ?) WHERE name = 'attachments'",
                (seq[0],),
            ).rowcount
            if not updated:
                conn.execute(
                    "INSERT INTO sqlite_sequence (name, seq) VALUES ('attachments', ?)",
                    (seq[0],),
                )
        conn.execute("DROP TABLE attachments_old")


def purge_attachments(conn=None, now: int | None = None) -> int:
    """Delete unsent uploads older than ORPHAN_TTL_SECONDS and any attachment
    older than ATTACHMENT_RETENTION_DAYS. Returns the number of rows deleted.

    With ``conn`` the caller's transaction is used and nothing is committed or
    closed; otherwise a connection is opened and committed here. SQLite reuses
    the freed pages for later rows, but the database file does not shrink.
    """
    now = int(time.time()) if now is None else now
    own = conn is None
    if own:
        conn = db.get_connection()
    try:
        cur = conn.execute(
            """DELETE FROM attachments
                WHERE (message_id IS NULL AND created_at < ?)
                   OR created_at < ?""",
            (now - ORPHAN_TTL_SECONDS, now - ATTACHMENT_RETENTION_DAYS * 86400),
        )
        deleted = cur.rowcount
        if own:
            conn.commit()
        return deleted
    finally:
        if own:
            conn.close()


def detect_mime(data: bytes) -> str | None:
    if data.startswith(_PNG_MAGIC):
        return "image/png"
    if data.startswith(_JPEG_MAGIC):
        return "image/jpeg"
    if data.startswith(_PDF_MAGIC):
        return "application/pdf"
    return None


def inspect_pdf(data: bytes) -> int:
    """The page count of a PDF the app accepts; raises db.InvalidInput otherwise.

    Only the page tree is read (no text, no rendering). Every parser failure,
    including recursion limits on hostile page trees, is reported as one
    readable rejection.
    """
    try:
        reader = pypdf.PdfReader(io.BytesIO(data), strict=False)
        encrypted = bool(reader.is_encrypted)
        pages = 0 if encrypted else len(reader.pages)
    except Exception:
        raise db.InvalidInput("That PDF could not be read.") from None
    if encrypted:
        raise db.InvalidInput(
            "That PDF is password-protected. Remove the password and try again."
        )
    if pages < 1:
        raise db.InvalidInput("That PDF could not be read.")
    if pages > MAX_PDF_PAGES:
        raise db.InvalidInput(f"That PDF has more than {MAX_PDF_PAGES} pages.")
    return pages


def save_attachment_in_transaction(
    conn,
    user_id: int,
    conversation_id: int,
    filename: str,
    data: bytes,
    *,
    pages: int | None = None,
) -> dict:
    mime = detect_mime(data)
    if mime is None:
        raise db.InvalidInput("Only PNG, JPEG and PDF files are supported.")
    if len(data) > MAX_IMAGE_BYTES:
        raise db.InvalidInput("That file is too large.")
    if mime == "application/pdf" and pages is None:
        pages = inspect_pdf(data)  # callers outside a transaction pass pages in
    if mime != "application/pdf":
        pages = None
    owned = conn.execute(
        "SELECT 1 FROM conversations WHERE conversation_id = ? AND user_id = ?",
        (conversation_id, user_id),
    ).fetchone()
    if owned is None:
        raise db.InvalidInput("Conversation not found.")
    purge_attachments(conn)  # freed space counts toward the quota below
    user_bytes = conn.execute(
        "SELECT COALESCE(SUM(size_bytes), 0) FROM attachments WHERE user_id = ?",
        (user_id,),
    ).fetchone()[0]
    global_bytes = conn.execute(
        "SELECT COALESCE(SUM(size_bytes), 0) FROM attachments"
    ).fetchone()[0]
    if (
        user_bytes + len(data) > ATTACHMENT_USER_QUOTA_BYTES
        or global_bytes + len(data) > ATTACHMENT_GLOBAL_QUOTA_BYTES
    ):
        raise db.InvalidInput("File storage is full. Delete older files and try again.")
    cur = conn.execute(
        """INSERT INTO attachments
               (user_id, conversation_id, mime, filename, size_bytes, sha256,
                data, created_at, pages)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (user_id, conversation_id, mime, filename, len(data),
         hashlib.sha256(data).hexdigest(), data, int(time.time()), pages),
    )
    return {
        "id": cur.lastrowid,
        "mime": mime,
        "filename": filename,
        "size_bytes": len(data),
        "pages": pages or 0,
    }


def save_attachment_idempotent(
    user_id: int, conversation_id: int, upload_id: str, filename: str, data: bytes
) -> dict:
    if not upload_id or not upload_id.strip():
        raise db.InvalidInput("Upload id is required.")
    # Parse a PDF before the write transaction opens, so the database write
    # lock is never held while a file is being read. An oversized file is left
    # for the transaction to reject without being parsed.
    pages = None
    if detect_mime(data) == "application/pdf" and len(data) <= MAX_IMAGE_BYTES:
        pages = inspect_pdf(data)
    # run_idempotent_request opens the BEGIN IMMEDIATE transaction, so the
    # quota check and the insert cannot interleave with another upload.
    return db.run_idempotent_request(
        user_id,
        upload_id,
        "save_attachment",
        {
            "conversation_id": conversation_id,
            "filename": filename,
            "sha256": hashlib.sha256(data).hexdigest(),
        },
        lambda conn: save_attachment_in_transaction(
            conn, user_id, conversation_id, filename, data, pages=pages
        ),
    )


def get_attachment(user_id: int, attachment_id: int) -> dict | None:
    conn = db.get_connection()
    try:
        row = conn.execute(
            """SELECT mime, filename, data, size_bytes FROM attachments
                WHERE attachment_id = ? AND user_id = ?""",
            (attachment_id, user_id),
        ).fetchone()
        if row is None:
            return None
        return {
            "mime": row["mime"],
            "filename": row["filename"],
            "data": bytes(row["data"]),
            "size_bytes": row["size_bytes"],
        }
    finally:
        conn.close()


def delete_attachment(user_id: int, attachment_id: int) -> bool:
    conn = db.get_connection()
    try:
        with conn:
            cur = conn.execute(
                "DELETE FROM attachments WHERE attachment_id = ? AND user_id = ?",
                (attachment_id, user_id),
            )
            return cur.rowcount > 0
    finally:
        conn.close()


def usage(user_id: int) -> dict:
    conn = db.get_connection()
    try:
        user_bytes = conn.execute(
            "SELECT COALESCE(SUM(size_bytes), 0) FROM attachments WHERE user_id = ?",
            (user_id,),
        ).fetchone()[0]
        global_bytes = conn.execute(
            "SELECT COALESCE(SUM(size_bytes), 0) FROM attachments"
        ).fetchone()[0]
        return {"user_bytes": user_bytes, "global_bytes": global_bytes}
    finally:
        conn.close()


_UNAVAILABLE = "An attached image is no longer available."


class AttachmentUnavailable(db.InvalidInput):
    """An image sent with a message cannot be used. Its message is shown to
    the user even on the chat stream, whose other errors stay generic."""


def _check_ids(attachment_ids) -> list[int]:
    ids = list(attachment_ids)
    if len(ids) > MAX_IMAGES_PER_MESSAGE:
        raise AttachmentUnavailable(
            f"A message can have at most {MAX_IMAGES_PER_MESSAGE} images."
        )
    if len(set(ids)) != len(ids):
        raise AttachmentUnavailable("The same image is attached twice.")
    return ids


def _pending_rows(
    conn, user_id: int, conversation_id: int, ids: list[int], check_age: bool = True
):
    """The usable pending uploads among `ids`, in the order given.

    Usable: this user's, this conversation's, not yet sent, and (when
    `check_age`) not past ORPHAN_TTL_SECONDS (an expired row may still wait
    for the purge).
    """
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        f"""SELECT attachment_id, mime, data FROM attachments
             WHERE user_id = ? AND conversation_id = ? AND message_id IS NULL
               AND created_at >= ? AND attachment_id IN ({marks})""",
        (user_id, conversation_id,
         int(time.time()) - ORPHAN_TTL_SECONDS if check_age else 0, *ids),
    ).fetchall()
    if len(rows) != len(ids):
        raise AttachmentUnavailable(_UNAVAILABLE)
    by_id = {row["attachment_id"]: row for row in rows}
    return [by_id[i] for i in ids]


def _image(row) -> dict:
    return {"id": row["attachment_id"], "mime": row["mime"], "data": bytes(row["data"])}


def load_for_turn(user_id: int, conversation_id: int, attachment_ids) -> list[dict]:
    """The images of a new message, each {"id", "mime", "data"}.

    Raises InvalidInput unless every id is a usable pending upload (see
    _pending_rows), listed once, with at most MAX_IMAGES_PER_MESSAGE ids.
    """
    ids = _check_ids(attachment_ids)
    conn = db.get_connection()
    try:
        return [_image(row) for row in _pending_rows(conn, user_id, conversation_id, ids)]
    finally:
        conn.close()


def link_to_message(conn, user_id: int, message_id: int, attachment_ids) -> None:
    """Attach pending uploads to a saved user message, inside the caller's
    transaction. Re-checks every id, so a race cannot attach an image twice;
    InvalidInput rolls back the caller's whole save."""
    ids = _check_ids(attachment_ids)
    if not ids:
        return
    message = conn.execute(
        """SELECT conversation_id FROM messages
            WHERE message_id = ? AND user_id = ? AND role = 'user'""",
        (message_id, user_id),
    ).fetchone()
    if message is None:
        raise AttachmentUnavailable(_UNAVAILABLE)
    # No age check: an image that was valid when the turn began must still
    # link, or a reply that took minutes would be lost. The purge still wins.
    _pending_rows(conn, user_id, message["conversation_id"], ids, check_age=False)
    marks = ",".join("?" * len(ids))
    linked = conn.execute(
        f"""UPDATE attachments SET message_id = ?
             WHERE user_id = ? AND conversation_id = ? AND message_id IS NULL
               AND attachment_id IN ({marks})""",
        (message_id, user_id, message["conversation_id"], *ids),
    ).rowcount
    if linked != len(ids):
        raise AttachmentUnavailable(_UNAVAILABLE)


def list_for_message(user_id: int, message_id: int) -> list[dict]:
    """The images sent with one message, each {"id", "mime", "data"}."""
    conn = db.get_connection()
    try:
        rows = conn.execute(
            """SELECT attachment_id, mime, data FROM attachments
                WHERE user_id = ? AND message_id = ?
                ORDER BY attachment_id""",
            (user_id, message_id),
        ).fetchall()
        return [_image(row) for row in rows]
    finally:
        conn.close()


def metadata_by_message(conn, user_id: int, conversation_id: int) -> dict[int, list[dict]]:
    """Attachment metadata (no bytes) of a conversation's sent messages."""
    rows = conn.execute(
        """SELECT attachment_id, message_id, mime, filename, size_bytes, pages
             FROM attachments
            WHERE user_id = ? AND conversation_id = ? AND message_id IS NOT NULL
            ORDER BY attachment_id""",
        (user_id, conversation_id),
    ).fetchall()
    found: dict[int, list[dict]] = {}
    for row in rows:
        found.setdefault(row["message_id"], []).append({
            "id": row["attachment_id"],
            "mime": row["mime"],
            "filename": row["filename"],
            "size_bytes": row["size_bytes"],
            "pages": row["pages"] or 0,
        })
    return found


def message_has_images(user_id: int, message_id: int) -> bool:
    conn = db.get_connection()
    try:
        return conn.execute(
            "SELECT 1 FROM attachments WHERE user_id = ? AND message_id = ? LIMIT 1",
            (user_id, message_id),
        ).fetchone() is not None
    finally:
        conn.close()
