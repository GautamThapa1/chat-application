"""Attachment storage: type detection, PDFs, quotas, ownership, cascades, migration."""

import io
import threading

import pypdf
import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import attachments, db

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 32
JPEG = b"\xff\xd8\xff\xe0" + b"y" * 32


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "att.db"))
    monkeypatch.setenv("DATABASE_KEY", "att-test-key")
    db.init_db()
    alice = make_user("alice", "correct-horse")
    bob = make_user("bob", "another-horse")
    return {
        "alice": alice,
        "bob": bob,
        "a_conv": db.create_conversation(alice, "A")["id"],
        "b_conv": db.create_conversation(bob, "B")["id"],
    }


def _count():
    conn = db.get_connection()
    try:
        return conn.execute("SELECT COUNT(*) FROM attachments").fetchone()[0]
    finally:
        conn.close()


def _exec(sql, params=()):
    conn = db.get_connection()
    try:
        with conn:
            conn.execute(sql, params)
    finally:
        conn.close()


def test_save_detects_png_and_jpeg_and_rejects_others(env):
    u, c = env["alice"], env["a_conv"]
    png = attachments.save_attachment_idempotent(u, c, "u1", "a.jpg", PNG)
    jpg = attachments.save_attachment_idempotent(u, c, "u2", "b.png", JPEG)
    assert png["mime"] == "image/png" and jpg["mime"] == "image/jpeg"
    assert png["size_bytes"] == len(PNG) and png["filename"] == "a.jpg"
    bad = [b"hello", b"<svg xmlns='x'></svg>", b"GIF89a" + b"z" * 20, b"",
           PNG + b"x" * attachments.MAX_IMAGE_BYTES]
    for i, data in enumerate(bad):
        with pytest.raises(db.InvalidInput):
            attachments.save_attachment_idempotent(u, c, f"bad{i}", "f", data)
    assert _count() == 2


def test_save_is_idempotent_per_upload_id(env):
    u, c = env["alice"], env["a_conv"]
    first = attachments.save_attachment_idempotent(u, c, "same", "a.png", PNG)
    second = attachments.save_attachment_idempotent(u, c, "same", "a.png", PNG)
    assert first == second and _count() == 1


def test_user_cannot_read_or_delete_another_users_attachment(env):
    saved = attachments.save_attachment_idempotent(
        env["alice"], env["a_conv"], "u", "a.png", PNG
    )
    assert attachments.get_attachment(env["bob"], saved["id"]) is None
    assert attachments.delete_attachment(env["bob"], saved["id"]) is False
    got = attachments.get_attachment(env["alice"], saved["id"])
    assert got["data"] == PNG and got["mime"] == "image/png"
    assert attachments.delete_attachment(env["alice"], saved["id"]) is True
    assert attachments.get_attachment(env["alice"], saved["id"]) is None


def test_user_quota_and_global_quota_enforced(env, monkeypatch):
    size = len(PNG)
    monkeypatch.setattr(attachments, "ATTACHMENT_USER_QUOTA_BYTES", size * 2)
    monkeypatch.setattr(attachments, "ATTACHMENT_GLOBAL_QUOTA_BYTES", size * 3)
    a, ac, b, bc = env["alice"], env["a_conv"], env["bob"], env["b_conv"]
    attachments.save_attachment_idempotent(a, ac, "1", "f", PNG)
    attachments.save_attachment_idempotent(a, ac, "2", "f", PNG)
    with pytest.raises(db.InvalidInput, match="File storage is full"):
        attachments.save_attachment_idempotent(a, ac, "3", "f", PNG)
    attachments.save_attachment_idempotent(b, bc, "4", "f", PNG)
    with pytest.raises(db.InvalidInput, match="File storage is full"):
        attachments.save_attachment_idempotent(b, bc, "5", "f", PNG)
    assert attachments.usage(a) == {"user_bytes": size * 2, "global_bytes": size * 3}


def test_concurrent_uploads_cannot_exceed_quota(env, monkeypatch):
    size = len(PNG)
    monkeypatch.setattr(attachments, "ATTACHMENT_USER_QUOTA_BYTES", size * 3)
    barrier = threading.Barrier(8)
    results = []

    def upload(i):
        barrier.wait()
        try:
            attachments.save_attachment_idempotent(
                env["alice"], env["a_conv"], f"k{i}", "f", PNG
            )
            results.append("ok")
        except db.InvalidInput:
            results.append("full")

    threads = [threading.Thread(target=upload, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 3 and results.count("full") == 5
    assert attachments.usage(env["alice"])["user_bytes"] == size * 3


def test_conversation_must_belong_to_user(env):
    with pytest.raises(db.InvalidInput):
        attachments.save_attachment_idempotent(
            env["alice"], env["b_conv"], "u", "a.png", PNG
        )
    assert _count() == 0


def test_deleting_conversation_or_user_removes_attachments(env):
    attachments.save_attachment_idempotent(env["alice"], env["a_conv"], "1", "f", PNG)
    attachments.save_attachment_idempotent(env["bob"], env["b_conv"], "2", "f", PNG)
    assert db.delete_conversation(env["alice"], env["a_conv"]) is True
    assert _count() == 1
    _exec("DELETE FROM users WHERE id = ?", (env["bob"],))
    assert _count() == 0


def test_deleting_a_message_removes_its_attachments(env):
    saved = attachments.save_attachment_idempotent(
        env["alice"], env["a_conv"], "1", "f", PNG
    )
    _exec(
        "INSERT INTO messages (conversation_id, user_id, role, content) VALUES (?, ?, 'user', 'hi')",
        (env["a_conv"], env["alice"]),
    )
    conn = db.get_connection()
    try:
        mid = conn.execute("SELECT message_id FROM messages").fetchone()[0]
    finally:
        conn.close()
    _exec("UPDATE attachments SET message_id = ? WHERE attachment_id = ?", (mid, saved["id"]))
    _exec("DELETE FROM messages WHERE message_id = ?", (mid,))
    assert _count() == 0


@pytest.mark.parametrize("upload_id", ["", "   ", None])
def test_save_requires_upload_id(env, upload_id):
    with pytest.raises(db.InvalidInput, match="Upload id is required."):
        attachments.save_attachment_idempotent(
            env["alice"], env["a_conv"], upload_id, "a.png", PNG
        )
    assert _count() == 0


NOW = 10_000_000


def _add(env, created_at, sent=False, user="alice", conv="a_conv"):
    """Insert a row directly with a controlled created_at; return its id.

    Direct SQL, because saving through the API would itself purge old rows.
    """
    conn = db.get_connection()
    try:
        with conn:
            message_id = None
            if sent:
                message_id = conn.execute(
                    "INSERT INTO messages (conversation_id, user_id, role, content)"
                    " VALUES (?, ?, 'user', 'hi')",
                    (env[conv], env[user]),
                ).lastrowid
            return conn.execute(
                """INSERT INTO attachments
                       (user_id, conversation_id, message_id, mime, filename,
                        size_bytes, sha256, data, created_at)
                   VALUES (?, ?, ?, 'image/png', 'f', ?, 'h', ?, ?)""",
                (env[user], env[conv], message_id, len(PNG), PNG, created_at),
            ).lastrowid
    finally:
        conn.close()


def test_unsent_upload_is_purged_after_an_hour(env):
    old = _add(env, NOW - attachments.ORPHAN_TTL_SECONDS - 1)
    fresh = _add(env, NOW - attachments.ORPHAN_TTL_SECONDS + 1)
    assert attachments.purge_attachments(now=NOW) == 1
    assert attachments.get_attachment(env["alice"], old) is None
    assert attachments.get_attachment(env["alice"], fresh) is not None


def test_sent_upload_survives_an_hour_but_not_retention_days(env):
    limit = attachments.ATTACHMENT_RETENTION_DAYS * 86400
    hour_old = _add(env, NOW - 2 * attachments.ORPHAN_TTL_SECONDS, sent=True)
    expired = _add(env, NOW - limit - 1, sent=True)
    assert attachments.purge_attachments(now=NOW) == 1
    assert attachments.get_attachment(env["alice"], hour_old) is not None
    assert attachments.get_attachment(env["alice"], expired) is None


def test_purge_frees_quota(env, monkeypatch):
    monkeypatch.setattr(attachments, "ATTACHMENT_USER_QUOTA_BYTES", len(PNG))
    _add(env, 1)  # ancient orphan fills the quota
    saved = attachments.save_attachment_idempotent(
        env["alice"], env["a_conv"], "next", "f", PNG
    )
    assert attachments.get_attachment(env["alice"], saved["id"]) is not None
    assert attachments.usage(env["alice"])["user_bytes"] == len(PNG)


def test_purge_removes_only_expired_rows(env):
    limit = attachments.ATTACHMENT_RETENTION_DAYS * 86400
    keep = [
        _add(env, NOW),
        _add(env, NOW - 10, sent=True),
        _add(env, NOW - limit + 5, sent=True, user="bob", conv="b_conv"),
    ]
    _add(env, NOW - limit - 5, user="bob", conv="b_conv")
    assert attachments.purge_attachments(now=NOW) == 1
    assert _count() == 3
    for att_id, user in zip(keep, ("alice", "alice", "bob")):
        assert attachments.get_attachment(env[user], att_id) is not None


# ---- attaching images to a chat turn (Task 6) ------------------------------ #
def _upload(env, key, user="alice", conv="a_conv", data=PNG):
    return attachments.save_attachment_idempotent(
        env[user], env[conv], key, f"{key}.png", data
    )["id"]


def _messages(env):
    return db.get_conversation_messages(env["alice"], env["a_conv"])


def test_image_only_message_is_accepted_and_saved(env):
    image = _upload(env, "img")
    assert db.save_conversation(
        env["alice"], env["a_conv"], "", "A cat.", "r1", attachment_ids=[image]
    ) == "saved"
    user, reply = _messages(env)
    assert (user["role"], user["content"]) == ("user", "")
    assert [a["id"] for a in user["attachments"]] == [image]
    assert reply["attachments"] == []


def test_image_only_first_message_titles_conversation_image(env):
    env["a_conv"] = db.create_conversation(env["alice"])["id"]  # "New chat"
    image = _upload(env, "img")
    db.save_conversation(env["alice"], env["a_conv"], "", "A cat.", "r1",
                         attachment_ids=[image])
    assert db.get_conversation(env["alice"], env["a_conv"])["title"] == "Image"
    assert db.conversation_title_from_message("") == "New chat"


def test_saved_message_lists_its_attachments(env):
    first = _upload(env, "one")
    second = _upload(env, "two", data=JPEG)
    db.save_conversation(env["alice"], env["a_conv"], "Look", "Nice.", "r1",
                         attachment_ids=[first, second])
    assert _messages(env)[0]["attachments"] == [
        {"id": first, "mime": "image/png", "filename": "one.png", "size_bytes": len(PNG),
         "pages": 0},
        {"id": second, "mime": "image/jpeg", "filename": "two.png", "size_bytes": len(JPEG),
         "pages": 0},
    ]
    # Bob sees none of it.
    assert db.get_conversation_messages(env["bob"], env["a_conv"]) == []


def test_link_rejects_an_image_already_linked_and_rolls_back(env):
    image = _upload(env, "img")
    db.save_conversation(env["alice"], env["a_conv"], "Q1", "A1", "r1",
                         attachment_ids=[image])
    with pytest.raises(db.InvalidInput):
        db.save_conversation(env["alice"], env["a_conv"], "Q2", "A2", "r2",
                             attachment_ids=[image])
    assert [m["content"] for m in _messages(env)] == ["Q1", "A1"]


def test_edit_keeps_attachments_and_drops_later_ones(env):
    first = _upload(env, "one")
    db.save_conversation(env["alice"], env["a_conv"], "Q1", "A1", "r1",
                         attachment_ids=[first])
    later = _upload(env, "two")
    db.save_conversation(env["alice"], env["a_conv"], "Q2", "A2", "r2",
                         attachment_ids=[later])
    user_id = _messages(env)[0]["id"]
    assert db.replace_edited_turn(env["alice"], env["a_conv"], user_id, "", "A1b", "r3")
    rows = _messages(env)
    assert [(m["content"], [a["id"] for a in m["attachments"]]) for m in rows] == [
        ("", [first]), ("A1b", []),
    ]
    assert attachments.get_attachment(env["alice"], later) is None


def test_load_for_turn_returns_bytes_of_pending_images(env):
    image = _upload(env, "img")
    assert attachments.load_for_turn(env["alice"], env["a_conv"], [image]) == [
        {"id": image, "mime": "image/png", "data": PNG}
    ]
    assert attachments.load_for_turn(env["alice"], env["a_conv"], []) == []


def test_load_for_turn_rejects_bad_ids(env):
    a, c = env["alice"], env["a_conv"]
    other_conv = db.create_conversation(a, "other")["id"]
    mine = _upload(env, "mine")
    foreign = _upload(env, "foreign", user="bob", conv="b_conv")
    elsewhere = attachments.save_attachment_idempotent(a, other_conv, "x", "x.png", PNG)["id"]
    linked = _upload(env, "linked")
    db.save_conversation(a, c, "Q", "A", "r1", attachment_ids=[linked])
    extra = [_upload(env, f"e{i}") for i in range(3)]
    for ids in ([foreign], [elsewhere], [linked], [mine, mine], [999_999],
                [mine, *extra]):
        with pytest.raises(db.InvalidInput):
            attachments.load_for_turn(a, c, ids)


def test_load_for_turn_rejects_an_expired_upload(env):
    old = _add(env, 1)  # far older than ORPHAN_TTL_SECONDS, not yet purged
    with pytest.raises(db.InvalidInput, match="no longer available"):
        attachments.load_for_turn(env["alice"], env["a_conv"], [old])


def test_list_for_message_and_preceding_user_message(env):
    image = _upload(env, "img")
    db.save_conversation(env["alice"], env["a_conv"], "Q", "A", "r1",
                         attachment_ids=[image])
    user, reply = _messages(env)
    assert db.preceding_user_message_id(env["alice"], env["a_conv"], reply["id"]) == user["id"]
    assert db.preceding_user_message_id(env["bob"], env["a_conv"], reply["id"]) is None
    assert attachments.list_for_message(env["alice"], user["id"]) == [
        {"id": image, "mime": "image/png", "data": PNG}
    ]
    assert attachments.list_for_message(env["bob"], user["id"]) == []


def test_upload_that_crosses_the_ttl_during_a_turn_still_links(env):
    import time

    # Loaded just inside the TTL; by save time it is past it.
    now = int(time.time())
    image = _add(env, now - attachments.ORPHAN_TTL_SECONDS + 60)
    assert attachments.load_for_turn(env["alice"], env["a_conv"], [image])
    _exec("UPDATE attachments SET created_at = ? WHERE attachment_id = ?",
          (now - attachments.ORPHAN_TTL_SECONDS - 1, image))
    db.save_conversation(env["alice"], env["a_conv"], "Q", "A", "r1",
                         attachment_ids=[image])
    assert [m["content"] for m in _messages(env)] == ["Q", "A"]
    assert [a["id"] for a in _messages(env)[0]["attachments"]] == [image]


def test_save_fails_when_a_purge_removed_the_upload_during_the_turn(env):
    image = _upload(env, "img")
    _exec("DELETE FROM attachments WHERE attachment_id = ?", (image,))
    with pytest.raises(db.InvalidInput):
        db.save_conversation(env["alice"], env["a_conv"], "Q", "A", "r1",
                             attachment_ids=[image])
    assert _messages(env) == []


# --------------------------------------------------------------------------- #
# PDFs
# --------------------------------------------------------------------------- #
def _pdf(pages=1, password=None):
    writer = pypdf.PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=72, height=72)
    if password:
        writer.encrypt(password)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_detect_mime_recognises_pdf():
    assert attachments.detect_mime(_pdf()) == "application/pdf"
    assert attachments.detect_mime(PNG) == "image/png"
    assert attachments.detect_mime(b"%PD") is None


def test_save_accepts_a_pdf_and_reports_pages(env):
    u, c = env["alice"], env["a_conv"]
    pdf = attachments.save_attachment_idempotent(u, c, "p1", "notes.pdf", _pdf(3))
    png = attachments.save_attachment_idempotent(u, c, "p2", "a.png", PNG)
    assert pdf["mime"] == "application/pdf" and pdf["pages"] == 3
    assert png["pages"] == 0
    assert attachments.get_attachment(u, pdf["id"])["mime"] == "application/pdf"


def test_pdf_over_the_page_limit_is_rejected(env, monkeypatch):
    monkeypatch.setattr(attachments, "MAX_PDF_PAGES", 2)
    u, c = env["alice"], env["a_conv"]
    assert attachments.save_attachment_idempotent(u, c, "ok", "a.pdf", _pdf(2))["pages"] == 2
    with pytest.raises(db.InvalidInput, match="more than 2 pages"):
        attachments.save_attachment_idempotent(u, c, "big", "b.pdf", _pdf(3))
    assert _count() == 1


def test_password_protected_pdf_is_rejected(env):
    with pytest.raises(db.InvalidInput, match="password-protected"):
        attachments.save_attachment_idempotent(
            env["alice"], env["a_conv"], "pw", "s.pdf", _pdf(1, password="pw")
        )
    assert _count() == 0


@pytest.mark.parametrize("data", [
    _pdf(2)[:150],                     # truncated
    b"%PDF-1.4 not really a pdf",      # right signature, junk body
    b"%PDF-",                          # signature only
])
def test_unreadable_pdf_is_rejected(env, data):
    with pytest.raises(db.InvalidInput, match="could not be read"):
        attachments.save_attachment_idempotent(
            env["alice"], env["a_conv"], "bad", "x.pdf", data
        )
    assert _count() == 0


def test_text_named_pdf_is_rejected_as_unsupported(env):
    with pytest.raises(db.InvalidInput, match="Only PNG, JPEG and PDF"):
        attachments.save_attachment_idempotent(
            env["alice"], env["a_conv"], "t", "notes.pdf", b"just some text"
        )


def test_pdf_parser_errors_become_invalid_input(env, monkeypatch):
    def boom(*args, **kwargs):
        raise RecursionError("page tree loops")

    monkeypatch.setattr(attachments.pypdf, "PdfReader", boom)
    with pytest.raises(db.InvalidInput, match="could not be read"):
        attachments.save_attachment_idempotent(
            env["alice"], env["a_conv"], "r", "loop.pdf", _pdf(1)
        )
    assert _count() == 0


def test_pdf_is_inspected_outside_the_write_transaction(env, monkeypatch):
    events = []
    real_inspect = attachments.inspect_pdf
    real_run = db.run_idempotent_request

    def inspect(data):
        events.append("inspect")
        return real_inspect(data)

    def run(*args, **kwargs):
        events.append("transaction")
        return real_run(*args, **kwargs)

    monkeypatch.setattr(attachments, "inspect_pdf", inspect)
    monkeypatch.setattr(db, "run_idempotent_request", run)
    attachments.save_attachment_idempotent(
        env["alice"], env["a_conv"], "o", "a.pdf", _pdf(1)
    )
    assert events == ["inspect", "transaction"]


def test_metadata_lists_pages(env):
    u, c = env["alice"], env["a_conv"]
    pdf = attachments.save_attachment_idempotent(u, c, "m1", "a.pdf", _pdf(4))
    png = attachments.save_attachment_idempotent(u, c, "m2", "a.png", PNG)
    db.save_conversation(u, c, "look", "ok", "req-1", attachment_ids=[pdf["id"], png["id"]])
    conn = db.get_connection()
    try:
        found = attachments.metadata_by_message(conn, u, c)
    finally:
        conn.close()
    items = [item for group in found.values() for item in group]
    assert {(i["id"], i["pages"]) for i in items} == {(pdf["id"], 4), (png["id"], 0)}


# --------------------------------------------------------------------------- #
# Migration of the table created by the image-only release
# --------------------------------------------------------------------------- #
_OLD_DDL = """
    CREATE TABLE attachments (
        attachment_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id         INTEGER NOT NULL,
        conversation_id INTEGER NOT NULL,
        message_id      INTEGER REFERENCES messages(message_id) ON DELETE CASCADE,
        mime            TEXT NOT NULL CHECK (mime IN ('image/png', 'image/jpeg')),
        filename        TEXT NOT NULL,
        size_bytes      INTEGER NOT NULL,
        sha256          TEXT NOT NULL,
        data            BLOB NOT NULL,
        created_at      INTEGER NOT NULL,
        FOREIGN KEY (conversation_id, user_id)
            REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE
    )
"""


def _index_names(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'attachments'"
        " AND name LIKE 'idx_attachments_%'"
    ).fetchall()
    return sorted(row[0] for row in rows)


def test_existing_database_with_old_attachments_table_is_migrated(env):
    u, c = env["alice"], env["a_conv"]
    db.save_conversation(u, c, "hello", "hi", "seed")
    message_id = db.get_conversation_messages(u, c)[0]["id"]

    conn = db.get_connection()
    try:
        with conn:
            conn.execute("DROP TABLE attachments")
            conn.execute(_OLD_DDL)
            conn.execute("CREATE INDEX idx_attachments_user ON attachments(user_id)")
            conn.execute("CREATE INDEX idx_attachments_message ON attachments(message_id)")
            for attachment_id, msg, data in ((1, None, PNG), (2, message_id, JPEG), (3, None, PNG)):
                conn.execute(
                    "INSERT INTO attachments (attachment_id, user_id, conversation_id,"
                    " message_id, mime, filename, size_bytes, sha256, data, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (attachment_id, u, c, msg,
                     "image/png" if data is PNG else "image/jpeg",
                     f"f{attachment_id}", len(data), "x", data, 4_000_000_000),
                )
            conn.execute("DELETE FROM attachments WHERE attachment_id = 3")  # counter stays at 3
    finally:
        conn.close()

    for _ in range(2):  # the second start must change nothing
        conn = db.get_connection()
        try:
            with conn:
                attachments.create_tables(conn)
            rows = conn.execute(
                "SELECT attachment_id, message_id, mime, filename, data FROM attachments"
                " ORDER BY attachment_id"
            ).fetchall()
            assert [(r[0], r[1], r[2], r[3], bytes(r[4])) for r in rows] == [
                (1, None, "image/png", "f1", PNG),
                (2, message_id, "image/jpeg", "f2", JPEG),
            ]
            assert _index_names(conn) == ["idx_attachments_message", "idx_attachments_user"]
            names = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()]
            assert "attachments_old" not in names
            columns = [r[1] for r in conn.execute("PRAGMA table_info(attachments)").fetchall()]
            assert "pages" in columns
        finally:
            conn.close()

    # a PDF is accepted now, and ids that were ever used are not reused
    pdf = attachments.save_attachment_idempotent(u, c, "after", "a.pdf", _pdf(2))
    assert pdf["pages"] == 2 and pdf["id"] > 3

    # cascades survive the rebuild: deleting the conversation removes its rows
    assert db.delete_conversation(u, c) is True
    assert _count() == 0
