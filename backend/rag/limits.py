"""What one user, and all users together, may store. Read on each use."""

import os

CHUNK_CHARS = 1500
CHUNK_OVERLAP = 200
READ_SECONDS = 100  # to read one PDF: the web app gives an upload 120
# What the process that reads a PDF may answer: read_pdf.py keeps to it,
# document_text.py refuses more.
SPARE_BYTES = 1_000_000  # for what is not text
BLOCKS_PER_PAGE = 200  # on average: a table and the text around it take a few lines
CELL_CHARS = 3  # the least a cell takes in a passage: "|  "


def _setting(name: str, default: int) -> int:
    return int(os.getenv(name) or default)


def max_bytes() -> int:
    return _setting("DOCUMENT_MAX_BYTES", 4_000_000)


def max_pages() -> int:
    return _setting("DOCUMENT_MAX_PAGES", 50)


def max_chunks() -> int:
    return _setting("DOCUMENT_MAX_CHUNKS", 300)


def layout_enabled() -> bool:
    """Whether tables and page columns are looked for in a PDF."""
    return (os.getenv("DOCUMENT_LAYOUT") or "1").strip().lower() in {"1", "true", "yes"}


def max_per_user() -> int:
    return _setting("DOCUMENT_MAX_PER_USER", 50)


def max_chunks_per_user() -> int:
    return _setting("DOCUMENT_MAX_CHUNKS_PER_USER", 2_000)


def max_total_chunks() -> int:
    return _setting("DOCUMENT_MAX_TOTAL_CHUNKS", 10_000)


def user_file_bytes() -> int:
    return _setting("DOCUMENT_FILES_USER_BYTES", 25_000_000)


def total_file_bytes() -> int:
    return _setting("DOCUMENT_FILES_TOTAL_BYTES", 100_000_000)


def embeds_per_day() -> int:
    return _setting("DOCUMENT_MAX_EMBEDS_PER_DAY", 700)


def user_embeds_per_day() -> int:
    return _setting("DOCUMENT_USER_EMBEDS_PER_DAY", 300)


def min_score() -> float:
    """The lowest vector similarity that counts as a match. Chosen with
    scripts/evaluate_documents.py for gemini-embedding-001: measure again for another model."""
    return float(os.getenv("DOCUMENT_MIN_SCORE") or 0.57)


def min_keyword() -> float:
    """The lowest keyword score (share of the question's words) that counts."""
    return float(os.getenv("DOCUMENT_MIN_KEYWORD") or 0.6)
