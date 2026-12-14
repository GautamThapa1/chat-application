"""Copy journal entries and tracker records from the chat database into the
records database, once, keeping their ids (backend/records/legacy_import.py;
the records service also does this on start when RECORDS_IMPORT_FROM is set).

    DB_PATH=... RECORDS_DB_PATH=... DATABASE_KEY=... \
        uv run python scripts/migrate_records.py [--if-needed]

A second run is refused (exit 1), or with --if-needed does nothing (exit 0).
Prints counts only, never content.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.records.legacy_import import AlreadyDone, migrate  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--if-needed", action="store_true",
                        help="exit 0 without changes if it already ran")
    args = parser.parse_args(argv)
    chat_path = os.getenv("DB_PATH", "app.db")
    records_path = os.getenv("RECORDS_DB_PATH", "records.db")
    if not os.path.exists(chat_path):
        print("No chat database: nothing to copy.")
        return 0
    try:
        counts = migrate(chat_path, records_path)
    except AlreadyDone:
        print("Records were already copied from chat.")
        return 0 if args.if_needed else 1
    print("Copied " + ", ".join(f"{name}={count}" for name, count in counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
