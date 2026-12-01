"""Delete the old separate note and memory Qdrant collections.

    uv run python scripts/drop_legacy_item_collections.py        # list only
    uv run python scripts/drop_legacy_item_collections.py --yes  # delete them

Notes and memories now share one "items" collection. Run this only after the
service has re-embedded every item (item_embedding_jobs is empty). It reads
QDRANT_URL, QDRANT_API_KEY and the collection prefix settings from the
environment, and matches only names of the form "<old prefix>_<12 hex>", so
the items and conversation collections are never touched.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.service import note_vector_index  # noqa: E402


def legacy_collections(names: list[str]) -> list[str]:
    patterns = [
        re.compile(rf"^{re.escape(prefix)}_[0-9a-f]{{12}}$")
        for prefix in note_vector_index.legacy_item_prefixes()
    ]
    return sorted(name for name in names if any(p.match(name) for p in patterns))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--yes", action="store_true", help="delete the listed collections")
    args = parser.parse_args()

    client = note_vector_index._client_for_config()
    names = [c.name for c in client.get_collections().collections]
    old = legacy_collections(names)
    if not old:
        print("No old note or memory collections found.")
        return 0
    for name in old:
        print(name)
    if not args.yes:
        print(f"\n{len(old)} collection(s) would be deleted. Rerun with --yes to delete.")
        return 0
    for name in old:
        client.delete_collection(name)
        print(f"Deleted {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
