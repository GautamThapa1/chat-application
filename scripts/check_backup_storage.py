"""Check the small S3 client against the real backup storage, beside boto3.

    uv run python scripts/check_backup_storage.py roundtrip   # writes only under s3-client-check/
    uv run python scripts/check_backup_storage.py read-live   # reads the live backups, changes nothing

Needs the BACKUP_S3_* settings the services use. Prints names, sizes and times,
never a setting. Exits with 1 if anything is not as it should be."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.db_backup import Boto3Store  # noqa: E402
from backend.s3_store import S3Error, S3Store  # noqa: E402

LIVE = ("app.db.enc", "auth.db.enc", "records.db.enc", "rag.db.enc", "rag-files.db.enc")
SIZES = {"empty": 0, "1 KB": 1000, "9 MB": 9_000_000, "100 MB": 100_000_000}
FOLDER = "s3-client-check"
TRIES = 3  # a live backup may be replaced between two reads


def _settings() -> dict:
    found = {name: os.getenv(f"BACKUP_S3_{name.upper()}")
             for name in ("bucket", "endpoint", "key_id", "secret", "region")}
    missing = [name for name in ("bucket", "key_id", "secret") if not found[name]]
    if missing:
        raise SystemExit("Set " + ", ".join(f"BACKUP_S3_{name.upper()}" for name in missing) + ".")
    return found


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _say(ok: bool, what: str, started: float | None = None) -> bool:
    took = f" ({time.monotonic() - started:.1f} s)" if started else ""
    print(f"{'ok       ' if ok else 'DIFFERENT'} {what}{took}", flush=True)
    return ok


def refuses_a_wrong_secret() -> bool:
    """The dangerous answer would be "no such object": a service would then
    start empty."""
    store = S3Store(**_settings() | {"secret": "not-the-secret"})
    try:
        store.get_bytes(f"{FOLDER}/none")
    except S3Error as error:
        return error.status in (401, 403)
    return False


def _delete(boto: Boto3Store, prefix: str, written: list[str]) -> bool:
    """Every version of this run's own objects: B2 keeps old ones, and bills
    them, when an object is deleted by name."""
    client, left = boto._client, 0
    try:
        pages = client.get_paginator("list_object_versions").paginate(
            Bucket=boto._bucket, Prefix=prefix)
        found = [(item["Key"], {"VersionId": item["VersionId"]}) for page in pages
                 for item in page.get("Versions", []) + page.get("DeleteMarkers", [])]
    except Exception:  # the key may not list: by name, then
        found = []
    for key, version in found or [(key, {}) for key in dict.fromkeys(written)]:
        assert key.startswith(prefix)
        try:
            client.delete_object(Bucket=boto._bucket, Key=key, **version)
        except Exception:
            left += 1
    if left:
        return _say(False, f"could not delete {left} test objects: delete {prefix} by hand")
    note = "" if found or not written else " by name: older versions may remain in " + prefix
    return _say(True, f"the test objects are deleted{note}")


def roundtrip(folder: Path) -> bool:
    small, boto = S3Store(**_settings()), Boto3Store(**_settings())
    base = f"{FOLDER}/{uuid.uuid4().hex}"
    written, results = [], []
    try:
        for label, size in SIZES.items():
            source = folder / "source"
            source.write_bytes(os.urandom(size))
            for writer, reader, way in ((small, boto, "small client to boto3"),
                                        (boto, small, "boto3 to small client"),
                                        (small, small, "small client to itself")):
                key, back = f"{base}/{len(written)}", folder / "back"
                started = time.monotonic()
                written.append(key)
                writer.upload_file(str(source), key)
                found = reader.download_file(key, str(back))
                results.append(_say(found and digest(back) == digest(source),
                                    f"{label}, {way}", started))
        # A backup is replaced by the next one under the same name.
        small.put_bytes(written[0], b"newer")
        results.append(_say(small.get_bytes(written[0]) == b"newer", "an object is replaced"))
        results.append(_say(small.get_bytes(f"{base}/none") is None, "a missing object is missing"))
        results.append(_say(refuses_a_wrong_secret(), "a wrong secret is refused"))
    except Exception as exc:  # its message may name the bucket or the endpoint
        results.append(_say(False, f"stopped: {exc if isinstance(exc, S3Error) else type(exc).__name__}"))
    finally:
        results.append(_delete(boto, f"{base}/", written))
    return all(results)


def read_live(folder: Path) -> bool:
    small, boto = S3Store(**_settings()), Boto3Store(**_settings())
    prefix, results = os.getenv("BACKUP_S3_PREFIX", ""), []
    for name in LIVE:
        started = time.monotonic()
        for _ in range(TRIES):
            ours, theirs = folder / "ours", folder / "theirs"
            found = [store.download_file(prefix + name, str(path))
                     for store, path in ((small, ours), (boto, theirs))]
            same = found == [True, True] and digest(ours) == digest(theirs)
            if same or found == [False, False]:
                break
        if found == [False, False]:
            print(f"--        {name}: not in the storage")
            continue
        results.append(_say(same, f"{name}: both clients read the same "
                                  f"{ours.stat().st_size if found[0] else 0:,} bytes", started))
    if not results:
        print("No live backup found: is this the right bucket and prefix?")
    return bool(results) and all(results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("check", choices=("roundtrip", "read-live"))
    args = parser.parse_args(argv)
    load_dotenv(ROOT / ".env")
    # Private to this user, and deleted at the end; the backups stay encrypted.
    with tempfile.TemporaryDirectory() as folder:
        ok = (roundtrip if args.check == "roundtrip" else read_live)(Path(folder))
    print("Everything is as it should be." if ok else "Something is wrong: do not switch.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
