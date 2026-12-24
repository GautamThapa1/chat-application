# Small S3 Client Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Back up and restore the databases without loading boto3, which costs about 100 MB across the four services on a 512 MB host.

**Architecture:** A new library module, `backend/s3_store.py`, does the four operations `DatabaseBackup` uses, with the standard library only (`http.client`, `hashlib`, `hmac`, `ssl`). `DatabaseBackup` (snapshots, owner marker, intervals) does not change. boto3 stays installed for one release behind a setting, so going back needs no code deploy.

**Tech Stack:** Python 3.12 standard library, AWS Signature Version 4, Backblaze B2's S3-compatible API; botocore in tests as the reference signer.

**Spec:** this file, "Decisions" below. Evidence: the `memory` rows of 2026-12-24 in `evals/`.

## Why care is needed

Render Free has no disk: these backups are the **only lasting copy** of the live data. The worst outcomes, in order:

1. A failed restore that looks like "no backup yet": the service starts empty and overwrites the good backup within a minute.
2. A cut-off download taken as complete. Checked 2026-12-24: `HTTPResponse.read(n)` returned 300 of 1,000 bytes **with no error**. `_check_opens` reads only the start of a file, so it may not notice.
3. Uploads that fail quietly, so the next restart loses data.

## Decisions

| Topic | Decision |
|---|---|
| "No backup" | Only HTTP 404 **with** the code `NoSuchKey`. Any other answer, including 404 `NoSuchBucket` or a 404 with no code, raises, and the service does not start |
| Download | Bytes received must equal `Content-Length` (a missing length raises). If the object has `x-amz-meta-sha256`, the hash must match too. Backups made by boto3 have none: length only |
| Upload | One signed `PUT` streamed from the file, with `Content-Length`, `Content-MD5` (storage rejects damaged data), the signed SHA-256 and `x-amz-meta-sha256`. S3 replaces an object only when a PUT completes, so a broken upload leaves the old backup. No multipart (a PUT allows 5 GB) |
| Retries | 5 attempts in all, like today. Retry connection errors, timeouts, cut-off or damaged downloads, 429, 500, 502, 503, 504 and the codes `RequestTimeout`, `SlowDown`. Wait `random() * min(20, 2**n)` s, or `Retry-After` up to 20 s. Nothing else is retried |
| Timeouts | 10 s to connect, 60 s for each read or write, like today |
| Addressing | Path style: `https://<endpoint host>/<bucket>/<key>`. No endpoint: `s3.<region>.amazonaws.com` |
| Region | `BACKUP_S3_REGION`; if unset, the one in a `s3.<region>.backblazeb2.com` host; else `us-east-1` |
| TLS | `ssl.create_default_context()`, one per store. Checked: the image has 148 CAs and reaches B2 |
| Redirects | Not followed: raise |
| Errors | `S3Error("S3 PUT failed: 403 SignatureDoesNotMatch")`: method, status and code only |
| Going back | `BACKUP_S3_CLIENT=boto3` uses the old class. Default: the new one |

## Global Constraints

- Object names, encryption, the owner marker and every interval stay as they are: each version must read the other's backups.
- No new dependency. `import backend.s3_store` must not load `boto3`, `botocore`, `urllib3`, `requests` or `httpx`.
- Never read or print `.env`; never log a key, bucket, object name or signature.
- Live checks run only after the user agrees, write only under `s3-client-check/`, and never write or delete a live object.
- Tests first. Commit to `main`; **ask before pushing** (a push deploys).

## Review Focus

1. A connection that drops during restore: retried, then the start is refused. Never a short file. (Task 2)
2. Wrong bucket or expired key at start: refuses to start, never "starting fresh". (Task 1)
3. Storage down during a backup: the service keeps working and the next pass uploads. (Task 3)
4. A prefix or name with spaces or non-English letters: signed correctly. (Task 1)
5. A 100 MB backup file: memory stays flat. (Task 2)

---

### Task 1: Signed requests, small objects and errors

**Files:**
- Create: `backend/s3_store.py`
- Test: `tests/test_s3_store.py` (with a local `http.server` stand-in that records requests and can answer a scripted status, body, or dropped connection)
- Modify: `tests/test_layout.py` (allow `backend.s3_store` with no backend imports, and `backend.db_backup` to import it)

**Interfaces:**
- Produces:
  - `class S3Error(RuntimeError)` with `status: int | None`, `code: str`
  - `class S3Store(*, bucket: str, endpoint: str | None, key_id: str, secret: str, region: str | None, sleep: Callable[[float], None] = time.sleep)`
  - `get_bytes(key: str) -> bytes | None`, `put_bytes(key: str, data: bytes) -> None`
  - `sign(method, host, path, headers, payload_sha256, *, key_id, secret, region, now: datetime) -> dict[str, str]`

- [ ] **Step 1: Write the failing tests**
  - `test_the_signature_equals_botocores`: for GET and PUT, and the keys `app.db.enc`, `my prefix/records.db.enc`, `नेपाली/a+b.enc`, `sign(...)["Authorization"]` equals that of `botocore.auth.S3SigV4Auth` with the clock fixed by `time_machine`
  - `test_only_no_such_key_means_no_object`: 404 `NoSuchKey` gives `None`; 404 `NoSuchBucket`, 404 with an empty body, 403 `AccessDenied`, 301 and 400 each raise `S3Error`
  - `test_a_passing_fault_is_retried`: a dropped connection, 503 `SlowDown`, 500, 429, then 200 succeeds, with 4 waits, none over 20
  - `test_it_gives_up_after_five_attempts`: always 503: 5 requests, then `S3Error`
  - `test_a_refusal_is_not_retried`: 403: exactly 1 request
  - `test_errors_name_no_secret`: `str(error)` has none of the key id, secret, bucket or object name
  - `test_the_region`: the three cases of the Region row
  - `test_importing_it_loads_no_heavy_library`: in a subprocess, none of the five modules is in `sys.modules`
- [ ] **Step 2: Run** `DATABASE_KEY=test-key uv run pytest tests/test_s3_store.py -q -n 0`. Expected: `ModuleNotFoundError: backend.s3_store`
- [ ] **Step 3: Implement** the interface above. One new connection per attempt, always closed. Quote the path once with `quote(path, safe="/-_.~")` and use the same text to sign and send.
- [ ] **Step 4: Run** the same command and `uv run pytest tests/test_layout.py -q -n 0`. Expected: all pass
- [ ] **Step 5: Commit** `feat(backup): add a small S3 client`

### Task 2: Files, streamed and verified

**Files:** Modify `backend/s3_store.py`, `tests/test_s3_store.py`

**Interfaces:**
- Consumes: Task 1's request, retry and error code.
- Produces: `download_file(key: str, path: str) -> bool`, `upload_file(path: str, key: str) -> None`

- [ ] **Step 1: Write the failing tests**
  - `test_a_cut_off_download_is_never_accepted`: the server declares 1,000 bytes and sends 300: retried, then `S3Error`; with a good second answer the file holds all 1,000 (each attempt starts the file again from byte 0)
  - `test_a_download_without_a_length_is_refused`
  - `test_a_damaged_download_is_refused`: right length, wrong `x-amz-meta-sha256`: raises
  - `test_a_boto3_backup_without_the_hash_still_restores`
  - `test_a_missing_object_returns_false_and_leaves_no_file`
  - `test_an_upload_says_what_it_sends`: the server recomputes `Content-MD5`, `x-amz-content-sha256` and `x-amz-meta-sha256` from the body, and all match
  - `test_a_retried_upload_sends_the_whole_file_again`: dropped halfway, then complete and identical
  - `test_a_large_file_is_streamed`: 100 MB up and down in a subprocess: peak RSS grows by under 10 MB
- [ ] **Step 2: Run** the Task 1 command. Expected: the new tests fail with `AttributeError`
- [ ] **Step 3: Implement** both, reading 1 MB at a time; hash the file first, then `seek(0)` before every attempt
- [ ] **Step 4: Run** again. Expected: all pass
- [ ] **Step 5: Commit** `feat(backup): stream and verify backup files`

### Task 3: Use it, with a way back

**Files:**
- Modify: `backend/db_backup.py` (rename today's class to `Boto3Store`, unchanged; `from_env` chooses), `backend/chat/db_backup.py` (`S3Store` now comes from `backend.s3_store`), `backend/chat/test_db_backup.py` (the stub test moves to `Boto3Store`), `compose.yaml`, `render.yaml` (`BACKUP_S3_CLIENT`, value `""`), `README.md`, `CLAUDE.md`
- Test: `tests/test_backup_storage.py`

**Interfaces:**
- Consumes: `S3Store` from Tasks 1 and 2.
- Produces: `BACKUP_S3_CLIENT`: empty or `small` for the new client, `boto3` for the old one, anything else raises `RuntimeError` at start.

- [ ] **Step 1: Write the failing tests**, using the real `DatabaseBackup` against the stand-in server
  - `test_each_client_restores_the_others_backup`: both directions, with a real SQLCipher file and a row read back
  - `test_a_storage_fault_at_start_refuses_to_start`: 403, `NoSuchBucket` and a cut-off file each raise from `restore_and_claim`; no database file is left and **no PUT was sent**
  - `test_a_failed_backup_is_tried_again_on_the_next_pass`: an upload fails, `backup_now()` raises, and the next call returns `True`
  - `test_a_failed_upload_keeps_the_previous_backup`
  - `test_the_setting_chooses_the_client`: the four cases above
  - `test_the_default_never_loads_boto3`: a subprocess runs one backup; `boto3` is not in `sys.modules`
- [ ] **Step 2: Run** `DATABASE_KEY=test-key uv run pytest tests/test_backup_storage.py -q -n 0`. Expected: FAIL
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run** `DATABASE_KEY=test-key make test` and `make evals`, at the same time. Expected: all pass
- [ ] **Step 5: Commit** `feat(backup): back up without boto3`, whose body names the setting that goes back

### Task 4: Prove it on the real storage

**Files:** Create `scripts/check_backup_storage.py`; test `tests/test_check_backup_storage.py` (against the stand-in)

Two commands. Credentials come from the `BACKUP_S3_*` settings; output is names of checks, sizes and times only.

- `roundtrip`: under `s3-client-check/<random>/`, 0 B, 1 KB, 9 MB and 100 MB files, written by each client and read by the other, hashes compared; a missing key gives `None`; a wrong secret is refused and not taken as "missing". Deletes its own objects (with boto3) at the end, also after a failure.
- `read-live`: **reads only**. Downloads the live `app.db.enc`, `auth.db.enc`, `records.db.enc`, `rag.db.enc` and `rag-files.db.enc` with both clients to a private temporary folder, compares hashes and deletes them. An object that changed between the two reads (another ETag) is read again, up to 3 times.

- [ ] **Step 1: Write the failing tests**: `test_roundtrip_deletes_only_its_own_objects`, `test_read_live_sends_only_gets`, `test_a_difference_exits_with_1`
- [ ] **Step 2: Run** them. Expected: FAIL
- [ ] **Step 3: Implement** `main(argv: list[str]) -> int`
- [ ] **Step 4: Run** them. Expected: PASS
- [ ] **Step 5: Commit** `test(backup): add a check against the real storage`
- [ ] **Step 6: The user runs both commands** with the real settings (they are not in this repository). Expected: every check `ok`. Record it: `scripts/eval_ledger.py add --suite backup ...`

### Task 5: Memory, then release

- [ ] **Step 1: Measure** the image with Render's settings in one 512 MB container, as on 2026-12-24. Expected: idle near 312 MB (410 before). Record it with `--suite memory`
- [ ] **Step 2: Restart test** in that container: sign up, add a note, stop it (SIGTERM), start it with an empty disk and the same storage. Expected: the user and the note are there
- [ ] **Step 3: Safety copy.** The user copies the five live objects to another folder or bucket, and confirms in B2 that the bucket keeps old versions
- [ ] **Step 4: Ask, then push.** Render keeps the old version running until `/api/health` answers, so a failed restore keeps the old one
- [ ] **Step 5: Check live**: the log says each database was restored, with its size; sign in and see old chats; within two minutes of a new message, "Database backed up."; no "backup failed" for a day
- [ ] **Step 6: Restart once** from Render's dashboard and check that the new message is still there

**Going back:** set `BACKUP_S3_CLIENT=boto3` in Render (it restarts by itself). Both clients read the same backups. If a backup itself is bad, restore an older version in B2 while the service is suspended.

### Task 6: Remove boto3 (after a week without a failed backup)

- [ ] **Step 1:** Delete `Boto3Store` and `BACKUP_S3_CLIENT`; move `boto3` to the `dev` group (tests and the check use it); `uv lock`
- [ ] **Step 2:** Run all tests, build the image, check that `import boto3` fails in it
- [ ] **Step 3: Commit** `chore(backup): drop boto3 from the image`
