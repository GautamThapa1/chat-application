"""RecordsService over gRPC."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile

import grpc
import sqlcipher3

from backend import sqlcipher
from backend.generated import records_pb2, records_pb2_grpc
from datetime import date

from backend.internal_auth import InternalInterceptor, current_timezone, current_user_id
from backend.records import (
    books, items, journal, news, normalize, store, tasks, trackers, turn_creates, types,
)

CHUNK_BYTES = 1024 * 1024
MAX_MESSAGE_BYTES = 8 * 1024 * 1024
TOKEN_ONLY_METHODS = frozenset({"/records.RecordsService/Snapshot",
                                "/records.RecordsService/JournalVectorsNeeded",
                                "/records.RecordsService/ClaimEmbeddingJobs",
                                "/records.RecordsService/FailEmbedding",
                                "/records.RecordsService/ClaimDueReminders",
                                "/records.RecordsService/AckReminder",
                                "/records.RecordsService/UpsertNewsArticles",
                                "/records.RecordsService/NewsVectorsNeeded",
                                "/records.RecordsService/UpsertNewsVector",
                                "/records.RecordsService/ClaimNewsRun",
                                "/records.RecordsService/PurgeNews"})


def _snapshot_bytes() -> bytes:
    """A consistent, still-encrypted copy of the live database."""
    descriptor, path = tempfile.mkstemp(suffix=".db", dir=os.path.dirname(
        os.path.abspath(store.DB_PATH)))
    os.close(descriptor)
    os.unlink(path)
    try:
        source = store.get_connection()
        try:
            target = sqlcipher3.connect(path)
            try:
                sqlcipher.apply_key(target, sqlcipher.database_key())
                source.backup(target)
            finally:
                target.close()
        finally:
            source.close()
        with open(path, "rb") as file:
            return file.read()
    finally:
        if os.path.exists(path):
            os.unlink(path)


async def _call(context, work, *args, **kwargs):
    """Run a store function in a thread; map its errors to gRPC codes."""
    try:
        return await asyncio.to_thread(work, *args, **kwargs)
    except items.IdempotencyConflict as exc:
        await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
    except items.IdempotencyInProgress as exc:
        await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
    except store.InvalidInput as exc:
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
    except store.StaleVersion as exc:
        await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
    except store.NotFound as exc:
        await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
    except books.TurnedOff as exc:
        await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
    except ValueError:
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid request.")


def _day(text: str) -> date | None:
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise store.InvalidInput("The date must be YYYY-MM-DD.") from None


def _journal_fields(fields) -> dict:
    return {"title": fields.title, "content": fields.content, "event_date": fields.event_date,
            "category": fields.category, "tags": list(fields.tags)}


def _journal_entry(entry: dict) -> records_pb2.JournalEntry:
    return records_pb2.JournalEntry(
        id=entry["id"], version=entry["version"],
        conversation_id=entry["conversation_id"] or 0, created_at=entry["created_at"],
        fields=records_pb2.JournalFields(**{name: entry[name] for name in journal.EDITABLE}))


def _tracker_fields(fields) -> dict:
    return {"category": fields.category, "event_date": fields.event_date, "note": fields.note,
            "amounts": [{"unit": a.unit, "amount_x100": a.amount_x100} for a in fields.amounts]}


def _amounts(by_unit: dict) -> list:
    return [records_pb2.TrackerAmount(unit=unit, amount_x100=x100) for unit, x100 in by_unit.items()]


def _tracker_record(record: dict) -> records_pb2.TrackerRecord:
    return records_pb2.TrackerRecord(
        record_id=record["record_id"], version=record["version"],
        conversation_id=record["conversation_id"] or 0, source_hash=record["source_hash"],
        created_at=record["created_at"],
        fields=records_pb2.TrackerFields(
            category=record["category"], event_date=record["event_date"], note=record["note"],
            amounts=[records_pb2.TrackerAmount(**a) for a in record["amounts"]]))


def _records(found, total=None) -> records_pb2.TrackerRecords:
    return records_pb2.TrackerRecords(
        records=[_tracker_record(r) for r in found],
        total=len(found) if total is None else total)


def _book(book: dict) -> records_pb2.Book:
    return records_pb2.Book(
        id=book["id"], conversation_id=book["conversation_id"] or 0,
        created_at=book["created_at"], fields=records_pb2.BookFields(
            title=book["title"], author=book["author"], finished_on=book["finished_on"],
            rating=book["rating"]),
        # Retry answers stored before books had a version lack it (kept 7 days).
        version=book.get("version") or books.version_of(book))


class RecordsServicer(records_pb2_grpc.RecordsServiceServicer):
    async def ListRecordTypes(self, request, context):
        return records_pb2.RecordTypes(
            types=[records_pb2.RecordType(
                name=t["name"], prompt_section=t["prompt_section"],
                tool_declarations_json=json.dumps(t["tool_declarations"]))
                for t in types.describe()])

    async def Normalize(self, request, context):
        def work():
            try:
                fields = json.loads(request.fields_json or "{}")
            except ValueError:
                raise store.InvalidInput("The fields must be JSON.") from None
            return normalize.normalize(request.type, request.action, fields,
                                       request.source_text, current_timezone())
        return records_pb2.NormalizeResponse(fields_json=json.dumps(await _call(context, work)))

    # ---- Books --------------------------------------------------------------
    async def CreateBook(self, request, context):
        f = request.fields
        book = await _call(context, books.create, current_user_id(),
                           {"title": f.title, "author": f.author,
                            "finished_on": f.finished_on, "rating": f.rating},
                           request.key, request.conversation_id or None, current_timezone(),
                           source_hash=request.source_hash)
        return _book(book)

    async def ListBooks(self, request, context):
        def work():
            return books.list_books(current_user_id(), _day(request.start), _day(request.end),
                                    request.limit or books.MAX_LISTED, request.offset)
        found, total = await _call(context, work)
        return records_pb2.Books(books=[_book(b) for b in found], total=total)

    async def DeleteBook(self, request, context):
        await _call(context, books.delete, current_user_id(), request.id, request.version,
                    request.key)
        return records_pb2.Deleted(count=1)

    async def GetBook(self, request, context):
        return _book(await _call(context, books.get, current_user_id(), request.id))

    async def UpdateBook(self, request, context):
        f = request.fields
        book = await _call(context, books.update, current_user_id(), request.id,
                           {"title": f.title, "author": f.author,
                            "finished_on": f.finished_on, "rating": f.rating},
                           request.version, request.key, current_timezone())
        return _book(book)

    # ---- Journal ----------------------------------------------------------
    async def CreateJournalEntry(self, request, context):
        entry = await _call(context, journal.create, current_user_id(),
                            _journal_fields(request.fields), request.key,
                            request.conversation_id or None, current_timezone(),
                            source_hash=request.source_hash)
        return _journal_entry(entry)

    async def SavedFromMessage(self, request, context):
        def work():
            find = {"journal": journal.saved_from, "book": books.saved_from}.get(request.type)
            if find is None:
                raise store.InvalidInput("The type must be journal or book.")
            return find(current_user_id(), request.conversation_id, request.source_hash)
        return records_pb2.SavedIds(ids=await _call(context, work))

    async def GetJournalEntries(self, request, context):
        entries = await _call(context, journal.get_entries, current_user_id(), list(request.ids))
        return records_pb2.JournalEntries(
            entries=[_journal_entry(e) for e in entries], total=len(entries))

    async def SearchJournal(self, request, context):
        def work():
            return journal.search_ids(
                current_user, _day(request.start), _day(request.end), request.category,
                request.topic, list(request.topic_vector) or None, request.model)
        current_user = current_user_id()
        return records_pb2.EntryIds(ids=await _call(context, work))

    async def ListJournalEntries(self, request, context):
        entries, total = await _call(context, journal.list_page, current_user_id(),
                                     request.limit or 20, request.offset)
        return records_pb2.JournalEntries(
            entries=[_journal_entry(e) for e in entries], total=total)

    async def UpdateJournalEntry(self, request, context):
        entry = await _call(context, journal.update, current_user_id(), request.id,
                            _journal_fields(request.fields), request.version, request.key,
                            current_timezone())
        return _journal_entry(entry)

    async def DeleteJournalEntry(self, request, context):
        await _call(context, journal.delete, current_user_id(), request.id, request.version,
                    request.key)
        return records_pb2.Deleted(count=1)

    async def ClearJournal(self, request, context):
        done = await _call(context, journal.clear, current_user_id(), request.key)
        return records_pb2.Deleted(count=done["deleted_count"])

    async def UpsertJournalVector(self, request, context):
        stored = await _call(context, journal.upsert_vector, current_user_id(),
                             request.entry_id, request.content_hash, request.model,
                             list(request.vector))
        return records_pb2.Stored(stored=stored)

    async def JournalVectorsNeeded(self, request, context):
        jobs = await _call(context, journal.vectors_needed, request.model,
                           min(max(request.limit or 20, 1), 100))
        return records_pb2.VectorJobs(jobs=[records_pb2.VectorJob(**job) for job in jobs])

    # ---- News: shared public articles (no user_id on purpose) -----------------
    async def UpsertNewsArticles(self, request, context):
        articles = [{"source": a.source, "url": a.url, "title": a.title, "text": a.text,
                     "published_at": a.published_at} for a in request.articles]
        return records_pb2.Stored(
            stored=await _call(context, news.upsert_articles, articles) > 0)

    async def NewsVectorsNeeded(self, request, context):
        jobs = await _call(context, news.vectors_needed, request.model,
                           min(max(request.limit or 20, 1), 100))
        return records_pb2.NewsVectorJobs(
            jobs=[records_pb2.NewsVectorJob(**job) for job in jobs])

    async def UpsertNewsVector(self, request, context):
        stored = await _call(context, news.upsert_vector, request.article_id,
                             request.content_hash, request.model, list(request.vector),
                             request.chunk_no)
        return records_pb2.Stored(stored=stored)

    async def SearchNews(self, request, context):
        found = await _call(context, news.search_articles, request.query,
                            list(request.vector), request.model, request.limit, request.days,
                            request.latest)
        return records_pb2.NewsResults(results=[records_pb2.NewsResult(**r) for r in found])

    async def ClaimNewsRun(self, request, context):
        return records_pb2.Stored(stored=await _call(context, news.claim_run, request.day))

    async def ListNews(self, request, context):
        listed = await _call(context, news.list_articles, request.limit, request.offset,
                             request.source)
        return records_pb2.NewsList(
            articles=[records_pb2.NewsArticleOut(**a) for a in listed["articles"]],
            total=listed["total"], indexed=listed["indexed"],
            sources=[records_pb2.NewsSourceCount(**s) for s in listed["sources"]],
            last_run_day=listed["last_run_day"])

    async def PurgeNews(self, request, context):
        return records_pb2.Deleted(
            count=await _call(context, news.purge, request.older_than_days))

    # ---- Notes and memories (plan 2b) ----------------------------------------
    async def SaveItem(self, request, context):
        item = await _call(context, items.save, request.kind, current_user_id(),
                           request.title, request.content, request.key)
        return records_pb2.ItemJson(item_json=json.dumps(item))

    async def UpdateItem(self, request, context):
        expected = None
        if request.expected_json:
            try:
                expected = json.loads(request.expected_json)
            except ValueError:
                expected = []
            if not isinstance(expected, dict):
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid request.")
        item = await _call(context, items.update, request.kind, current_user_id(), request.id,
                           request.title, request.content, request.key, expected)
        return records_pb2.ItemJson(item_json=json.dumps(item))

    async def DeleteItem(self, request, context):
        done = await _call(context, items.delete, request.kind, current_user_id(), request.id,
                           request.key)
        return records_pb2.DeleteItemResponse(success=done["success"])

    async def ClearItems(self, request, context):
        done = await _call(context, items.clear, request.kind, current_user_id(), request.key)
        return records_pb2.Deleted(count=done["deleted_count"])

    async def GetItem(self, request, context):
        item = await _call(context, items.get, request.kind, current_user_id(), request.id)
        if item is None:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Not found.")
        return records_pb2.ItemJson(item_json=json.dumps(item))

    async def ListItems(self, request, context):
        rows, total = await _call(context, items.list_page, request.kind, current_user_id(),
                                  request.limit or 20, request.offset)
        return records_pb2.ItemPage(items_json=json.dumps(rows), total_count=total)

    async def SearchItems(self, request, context):
        rows = await _call(context, items.search, request.kind, current_user_id(),
                           request.keyword, list(request.query_vector), request.model,
                           request.limit or 20)
        return records_pb2.ItemPage(items_json=json.dumps(rows), total_count=len(rows))

    async def ClaimEmbeddingJobs(self, request, context):
        jobs = await _call(context, items.claim_jobs, request.limit, request.lease_owner)
        return records_pb2.EmbeddingJobs(jobs=[records_pb2.EmbeddingJob(
            item_id=j["id"], user_id=j["user_id"], kind=j["kind"], title=j["title"],
            content=j["content"]) for j in jobs])

    async def StoreEmbedding(self, request, context):
        stored = await _call(context, items.store_embedding, request.kind, current_user_id(),
                             request.item_id, list(request.vector), request.model,
                             request.content_hash)
        return records_pb2.Stored(stored=stored)

    async def FailEmbedding(self, request, context):
        await _call(context, items.record_failure, request.item_id, request.error)
        return records_pb2.Empty()

    # ---- Tasks, reminders, push subscriptions (plan 2b) -----------------------
    async def CreateTask(self, request, context):
        task = await _call(context, tasks.create, current_user_id(), request.title,
                           request.due_at_local, current_timezone(), request.key)
        return records_pb2.TaskJson(task_json=json.dumps(task))

    async def UpdateTask(self, request, context):
        expected = None
        if request.expected_json:
            try:
                expected = json.loads(request.expected_json)
            except ValueError:
                expected = []
            if not isinstance(expected, dict):
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid request.")
        if request.deadline_only:
            task = await _call(context, tasks.update, current_user_id(), request.id,
                               request.title or None,
                               None if request.keep_deadline else request.due_at_local,
                               current_timezone(), request.key)
        else:
            task = await _call(context, tasks.edit, current_user_id(), request.id,
                               request.title or None,
                               None if request.keep_deadline else request.due_at_local,
                               current_timezone(), request.key, expected)
        return records_pb2.TaskJson(task_json=json.dumps(task))

    async def CompleteTask(self, request, context):
        done = await _call(context, tasks.complete, current_user_id(), request.id, request.key)
        return records_pb2.TaskDone(success=done["success"])

    async def ReopenTask(self, request, context):
        done = await _call(context, tasks.reopen, current_user_id(), request.id, request.key)
        return records_pb2.TaskDone(success=done["success"])

    async def DeleteTask(self, request, context):
        done = await _call(context, tasks.delete, current_user_id(), request.id, request.key)
        return records_pb2.TaskDone(success=done["success"])

    async def ClearTasks(self, request, context):
        done = await _call(context, tasks.clear, current_user_id(), request.key)
        return records_pb2.Deleted(count=done["deleted_count"])

    async def GetTask(self, request, context):
        task = await _call(context, tasks.get, current_user_id(), request.id)
        if task is None:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Task not found.")
        return records_pb2.TaskJson(task_json=json.dumps(task))

    async def ListTasks(self, request, context):
        found = await _call(context, tasks.list_all, current_user_id())
        return records_pb2.TaskList(tasks_json=json.dumps(found))

    async def SavePushSubscription(self, request, context):
        await _call(context, tasks.save_push_subscription, current_user_id(),
                    request.endpoint, request.p256dh, request.auth)
        return records_pb2.Empty()

    async def DeletePushSubscription(self, request, context):
        await _call(context, tasks.delete_push_subscription, current_user_id(),
                    request.endpoint)
        return records_pb2.Empty()

    async def ClaimDueReminders(self, request, context):
        if not 1 <= request.limit <= 100 or not request.lease_owner:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid request.")

        def claim():
            found = []
            for job in tasks.claim_due_task_reminders(request.limit,
                                                      lease_owner=request.lease_owner):
                found.append(records_pb2.DueReminder(
                    task_id=job["task_id"], user_id=job["user_id"], title=job["title"],
                    due_at_utc=job["due_at_utc"], timezone=job["timezone"] or "UTC",
                    sendable=tasks.task_reminder_is_sendable(job["task_id"],
                                                             request.lease_owner),
                    subscriptions=[records_pb2.PushSubscription(**sub) for sub in
                                   tasks.get_push_subscriptions(job["user_id"])]))
            return found

        return records_pb2.DueReminders(reminders=await _call(context, claim))

    async def AckReminder(self, request, context):
        def ack():
            # Only the task owner's subscriptions, whatever user_id the caller sent.
            owner = tasks.task_owner(request.task_id)
            for endpoint in request.gone_endpoints if owner is not None else ():
                tasks.delete_push_subscription_by_endpoint(owner, endpoint)
            if request.sent:
                tasks.mark_task_reminder_sent(request.task_id, request.lease_owner)
            else:
                tasks.record_task_reminder_failure(
                    request.task_id, request.lease_owner, request.error[:500] or "Not sent.")

        await _call(context, ack)
        return records_pb2.Empty()

    # ---- Turn creates and lasting cards (plan 2b) ----------------------------
    async def TurnCreate(self, request, context):
        try:
            fields = json.loads(request.fields_json or "{}")
        except ValueError:
            fields = None
        done = await _call(context, turn_creates.turn_create, current_user_id(), request.kind,
                           request.key, fields,
                           [[c.operation, c.id] for c in request.claimed], current_timezone())
        return records_pb2.TurnCreateResponse(
            outcome=done["outcome"], item_json=json.dumps(done["item"]), used_key=done["used"],
            claimed=[records_pb2.ClaimedItem(operation=op, id=i) for op, i in done["claimed"]])

    async def StoreReplyChanges(self, request, context):
        try:
            cards = json.loads(request.cards_json or "[]")
        except ValueError:
            cards = None
        await _call(context, turn_creates.store_reply_changes, current_user_id(),
                    request.conversation_id, request.message_id, cards, request.key)
        return records_pb2.Empty()

    async def ListReplyChanges(self, request, context):
        cards = await _call(context, turn_creates.list_reply_changes, current_user_id(),
                            request.conversation_id)
        return records_pb2.ReplyChanges(cards_json=json.dumps(cards))

    async def MoveReplyChanges(self, request, context):
        await _call(context, turn_creates.move_reply_changes, current_user_id(),
                    request.conversation_id, list(request.from_message_ids),
                    request.to_message_id)
        return records_pb2.Empty()

    async def DropReplyChanges(self, request, context):
        await _call(context, turn_creates.drop_conversation_changes, current_user_id(),
                    request.conversation_id, None if request.all else list(request.message_ids))
        return records_pb2.Empty()

    # ---- Trackers ---------------------------------------------------------
    async def GetTrackerRecord(self, request, context):
        record = await _call(context, trackers.get, current_user_id(), request.record_id)
        return _records([record] if record else [])

    async def CreateTrackerRecord(self, request, context):
        record = await _call(context, trackers.create, current_user_id(),
                             _tracker_fields(request.fields), request.key,
                             request.conversation_id or None, request.source_hash,
                             current_timezone())
        return _tracker_record(record)

    async def ListTrackerRecords(self, request, context):
        user_id = current_user_id()

        def work():
            return trackers.list_records(
                user_id, _day(request.start), _day(request.end), request.category,
                request.limit or trackers.MAX_LISTED, request.offset)
        found, total = await _call(context, work)
        return _records(found, total)

    async def RecentTrackerRecords(self, request, context):
        found = await _call(context, trackers.recent, current_user_id(),
                            request.conversation_id, request.source_hash, request.since)
        return _records(found)

    async def NewestTrackerRecord(self, request, context):
        record = await _call(context, trackers.newest, current_user_id(),
                             request.conversation_id)
        return _records([record] if record else [])

    async def TrackerTotals(self, request, context):
        user_id = current_user_id()

        def work():
            return trackers.totals(user_id, _day(request.start), _day(request.end),
                                   request.category, request.unit)
        found = await _call(context, work)
        return records_pb2.TrackerTotalsResponse(
            by_unit=_amounts(found["by_unit"]), count=found["count"],
            by_category=[records_pb2.CategoryTotal(
                category=name, count=item["count"], by_unit=_amounts(item["by_unit"]))
                for name, item in found["by_category"].items()],
            records=[_tracker_record(r) for r in found["records"]])

    async def UpdateTrackerRecord(self, request, context):
        record = await _call(context, trackers.update, current_user_id(), request.record_id,
                             _tracker_fields(request.fields), request.version, request.key,
                             current_timezone())
        return _tracker_record(record)

    async def DeleteTrackerRecord(self, request, context):
        await _call(context, trackers.delete, current_user_id(), request.id, request.version,
                    request.key)
        return records_pb2.Deleted(count=1)

    async def ClearTrackerRecords(self, request, context):
        done = await _call(context, trackers.clear, current_user_id(), request.category,
                           request.key)
        return records_pb2.Deleted(count=done["deleted_count"], category=done["category"])

    async def Snapshot(self, request, context):
        data = await asyncio.to_thread(_snapshot_bytes)
        for start in range(0, len(data), CHUNK_BYTES):
            yield records_pb2.SnapshotChunk(data=data[start:start + CHUNK_BYTES])


def create_server(port: int = 50052, host: str = "127.0.0.1") -> grpc.aio.Server:
    server = grpc.aio.server(
        interceptors=[InternalInterceptor(token_only_methods=TOKEN_ONLY_METHODS)],
        options=[("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
                 ("grpc.max_send_message_length", MAX_MESSAGE_BYTES)],
    )
    records_pb2_grpc.add_RecordsServiceServicer_to_server(RecordsServicer(), server)
    server.add_insecure_port(f"{host}:{port}")
    return server
