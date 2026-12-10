"""What an Undo expects its item to hold now (its card's `undo.after`).

The PUT routes of notes, memories and tasks take it as `expected`: the
service then refuses the write (409) if the item changed since, so an Undo
never writes old values over a later change. A sidebar edit sends none, and
the last write wins. The values are compared exactly as stored, so they are
not trimmed here.
"""

from pydantic import BaseModel, Field

from backend.generated import chat_pb2


class ExpectedText(BaseModel):
    title: str = Field(max_length=1000)
    content: str = Field(max_length=20000)


class ExpectedTask(BaseModel):
    title: str = Field(max_length=1000)
    due_at_utc: str | None = Field(default=None, max_length=100)
    legacy_due_date: str | None = Field(default=None, max_length=100)


def text_expected(expected: ExpectedText | None) -> chat_pb2.UndoExpected | None:
    if expected is None:
        return None
    return chat_pb2.UndoExpected(title=expected.title, content=expected.content)


def task_expected(expected: ExpectedTask | None) -> chat_pb2.UndoExpected | None:
    if expected is None:
        return None
    return chat_pb2.UndoExpected(
        title=expected.title,
        due_at_utc=expected.due_at_utc or "",
        legacy_due_date=expected.legacy_due_date or "",
    )
