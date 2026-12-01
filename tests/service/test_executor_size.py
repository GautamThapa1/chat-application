import inspect

from backend.service import chat_service, main


def test_db_executor_exceeds_stream_slots():
    default = inspect.signature(chat_service.create_server).parameters["max_concurrent_streams"].default
    assert main.DB_EXECUTOR_THREADS >= default + 24
