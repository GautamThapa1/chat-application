from backend.chat import main
from backend.orchestrator import turns


def test_db_executor_exceeds_the_turns_that_call_it():
    # Every running turn's data calls run in chat's database threads.
    assert main.DB_EXECUTOR_THREADS >= turns.MAX_CONCURRENT_TURNS + 24
