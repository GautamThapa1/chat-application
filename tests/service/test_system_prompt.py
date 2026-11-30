"""The system prompt is kept in a text file and loaded at startup."""

from pathlib import Path

import pytest

from backend.service import gemini_chat

PROMPT_FILE = Path(gemini_chat.__file__).parent / "prompts" / "system_prompt.txt"


def test_system_prompt_is_loaded_from_the_text_file():
    assert PROMPT_FILE.is_file()
    assert gemini_chat.SYSTEM_INSTRUCTION == PROMPT_FILE.read_text(encoding="utf-8").strip()
    assert gemini_chat.SYSTEM_INSTRUCTION


def test_a_missing_or_empty_prompt_file_stops_startup(tmp_path):
    with pytest.raises(RuntimeError, match="System prompt"):
        gemini_chat.load_system_prompt(tmp_path / "missing.txt")
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="System prompt"):
        gemini_chat.load_system_prompt(empty)
