"""Central registry for every model-callable tool in this project."""

from __future__ import annotations

from backend.llm.schemas import DECLARATIONS_BY_NAME
from backend.llm.tools.books import BOOK_TOOL_NAMES
from backend.llm.tools.documents import DOCUMENT_TOOL_NAMES
from backend.llm.tools.journal import JOURNAL_TOOL_NAMES
from backend.llm.tools.memories import MEMORY_TOOL_NAMES
from backend.llm.tools.news import NEWS_TOOL_NAMES
from backend.llm.tools.notes import NOTE_TOOL_NAMES
from backend.llm.tools.tasks import TASK_TOOL_NAMES
from backend.llm.tools.trackers import TRACKER_TOOL_NAMES
from backend.llm.tools.wrappers import make_dispatch_tool

ALL_TOOL_NAMES = (
    NOTE_TOOL_NAMES + MEMORY_TOOL_NAMES + TASK_TOOL_NAMES + JOURNAL_TOOL_NAMES
    + TRACKER_TOOL_NAMES + BOOK_TOOL_NAMES + NEWS_TOOL_NAMES + DOCUMENT_TOOL_NAMES
)


def build_tools(names=None):
    """Build the LangGraph tool list from the canonical Gemini declarations.

    `names` limits it to one agent's tool set; by default every tool.
    """
    if len(ALL_TOOL_NAMES) != len(set(ALL_TOOL_NAMES)):
        raise RuntimeError("Duplicate tool name in the Gemini tool registry.")

    declared = set(DECLARATIONS_BY_NAME)
    registered = set(ALL_TOOL_NAMES)
    if declared != registered:
        missing = sorted(declared - registered)
        unknown = sorted(registered - declared)
        raise RuntimeError(
            f"Gemini tool registry mismatch; missing={missing}, unknown={unknown}."
        )

    selected = ALL_TOOL_NAMES if names is None else tuple(names)
    unknown = sorted(set(selected) - registered)
    if unknown:
        raise RuntimeError(f"Unknown tool names: {unknown}.")
    return [make_dispatch_tool(name) for name in selected]


def declarations_for(names):
    """The Gemini FunctionDeclarations for one agent's tool set, in order."""
    return [DECLARATIONS_BY_NAME[name] for name in names]


__all__ = ["ALL_TOOL_NAMES", "build_tools", "declarations_for"]
