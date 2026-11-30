"""Print the saved agent graph state of one conversation (AGENT_CHECKPOINTS=1).

    DATABASE_KEY=... uv run python scripts/show_conversation_state.py <user_id> <conversation_id>

Read-only. Shows the latest turn's route, agent and messages, including tool
calls and results, which the chat history itself does not keep.
"""

import sys

from backend.service.checkpoint_store import SqlCipherSaver, thread_id_for


def main(user_id: int, conversation_id: int) -> None:
    saved = SqlCipherSaver().get_tuple(
        {"configurable": {"thread_id": thread_id_for(user_id, conversation_id),
                          "checkpoint_ns": ""}})
    if saved is None:
        print("No saved state for this conversation.")
        return
    values = saved.checkpoint["channel_values"]
    print(f"checkpoint {saved.config['configurable']['checkpoint_id']}  "
          f"step {saved.metadata.get('step')}")
    print(f"request {values.get('request_id', '')}  agent {values.get('active_agent') or '-'}  "
          f"hand-off {values.get('handoff_note') or '-'!r}")
    for message in values.get("messages", []):
        calls = getattr(message, "tool_calls", None)
        detail = calls if calls else str(message.content)[:200]
        print(f"  {type(message).__name__:12} {detail}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(int(sys.argv[1]), int(sys.argv[2]))
