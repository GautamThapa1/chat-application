# Add several tasks from one message: design

## Intent
A user who lists several tasks in one message gets them saved by one action, sees one
summary of what was added, and is told clearly what could not be saved. Long lists work.

## Today
`create_task` makes one task per call. More than 8 calls in a round raises
(`nodes.py`, `MAX_TOOL_CALLS_PER_ROUND`), so a long list fails the whole reply.

## Approaches
- **A. `create_tasks` list tool.** One call for the whole list. Summary worded by the model.
- **B. Raise the call limit.** Small, but loosens a limit for every tool and keeps a ceiling.
- **C. A plus a summary card** built from the tool result. **Chosen:** counts and failures
  are correct even if the model words the reply badly.

## Behaviour
- Up to 50 tasks per call. A longer list saves nothing and says so; it is not cut.
- Each task is checked alone. Valid ones are saved; invalid ones are listed with a reason.
- An identical entry (same title and deadline) is saved once and reported as a repeat.
- Resending the request creates no duplicates, including tasks first made by `create_task`.
- Regenerate changes nothing, as for other writes.
- One card per reply lists added tasks (with deadline and past-deadline warning), tasks not
  added (with reason) and repeats. Like the memory card, it is not saved: after a reload only
  the reply text remains.

## Calls made while planning
- Each task is its own transaction, so it can reuse `create_task`'s retry record. If the
  database fails part way, earlier tasks stay saved and the rest are reported as not added.
- No undo button on the card.

## Not doing
Bulk update, complete or delete; changing the 5-round and 8-call limits.
