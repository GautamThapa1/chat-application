# Trackers with numbers: design

## Intent

Let users log measurable things in chat ("Spent 450 on lunch", "Ran 5 km in 28 min") as
structured records, and answer questions like "how much did I spend on food this week?" with
totals computed by code from saved records, never by the model.

## Requirements (from the request)

1. A record has an amount, unit, category and date.
2. Totals are summed from saved records by code, not worked out by the AI.
3. If a detail is missing (e.g. "spent 450" with no category), ask one short question. Never guess.
4. Before saving, show exactly what will be saved. Never fill in values the user did not say.
5. "Ran 5 km and spent 300 on coffee" saves two separate records.
6. "Sorry, it was 350" fixes the record instead of adding a second one.
7. Sending the same message twice saves nothing new.

## Decisions (made for the plan; each can be changed before building)

| # | Question | Decision | Why |
|---|---|---|---|
| D1 | Units | Fixed canonical units `money`, `km`, `min`, `pages`, `count`. Aliases map to them (`rs`, `rupees`, `npr`, `$`, `dollars` → money; `kms`, `kilometers` → km; `m`, `meters` → km ×0.001; `mins`, `minutes` → min; `h`, `hours` → min ×60; `page` → pages; `times`, `reps` → count). Any other unit is refused and the agent asks. One implicit currency per user; money is shown without a symbol. | Totals are only reliable over known units. |
| D2 | Categories | Fixed list: `food`, `transport`, `shopping`, `bills`, `health`, `entertainment`, `workout`, `reading`, `other`. The model maps the user's word ("lunch", "coffee" → food) and the card shows the result before saving. | Free text would split "food", "lunch" and "meals" into separate totals. |
| D3 | Several numbers in one record | A record holds 1 to 3 amounts, each in a different unit ("5 km in 28 min" = one workout record with 5 km and 28 min). Totals sum per unit. | Matches the request's example of one record per activity. |
| D4 | Date | The day the user said, else today. Shown on the card; future dates refused (`resolve_event_date`). | "Today" is what an unqualified log means, and the card makes it visible before saving. |
| D5 | Amount must have been said | Every amount must appear as a number in the user's current message (code check). | Enforces "never fill in values" in code, not only in the prompt. |
| D6 | Confirmation | Each record is a draft card (Save / Edit / Dismiss), like journal drafts. No typed "yes" in v1. | Reuses a proven pattern; a typed yes can come later. |
| D7 | Corrections | `correct_tracker_record` changes what was logged last in this chat: the drafts of the newest message that made one, or, if a record was saved after them, an edit draft of that record. If several drafts of that message match, it returns them and the agent asks which. (Amended after review: an older unsaved draft no longer wins over a newer saved record.) | "Sorry, it was 350" names no record, so code picks the obvious one or asks. |
| D8 | Repeats | A draft stores a hash of the normalized user message. The same message in the same chat returns its still-pending draft (any age) or a record saved from it within 10 minutes, matched by values or by category and note. Within one reply, identical records are kept apart only as often as the message writes the amount. (Amended after review.) | "Sending the same message twice saves nothing new." |
| D9 | Totals | A code-only step, `transfer_to_tracker_question` (period, start, end, category, unit). Code sums the records and writes the whole reply, with no model call. | Exact numbers, no arithmetic by the model, one model call (the router). |
| D10 | Routing | Logs with an amount to record go to trackers, not the journal. | "Ran 5 km" would otherwise also be offered as a journal entry. |
| D11 | Storage of amounts | Hundredths as INTEGER (`amount_x100`), at most 2 decimals, 0 < amount ≤ 1,000,000,000. | Exact sums with no floating-point error. |

## Non-goals (v1)

Deleting saved records, budgets or goals, charts, currencies other than one implicit currency,
typed yes/no for tracker drafts, editing records outside chat.

## Anti-goals

- A total that the model computed or rephrased.
- A saved value the user never said.
- Two records from one repeated message.
