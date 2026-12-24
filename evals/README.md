# Evaluation records

Written by `scripts/eval_ledger.py`: do not edit. `ledger.jsonl` has every score, the
missed cases and a hash of the raw answers, which stay in the git-ignored
`eval_results/`. "by hand" is a check made outside the scripts, as its runner
reported it. \* the code had uncommitted changes (unknown before 2026-12-24).

| Date | Suite | Label | Model | Code | Outcome | Result | Missed |
|---|---|---|---|---|---|---|---|
| 2026-12-24 | browser | a saved change card does not move | none | ba7edc2\* | finished, by hand | local browser with a fake Gemini, 1100 and 390 px: same left edge, width and gap before and after the reply is saved; no page errors |  |
| 2026-12-24 | browser | cards come with the reply's first words | none | 7fbd996\* | finished, by hand | local browser with a fake Gemini: waiting 0 cards, first text and card together, card shown at once after Stop, no page errors; wide and narrow screenshots |  |
| 2026-12-24 | agents | correction: two earlier runs are invalid | none | 7fbd996\* | finished, by hand | agents task-rename (2026-12-23, 0/4) and 'rename without a name, before' (2026-12-24, 4/6) ran on empty accounts because of a script bug; use the later runs |  |
| 2026-12-24 | offline | recorded answers |  | 7fbd996\* | finished | routing 32/32 (32 stale); agents 10/10 (10 stale); documents 0/0 |  |
| 2026-12-24 | agents | ask for the new value, the rest | gemini-3.5-flash-lite | 7fbd996\* | finished | exact 7/7 |  |
| 2026-12-24 | agents | ask for the new value, existing edits | gemini-3.5-flash-lite | 7fbd996\* | stopped: quota | exact 0/0 |  |
| 2026-12-24 | agents | ask for the new value | gemini-3.5-flash-lite | 7fbd996\* | stopped: quota | exact 4/4 |  |
| 2026-12-24 | agents | rename without a name, old rules, fixed script | gemini-3.5-flash-lite | 7fbd996\* | finished | exact 1/4 | 2 |
| 2026-12-24 | agents | rename without a name, before | gemini-3.5-flash-lite | 7fbd996\* | finished | exact 4/6 | 1 |
| 2026-12-24 | agents | rename without a name, before | gemini-3.5-flash-lite | 7fbd996\* | unfinished |  |  |
| 2026-12-24 | backup | storage check on the real Backblaze storage (roundtrip, read-live) | none | 83b4acc | finished, by hand | both passed, run and reported by the owner; output not seen by the assistant |  |
| 2026-12-24 | backup | restart test after review fixes, stand-in storage | none | 91cac98\* | finished, by hand | 3 starts with an empty disk (boto3, small, boto3): account, chat and document kept, 5 of 5 databases restored each time, no problems |  |
| 2026-12-24 | offline | recorded answers |  | 91cac98\* | finished | routing 32/32 (32 stale); agents 10/10 (10 stale); documents 0/0 |  |
| 2026-12-24 | memory | uploads handled one at a time, 512 MB |  | c258acc\* | finished, by hand | 3 big PDFs at once: peak 440-445 MB, 415 with MALLOC_ARENA_MAX=2; 10 at once: 464, 437 with it; no kills (3 at once ran out of memory before) |  |
| 2026-12-24 | backup | restart test in containers, local stand-in storage |  | c258acc | finished, by hand | account, chat and document kept over 4 starts on an empty disk: boto3, small, small, boto3; 5 of 5 databases restored each time, stopped in 3 s |  |
| 2026-12-24 | memory | backups without boto3, same test |  | c258acc | finished, by hand | idle 316 MB (410 before), five 3.85 MB PDFs one at a time peak 437 (552 before); three at once in 512 MB still runs out of memory |  |
| 2026-12-24 | offline | recorded answers |  | 19aa5b6\* | finished | routing 32/32 (32 stale); agents 10/10 (10 stale); documents 0/0 |  |
| 2026-12-24 | memory | ways to use less, prototypes, same test at a 2 GB limit |  | 5109b81 | finished, by hand | idle / peak MB: now 410 / 552; MALLOC_ARENA_MAX=2 411 / 522; small S3 client instead of boto3 312 / 458; those two, no genai in chat and one PDF read at a time 292 / 388. Three big PDFs at once in 512 MB: one PDF read at a time alone still crashed; all four together peaked at 435 |  |
| 2026-12-24 | memory | one container, 512 MB, Render settings, no live Gemini |  | 5109b81 | finished, by hand | idle 410-418 MB, browsing 430-453, small PDFs 469 (peak 473), five 3.85 MB PDFs one at a time 490-498 (peak 512), three at once: out of memory, app stopped |  |
| 2026-12-24 | offline | recorded answers |  | e04ee21\* | finished | routing 32/32 (32 stale); agents 10/10 (10 stale); documents 0/0 |  |
| 2026-12-24 | embeddings | 20 texts in one call, run twice | gemini-embedding-001 | e04ee21\* | finished, by hand | 20 of 20 vectors in 1.6-1.7 s; the 3 compared matched single calls; quota counting not shown |  |
| 2026-12-24 | titles | chat names, 7 made-up messages | gemini-3.5-flash-lite | e04ee21\* | finished, by hand | 6 named sensibly, small talk left unnamed; romanised Nepali got an English name |  |
| 2026-12-23 | documents | expansion | gemini-embedding-001 |  | finished | top 5 26/26, false finds 8/14 | 8 |
| 2026-12-23 | routing | task-rename | gemini-3.5-flash-lite | 4881a5c | finished | exact 2/2 |  |
| 2026-12-23 | agents | task-rename | gemini-3.5-flash-lite | 4881a5c | finished | exact 0/4 | 4 |
| 2026-12-23 | web | latest-and-speed | gemini-3.5-flash-lite | 8f09a1c | finished | useful 4/8, routed ok 8/8 | 4 |
| 2026-12-23 | web | natural-full | gemini-3.5-flash-lite | 4090bef | finished | useful 35/40, supported 101/105, routed ok 34/36 | 7 |
| 2026-12-23 | web | natural-fixes | gemini-3.5-flash-lite | 31dfc34 | finished | routed ok 5/5, not graded |  |
| 2026-12-23 | web | natural-core | gemini-3.5-flash-lite | 2f7a07a | finished | routed ok 11/11, not graded | 2 |
| 2026-12-23 | routing | final-memories | gemini-3.5-flash-lite | 1be1c43 | finished | exact 26/26 |  |
| 2026-12-23 | agents | memory-final | gemini-3.5-flash-lite | 1be1c43 | finished | exact 8/12 | 2 |
| 2026-12-23 | agents | memory-direct | gemini-3.5-flash-lite | 5b49744 | finished | exact 8/12 | 2 |
| 2026-12-23 | routing | after-books-news | gemini-3.5-flash-lite | 5b49744 | finished | exact 3/3 |  |
| 2026-12-23 | agents | memory-cases | gemini-3.5-flash-lite | 5b49744 | stopped: quota | exact 1/1 |  |
| 2026-12-23 | agents | after-memories | gemini-3.5-flash-lite | 5b49744 | finished | exact 17/17 |  |
| 2026-12-23 | routing | after-memories | gemini-3.5-flash-lite | 5941e1f | finished | exact 46/52 | 3 |
| 2026-12-23 | routing | before-memories | gemini-3.5-flash-lite | 2e1de99 | finished | exact 44/50 | 3 |
| 2026-12-22 | routing | before titles | gemini-3.5-flash-lite | 58ff688 | finished | exact 3/4 | 1 |
| 2026-12-22 | agents | documents | gemini-3.5-flash-lite | e26f2bd | finished | exact 4/4 |  |
| 2026-12-22 | routing | documents-cases | gemini-3.5-flash-lite | e26f2bd | finished | exact 16/16 |  |
| 2026-12-22 | routing | with-documents | gemini-3.5-flash-lite | e26f2bd | finished | exact 48/50 | 1 |
| 2026-12-22 | routing | before-documents | gemini-3.5-flash-lite | 597543b | finished | exact 45/50 | 3 |
| 2026-12-22 | documents | baseline | gemini-embedding-001 |  | finished | top 5 26/26, false finds 8/14 | 8 |
| 2026-12-21 | agents | journal-no-op | gemini-3.5-flash-lite | 6188821 | finished | exact 6/6 |  |
| 2026-12-21 | agents | books-no-op | gemini-3.5-flash-lite | 7c62c1a | finished | exact 3/3 |  |
| 2026-12-21 | agents | missing-rest | gemini-3.5-flash-lite | 226959c | finished | exact 2/2 |  |
| 2026-12-21 | agents | missing-after | gemini-3.5-flash-lite | e71ff48 | finished | exact 4/4 |  |
| 2026-12-21 | agents | missing-before | gemini-3.5-flash-lite | e71ff48 | unfinished |  |  |
| 2026-12-21 | agents | change-lines-core | gemini-3.5-flash-lite | 471845f | finished | exact 15/15 |  |
| 2026-12-21 | agents | change-lines-new | gemini-3.5-flash-lite | 471845f | finished | exact 6/6 |  |
| 2026-12-21 | agents | news-cited-feeds-set | gemini-3.5-flash-lite | 9745c1b | finished | exact 5/6 | 1 |
| 2026-12-21 | agents | news-cited-recheck | gemini-3.5-flash-lite | 9745c1b | finished | exact 0/3 | 1 |
| 2026-12-21 | agents | tracker-followups-currencies-core | gemini-3.5-flash-lite | 9745c1b | finished | exact 14/15 | 1 |
| 2026-12-21 | routing | tracker-followups-currencies | gemini-3.5-flash-lite | 9745c1b | finished | exact 20/20 |  |
| 2026-12-21 | agents | tracker-followups-currencies | gemini-3.5-flash-lite | 9745c1b | finished | exact 11/11 |  |
| 2026-12-21 | agents | tracker-followups-currencies | gemini-3.5-flash-lite | 9745c1b | unfinished |  |  |
| 2026-12-18 | routing | task-list-tasks | gemini-3.5-flash-lite | 6de4651 | finished | exact 36/36 |  |
| 2026-12-18 | routing | task-list | gemini-3.5-flash-lite | 6de4651 | finished | exact 41/48 | 4 |
| 2026-12-18 | routing | ab-old | gemini-3.5-flash-lite | 3fee498 | finished | exact 6/6 |  |
| 2026-12-18 | routing | ab-new | gemini-3.5-flash-lite | 3fee498 | finished | exact 6/6 |  |
| 2026-12-18 | agents | news-latest-bare | gemini-3.5-flash-lite | 3fee498 | finished | exact 2/2 |  |
| 2026-12-18 | agents | news-latest-cases | gemini-3.5-flash-lite | 3fee498 | finished | exact 5/5 |  |
| 2026-12-18 | agents | news-latest | gemini-3.5-flash-lite | 3fee498 | finished | exact 15/15 |  |
| 2026-12-18 | routing | news-latest-cases | gemini-3.5-flash-lite | 3fee498 | finished | exact 18/18 |  |
| 2026-12-18 | routing | news-latest | gemini-3.5-flash-lite | 3fee498 | finished | exact 44/46 | 1 |
| 2026-12-18 | agents | multi-feed-full-core | gemini-3.5-flash-lite | 00c0f9b | finished | exact 15/15 |  |
| 2026-12-18 | routing | multi-feed-full-core | gemini-3.5-flash-lite | 00c0f9b | finished | exact 46/46 |  |
| 2026-12-17 | agents | more-feeds-cases | gemini-3.5-flash-lite | 6ce485b | finished | exact 2/2 |  |
| 2026-12-17 | routing | more-feeds-cases | gemini-3.5-flash-lite | 6ce485b | finished | exact 3/3 |  |
| 2026-12-17 | agents | more-feeds | gemini-3.5-flash-lite | 6ce485b | finished | exact 8/10 | 1 |
| 2026-12-17 | agents | more-feeds | gemini-3.5-flash-lite | 6ce485b | unfinished |  |  |
| 2026-12-17 | routing | more-feeds-explicit | gemini-3.5-flash-lite | 6ce485b | finished | exact 3/6 | 1 |
| 2026-12-17 | routing | more-feeds | gemini-3.5-flash-lite | 6ce485b | finished | exact 18/24 | 2 |
| 2026-12-17 | agents | after-news | gemini-3.5-flash-lite | 3e334f4 | finished | exact 3/3 |  |
| 2026-12-17 | routing | news-extra | gemini-3.5-flash-lite | 3e334f4 | finished | exact 8/8 |  |
| 2026-12-17 | routing | after-news | gemini-3.5-flash-lite | 3e334f4 | finished | exact 21/23 | 2 |
| 2026-12-17 | routing | after-news | gemini-3.5-flash-lite | 3e334f4 | stopped: quota | exact 0/0 |  |
| 2026-12-17 | routing | after-news | gemini-3.5-flash-lite | 3e334f4 | stopped: quota | exact 0/0 |  |
| 2026-12-17 | routing | before-news | gemini-3.5-flash-lite | a3ed8e1 | stopped: quota | exact 36/37 | 1 |
| 2026-12-16 | agents | book-chat-edits-clean | gemini-3.5-flash-lite | e4b6e9d | finished | exact 14/14 |  |
| 2026-12-16 | agents | book-chat-edits-new | gemini-3.5-flash-lite | e4b6e9d | finished | exact 4/4 |  |
| 2026-12-16 | agents | book-chat-edits | gemini-3.5-flash-lite | e4b6e9d | finished | exact 11/14 | 3 |
| 2026-12-16 | routing | recheck-last-month | gemini-3.5-flash-lite | e4b6e9d | finished | exact 4/4 |  |
| 2026-12-16 | routing | book-chat-edits-new | gemini-3.5-flash-lite | e4b6e9d | finished | exact 12/12 |  |
| 2026-12-16 | routing | book-chat-edits | gemini-3.5-flash-lite | e4b6e9d | finished | exact 43/44 | 1 |
| 2026-12-16 | agents | before-book-chat-edits | gemini-3.5-flash-lite | 2ef56d1 | finished | exact 14/14 |  |
| 2026-12-16 | routing | before-book-chat-edits | gemini-3.5-flash-lite | 2ef56d1 | finished | exact 44/44 |  |
| 2026-12-16 | routing | plan-2b-books-fix | gemini-3.5-flash-lite | 09b6226 | finished | exact 4/4 |  |
| 2026-12-16 | routing | plan-2b-books | gemini-3.5-flash-lite | 09b6226 | finished | exact 39/44 | 3 |
| 2026-12-16 | agents | plan-2b | gemini-3.5-flash-lite | 09b6226 | finished | exact 14/14 |  |
| 2026-12-16 | agents | plan-2b | gemini-3.5-flash-lite | 09b6226 | unfinished |  |  |
| 2026-12-16 | routing | plan-2b | gemini-3.5-flash-lite | 09b6226 | finished | exact 40/44 | 2 |
| 2026-12-15 | agents | plan3 | gemini-3.5-flash-lite | 4a55d47 | finished | exact 14/14 |  |
| 2026-12-15 | agents | plan3 | gemini-3.5-flash-lite | 4a55d47 | unfinished |  |  |
| 2026-12-14 | agents | plan2-snapshot-fix | gemini-3.5-flash-lite | 11bb54c | finished | exact 3/3 |  |
| 2026-12-14 | agents | plan2-snapshot | gemini-3.5-flash-lite | 11bb54c | finished | exact 12/14 | 2 |
| 2026-12-14 | routing | plan2-books | gemini-3.5-flash-lite | 11bb54c | finished | exact 44/44 |  |
| 2026-12-11 | routing | llm-library | gemini-3.5-flash-lite | 6da9950 | finished | exact 40/40 |  |
| 2026-12-09 | agents | qa-card-wording | gemini-3.5-flash-lite | e2d26b9 | stopped: quota | exact 1/1 |  |
| 2026-12-09 | agents | qa-delete-card | gemini-3.5-flash-lite | d6940d7 | finished | exact 13/13 |  |
| 2026-12-09 | agents | qa-clear-all | gemini-3.5-flash-lite | 9cdc321 | finished | exact 13/13 |  |
| 2026-12-09 | agents | qa-label-rule | gemini-3.5-flash-lite | cc46688 | finished | exact 13/13 |  |
| 2026-12-09 | agents | qa-after | gemini-3.5-flash-lite | cc46688 | finished | exact 13/13 |  |
| 2026-12-08 | agents | tracker-delete | gemini-3.5-flash-lite | 6354340 | finished | exact 2/2 |  |
| 2026-12-08 | routing | tracker-delete | gemini-3.5-flash-lite | 6354340 | finished | exact 8/8 |  |
| 2026-12-08 | routing | tracker-totals-fix | gemini-3.5-flash-lite | 29ad4c5 | finished | exact 6/6 |  |
| 2026-12-07 | routing | v2-trackers-not-journal | gemini-3.5-flash-lite | bc22169 | stopped: quota | exact 3/3 |  |
| 2026-12-07 | routing | v2-final-tracker-two | gemini-3.5-flash-lite | bc22169 | finished | exact 1/2 | 1 |
| 2026-12-07 | routing | v2-final-recheck | gemini-3.5-flash-lite | bc22169 | finished | exact 4/4 |  |
| 2026-12-07 | routing | prompts-v2-final | gemini-3.5-flash-lite | bc22169 | finished | exact 36/40 | 4 |
| 2026-12-07 | agents | v2-memory-router | gemini-3.5-flash-lite | bc22169 | finished | exact 2/2 |  |
| 2026-12-07 | routing | v2-renamed-transfers | gemini-3.5-flash-lite | bc22169 | finished | exact 3/3 |  |
| 2026-12-07 | routing | v2-fix-targeted | gemini-3.5-flash-lite | bc22169 | finished | exact 9/12 | 1 |
| 2026-12-07 | routing | prompts-v2-core | gemini-3.5-flash-lite | bc22169 | finished | exact 38/40 | 2 |
| 2026-12-07 | agents | prompts-v2-core | gemini-3.5-flash-lite | bc22169 | finished | exact 12/13 | 1 |
| 2026-12-07 | agents | prompts-v1-core | gemini-3.5-flash-lite | bc22169 | finished | exact 12/13 | 1 |
| 2026-12-07 | agents | prompts-v1-baseline | gemini-3.5-flash-lite | bc22169 | finished | exact 16/48 | 17 |
| 2026-12-07 | routing | prompts-v1-baseline | gemini-3.5-flash-lite | bc22169 | finished | exact 190/198 | 3 |
| 2026-12-07 | agents | smoke | gemini-3.5-flash-lite | 6bded95 | finished | exact 3/3 |  |
| 2026-12-07 | routing | trackers | gemini-3.5-flash-lite | 62336b8 | finished | exact 188/198 | 6 |
| 2026-12-05 | routing | router-no-plans | gemini-3.5-flash-lite | b483baf | finished | exact 170/180 | 5 |
| 2026-12-05 | routing | baseline-60-cases | gemini-3.5-flash-lite | b483baf | finished | exact 169/180 | 4 |
| 2026-12-05 | routing | baseline | gemini-3.5-flash-lite | b483baf | finished | exact 147/156 | 4 |
| 2026-12-04 | web | passages-dates-weather | gemini-3.5-flash-lite | 3f68bde | finished | supported 1/1, routed ok 25/26, not graded | 3 |
| 2026-12-03 | web | fix-1-2-3 | gemini-3.5-flash-lite | 8efcb62 | finished | useful 18/30, supported 18/23, routed ok 25/26 | 13 |
| 2026-12-03 | web | baseline | gemini-3.5-flash-lite | de72bc8 | finished | useful 14/30, supported 19/28, routed ok 25/26 | 17 |
| 2026-12-03 | web | trial | gemini-3.5-flash-lite | de72bc8 | finished | routed ok 3/3, not graded |  |
