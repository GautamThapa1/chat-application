// What a reply is doing until its first text arrives. The server sends only a
// step's name and a count (never a title or any text); the words live here.
// Steps are the web answer's, a specialist's name (it was just chosen) and a
// tool's name (it is about to run): tests/chat/test_status_steps.py fails if
// one has no line here.

const several = (count, one, many) => (count === 1 ? `1 ${one}` : `${count} ${many}`);
const DELETING = "Preparing to delete…"; // nothing goes until the card's button

const WORDS = {
  replying: "Writing the reply…", // the browser's own: the change is made, and its card comes with the text
  // Web answers
  searching: "Searching the web…",
  reading: (count) => (count ? `Reading ${several(count, "page", "pages")}…` : "Reading the pages…"),
  writing: "Writing the answer…",
  checking: "Checking the facts…",
  // Notes
  notes: "Opening your notes…",
  list_notes: "Looking through your notes…",
  search_notes: "Searching your notes…",
  save_note: "Saving your note…",
  update_note: "Updating your note…",
  delete_note: DELETING,
  clear_notes: DELETING,
  // Memories (the search specialist looks through notes and memories)
  search: "Checking what you've saved…",
  search_memories: "Searching your memories…",
  list_memories: "Looking through your memories…",
  save_memory: "Remembering that…",
  update_memory: "Updating your memory…",
  delete_memory: DELETING,
  clear_memories: DELETING,
  checking_memories: "Checking your memories…",
  // Tasks
  tasks: "Checking your tasks…",
  task_list: "Checking your tasks…",
  list_tasks: "Looking through your tasks…",
  create_task: "Adding your task…",
  create_tasks: "Adding your tasks…",
  update_task: "Updating your task…",
  complete_task: "Marking it done…",
  delete_task: DELETING,
  clear_tasks: DELETING,
  // Journal
  journal: "Opening your journal…",
  journal_question: "Opening your journal…",
  reading_entries: (count) => `Reading ${several(count, "journal entry", "journal entries")}…`,
  list_journal_entries: "Looking through your journal…",
  propose_journal_entry: "Drafting your entry…",
  update_journal_entry: "Preparing the change…",
  delete_journal_entry: DELETING,
  clear_journal: DELETING,
  // Trackers
  trackers: "Opening your records…",
  tracker_question: "Adding up your records…",
  list_tracker_records: "Looking through your records…",
  propose_tracker_record: "Drafting your record…",
  correct_tracker_record: "Correcting your record…",
  delete_tracker_record: DELETING,
  clear_tracker_records: DELETING,
  // Books
  books: "Opening your books…",
  book_question: "Looking through your books…",
  list_books: "Looking through your books…",
  propose_book_record: "Drafting your book…",
  update_book: "Preparing the change…",
  delete_book: DELETING,
  // Documents, news and weather
  documents: "Opening your documents…",
  list_documents: "Looking through your documents…",
  search_documents: "Searching your documents…",
  read_document: "Reading your document…",
  news: "Opening the news…",
  search_news: "Looking through the news…",
  weather: "Checking the weather…",
};

/** The words for a running reply with no text yet. */
export function waitingText({ status, attachments }) {
  if (!status) { // just sent
    const files = attachments?.length || 0;
    if (!files) return "Reading your message…";
    return files === 1 ? "Looking at your file…" : "Looking at your files…";
  }
  const words = Object.hasOwn(WORDS, status.step) ? WORDS[status.step] : "Thinking…";
  return typeof words === "function" ? words(status.count || 0) : words;
}
