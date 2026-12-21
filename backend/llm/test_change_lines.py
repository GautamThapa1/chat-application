"""What each write tool did, as plain lines the reply carries."""

from backend.llm.change_lines import for_tool


def lines(name, response, browser=None, args=None, due=None):
    return for_tool(name, args or {}, response, browser, due)


def test_notes_and_memories():
    assert lines("save_note", {"title": "Boiler", "status": "📝 Note added"}) == [
        'Note "Boiler" added']
    assert lines("save_memory", {"title": "Cats", "status": "🧠 Memory saved"}) == [
        'Memory "Cats" added']
    edit = {"undo": {"before": {"title": "Boiler", "content": "old"},
                     "after": {"title": "Boiler service", "content": "new"}}}
    assert lines("update_note", {"title": "Boiler service", "status": "📝 Note updated"},
                 edit) == ['Note "Boiler service": title "Boiler" → "Boiler service"; text changed']
    same = {"undo": {"before": {"title": "A", "content": "x"},
                     "after": {"title": "A", "content": "y"}}}
    assert lines("update_memory", {"title": "A"}, same) == ['Memory "A": text changed']
    assert lines("update_note", {"title": "A", "status": "📝 Note updated"}) == []  # no change
    assert lines("delete_note", {"title": "Boiler", "status": "🗑️ Delete card ready"}) == [
        'Note "Boiler": delete card ready']


def test_a_long_title_is_cut_and_text_is_never_copied():
    long = "t" * 200
    [line] = lines("save_note", {"title": long, "content": "SECRET" * 100})
    assert len(line) < 100 and "SECRET" not in line


def test_tasks():
    shown = lambda fields: {"a": "Mon 21 Dec, 9:00 AM", "b": "Tue 22 Dec, 9:00 AM"}.get(  # noqa: E731
        fields.get("slot"), "")
    assert lines("create_task", {"title": "Pay rent", "due_at_local_display": "Mon 21 Dec"}) == [
        'Task "Pay rent" added, due Mon 21 Dec']
    edit = {"undo": {"before": {"title": "Pay rent", "slot": "a"},
                     "after": {"title": "Pay rent", "slot": "b"}}}
    assert lines("update_task", {"title": "Pay rent"}, edit, due=shown) == [
        'Task "Pay rent": deadline Mon 21 Dec, 9:00 AM → Tue 22 Dec, 9:00 AM']
    assert lines("complete_task", {"success": True}, {"title": "Pay rent"}) == [
        'Task "Pay rent" marked done']
    assert lines("complete_task", {"success": True}) == []
    many = {"added": [{"title": f"t{n}", "due_at_local_display": ""} for n in range(13)]}
    out = lines("create_tasks", many)
    assert len(out) == 11 and out[0] == 'Task "t0" added' and out[-1] == "and 3 more tasks added"


def test_clears_name_what_they_remove():
    assert lines("clear_notes", {"status": "x"}) == ["All notes: delete-all card ready"]
    assert lines("clear_tracker_records", {"status": "x"}, args={"category": "food"}) == [
        "All tracker records (food): delete-all card ready"]


def test_journal():
    draft = {"action": "create", "title": "Hike", "category": "personal",
             "event_date": "2026-12-20", "content": "c", "tags": []}
    assert lines("propose_journal_entry", draft) == [
        'Journal draft "Hike" (personal), 20 December 2026']
    edit = {**draft, "action": "edit", "event_date": "2026-12-21", "content": "new",
            "before": {**draft, "content": "old"}}
    assert lines("update_journal_entry", edit) == [
        'Journal draft "Hike": day 20 December 2026 → 21 December 2026; text changed']
    assert lines("delete_journal_entry", {**draft, "action": "delete"}) == [
        'Journal entry "Hike": delete card ready']
    assert lines("update_journal_entry", {**edit, "content": "old", "event_date": "2026-12-20"}) == []


def test_books():
    book = {"action": "create", "title": "Dune", "author": "Herbert",
            "finished_on": "2026-12-20", "rating": 4}
    assert lines("propose_book_record", book) == [
        'Book draft "Dune" by Herbert, finished 20 December 2026, rated 4']
    edit = {**book, "action": "edit", "rating": 5, "before": book}
    assert lines("update_book", edit) == ['Book draft "Dune": rating 4 → 5']
    assert lines("delete_book", {**book, "action": "delete"}) == ['Book "Dune": delete card ready']


def test_trackers():
    record = {"action": "create", "category": "food", "note": "momo",
              "event_date": "2026-12-20", "amounts": [{"unit": "npr", "amount_x100": 50000}],
              "status": "🔢 Record draft ready"}
    assert lines("propose_tracker_record", record) == [
        "Record draft: momo (food), Rs 500, 20 December 2026"]
    assert lines("propose_tracker_record", {**record, "status": "Already drafted"}) == []
    assert lines("correct_tracker_record", {"changes": ["momo (food): day a → b"]}) == [
        "momo (food): day a → b"]
    assert lines("correct_tracker_record", {"drafts": [
        {"changes": ["x"]}, {"changes": ["y"]}]}) == ["x", "y"]
    assert lines("delete_tracker_record", {**record, "action": "delete"}) == [
        'Record "momo": delete card ready']


def test_a_refused_call_has_no_lines():
    assert lines("save_note", {"error": "no"}) == []
