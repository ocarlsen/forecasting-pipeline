"""Issue #20: both arms' shared instructions tell the model how its filter code should read
web_search() and what to do when a code step errors."""
from fbe import search


def test_tool_note_is_in_the_shared_instructions():
    n = search.SEARCH_TOOL_NOTE
    assert "json.loads()" in n and "JSON string" in n
    assert "do not say the search failed" in n
    assert "capped per question" in n
    assert "Never call `web_search()` in a loop" in n
    assert search.SEARCH_SYSTEM_INSTRUCTIONS.endswith(n)
    # the instruction to search is still there, ahead of the note
    assert "run at least one web search" in search.SEARCH_SYSTEM_INSTRUCTIONS
