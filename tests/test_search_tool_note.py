"""Issue #20: search runs without dynamic filtering, and both arms' shared instructions say what
to do when a search errors."""
from fbe import search


def test_tool_is_direct_only():
    assert search.search_tool(2)["allowed_callers"] == ["direct"]
    # a fresh list per call, so no caller can mutate the module constant through a request
    assert search.search_tool(2)["allowed_callers"] is not search.WEB_SEARCH_ALLOWED_CALLERS


def test_tool_note_is_in_the_shared_instructions():
    n = search.SEARCH_TOOL_NOTE
    assert "capped per question" in n
    assert "do not say the search failed" in n
    assert "json.loads" not in n  # no filter code any more
    assert search.SEARCH_SYSTEM_INSTRUCTIONS.endswith(n)
    assert "run at least one web search" in search.SEARCH_SYSTEM_INSTRUCTIONS
