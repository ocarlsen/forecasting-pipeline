"""Issue #20: the search log keeps every dynamic-filtering step in full, and the narration."""
from types import SimpleNamespace

from fbe.search import CODE_STDOUT_CAP, extract_search_log

LONG_TRACE = "Traceback (most recent call last):\n" + "  File x, line 1\n" * 40 + "RuntimeError: the real cause"


def _msg(*blocks):
    return SimpleNamespace(content=list(blocks))


def test_code_runs_keep_full_stderr_code_and_link_by_id():
    log = extract_search_log(_msg(
        SimpleNamespace(type="text", text="Searching first."),
        SimpleNamespace(type="server_tool_use", id="w1", name="web_search", input={"query": "q"}),
        SimpleNamespace(type="web_search_tool_result", tool_use_id="w1", content=[]),
        SimpleNamespace(type="server_tool_use", id="c1", name="code_execution", input={"code": "print(1)"}),
        SimpleNamespace(type="code_execution_tool_result", tool_use_id="c1",
                        content=SimpleNamespace(type="code_execution_result", return_code=1,
                                                stderr=LONG_TRACE, stdout="")),
        SimpleNamespace(type="server_tool_use", id="c2", name="code_execution", input={"code": "ok()"}),
        SimpleNamespace(type="code_execution_tool_result", tool_use_id="c2",
                        content=SimpleNamespace(type="code_execution_tool_result_error", error_code="too_many_requests")),
        SimpleNamespace(type="text", text='{"probability": 0.4}'),
    ))
    runs = log["code_runs"]
    assert len(runs) == 2
    assert runs[0]["code"] == "print(1)" and runs[0]["return_code"] == 1
    assert runs[0]["stderr"].endswith("RuntimeError: the real cause")
    assert runs[1]["code"] == "ok()" and runs[1]["error_code"] == "too_many_requests"
    # the short counting strings are unchanged (truncated)
    assert len(log["code_errors"]) == 2 and "the real cause" not in log["code_errors"][0]
    assert log["narration"] == ["Searching first."]


def test_clean_run_is_logged_and_stdout_capped():
    big = "x" * (CODE_STDOUT_CAP + 50)
    log = extract_search_log(_msg(
        SimpleNamespace(type="server_tool_use", id="c1", name="code_execution", input={"code": "c"}),
        SimpleNamespace(type="code_execution_tool_result", tool_use_id="c1",
                        content={"type": "code_execution_result", "return_code": 0, "stderr": "", "stdout": big}),
        SimpleNamespace(type="text", text="answer"),
    ))
    assert log["code_errors"] == []
    (run,) = log["code_runs"]
    assert run["return_code"] == 0 and run["stdout"].startswith("x" * CODE_STDOUT_CAP)
    assert run["stdout"].endswith("[50 chars cut]")
    assert log["narration"] == []
