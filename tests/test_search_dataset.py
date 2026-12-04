"""`fbe search --kinds` (a partial search with a raw fill), the local no-search medium arm,
search-failure detection, and the count-independent `fbe live` refusal of a search batch.
Offline, $0: stub clients and messages only."""
import datetime as dt
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

import fbe.cli as cli
import fbe.pipeline as pipeline
import fbe.search as search
from fbe import batch as batch_mod
from fbe import writer
from fbe.cost import estimate_cost
from fbe.data import normalize_question_set
from fbe.forecast import build_call_specs, build_prompt, build_request_params, stub_response_text
from fbe.models import get_model

DATE = "2027-01-01"
ANON = "Anonymous 999"
MODEL = "claude-haiku-4-5"
FIXTURE = Path(__file__).parent / "fixtures" / "question_set_sample.json"
QSET_NAME = f"{DATE}-llm.json"


@pytest.fixture(autouse=True)
def _offline(monkeypatch, question_set, resolution_set, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_question_set", lambda d, **kw: question_set)
    monkeypatch.setattr(pipeline, "load_resolution_set", lambda d, **kw: resolution_set)
    monkeypatch.setattr(search, "utc_today", lambda: dt.date.fromisoformat(DATE))


def _args(**over):
    base = dict(
        model=MODEL, date=DATE, anon_org=ANON, anon_slug=None, max_usd=1000.0,
        max_searches=2, pilot=None, seed=1, no_batch=True, dry_run=True,
        allow_failures=False, resume_batch=None, kinds="all", fill_from=None,
        nosearch_arm=None, resume_nosearch_batch=None,
    )
    base.update(over)
    return Namespace(**base)


@pytest.fixture
def rows(question_set):
    r, _ = normalize_question_set(question_set)
    return r


RAW = {"mkt-1": 0.111, "mkt-2": 0.222}  # distinct, easy-to-spot copied values


def _raw_file(rows, arm="raw", drop=(), qset_name=QSET_NAME, path=None):
    """A valid `fbe live` raw file for the fixture round (written the way `fbe live` does)."""
    frows = [
        writer.ForecastRow(
            id=r.id, source=r.source, forecast=RAW.get(r.id, 0.4), resolution_date=r.resolution_date,
            reasoning=f"{arm} arm",
        )
        for r in rows
        if (r.id, r.resolution_date) not in drop
    ]
    path = path or Path("out") / writer.filename_for(DATE, "Example Org", arm)
    mids = {r.id for r in rows if r.kind == "market"}
    dq: dict = {}
    for r in rows:
        if r.kind == "dataset":
            dq.setdefault(r.id, set()).add(r.resolution_date)
    # build the dict directly so tests can make files the writer's own coverage check would refuse
    data = writer.build_file_dict("Example Org", MODEL, arm, qset_name, frows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


# ---- stub client --------------------------------------------------------------------------


def _msg(blocks, stop_reason="end_turn", searches=1):
    stu = SimpleNamespace(web_search_requests=searches) if searches is not None else None
    return SimpleNamespace(
        content=blocks, stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=100, output_tokens=50, server_tool_use=stu),
    )


def _blocks(final, result_content=None):
    if result_content is None:
        result_content = [
            SimpleNamespace(type="web_search_result", url="https://a.example/1", title="t", page_age=None),
        ]
    return [
        SimpleNamespace(type="server_tool_use", id="s1", name="web_search", input={"query": "q"}),
        SimpleNamespace(type="web_search_tool_result", tool_use_id="s1", content=result_content),
        SimpleNamespace(type="text", text=final),
    ]


class Client:
    """Sync stub. Search calls (with tools) and no-search calls (without) are recorded apart.
    `fail_results` is a set of qids whose search returns no results."""

    def __init__(self, rows, fail_results=(), error_object=False):
        self.by_prompt = {build_prompt(s): s for s in build_call_specs(rows)}
        self.search_calls, self.nosearch_calls = [], []
        self.fail = set(fail_results)
        self.error_object = error_object
        outer = self

        class messages:
            @staticmethod
            def create(**params):
                spec = outer.by_prompt[params["messages"][0]["content"]]
                text = stub_response_text(spec)
                if "tools" in params:
                    outer.search_calls.append((spec.qid, params))
                    if spec.qid in outer.fail:
                        rc = (SimpleNamespace(type="web_search_tool_result_error", error_code="unavailable")
                              if outer.error_object else [])
                        return _msg(_blocks(text, rc), searches=2)
                    return _msg(_blocks(text))
                outer.nosearch_calls.append((spec.qid, params))
                return _msg([SimpleNamespace(type="text", text=text)], searches=None)

        self.messages = messages


def _install(monkeypatch, rows, **kw):
    c = Client(rows, **kw)
    monkeypatch.setattr(cli, "_get_client", lambda: c)
    return c


def _boom_client(monkeypatch):
    def boom():
        raise AssertionError("a model call was attempted")

    monkeypatch.setattr(cli, "_get_client", boom)


def _run_dir():
    return next(cli.RUNS_DIR.glob("*-search-2*"))


def _search_file():
    return json.loads((cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json").read_text())


# ---- kinds selection ----------------------------------------------------------------------


def test_kinds_dataset_searches_only_dataset_questions(monkeypatch, rows):
    c = _install(monkeypatch, rows)
    raw = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw)))
    assert sorted(q for q, _ in c.search_calls) == ["ds-1", "ds-2"]
    assert sorted(q for q, _ in c.nosearch_calls) == ["ds-1", "ds-2"]


def test_kinds_market_searches_only_market_questions(monkeypatch, rows):
    c = _install(monkeypatch, rows)
    raw = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="market", fill_from=str(raw)))
    assert sorted(q for q, _ in c.search_calls) == ["mkt-1", "mkt-2"]
    out = _search_file()
    copied = {(f["id"]): f["forecast"] for f in out["forecasts"] if f["reasoning"] == cli.FILL_REASONING}
    assert set(copied) == {"ds-1", "ds-2"}


def test_kinds_all_is_unchanged(monkeypatch, rows):
    c = _install(monkeypatch, rows)
    cli.cmd_search(_args(dry_run=False))
    assert sorted(q for q, _ in c.search_calls) == ["ds-1", "ds-2", "mkt-1", "mkt-2"]
    assert c.nosearch_calls == []  # the control defaults OFF when --kinds is all
    out = _search_file()
    assert {f["reasoning"] for f in out["forecasts"]} == {"search arm"}
    assert out["model"] == f"{MODEL} (search)"
    run = _run_dir()
    assert not (run / "nosearch_responses.json").exists()
    assert json.loads((run / "usage.json").read_text())["nosearch_medium"] is None
    assert not (cli.RUNS_DIR / "history_nosearch_medium.jsonl").exists()
    sel = json.loads((run / "selection.json").read_text())
    assert sel["kinds"] == "all" and sel["counts"]["copied_rows"] == 0


def test_kinds_all_with_fill_from_refused(monkeypatch, rows, capsys):
    _boom_client(monkeypatch)
    raw = _raw_file(rows)
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args(dry_run=False, fill_from=str(raw)))
    assert e.value.code == 2 and "--fill-from is only for" in capsys.readouterr().err


def test_parser_accepts_new_flags_and_rejects_bad_kind():
    p = cli.build_parser()
    a = p.parse_args(["search", "--date", DATE, "--anon-org", ANON, "--max-usd", "1",
                      "--kinds", "dataset", "--fill-from", "x.json", "--no-nosearch-arm"])
    assert a.kinds == "dataset" and a.fill_from == "x.json" and a.nosearch_arm is False
    a = p.parse_args(["search", "--date", DATE, "--anon-org", ANON, "--max-usd", "1"])
    assert a.kinds == "all" and a.nosearch_arm is None and a.fill_from is None
    with pytest.raises(SystemExit):
        p.parse_args(["search", "--date", DATE, "--anon-org", ANON, "--max-usd", "1", "--kinds", "x"])


# ---- fill-from ----------------------------------------------------------------------------


def _refused(capsys, **over):
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args(dry_run=False, kinds="dataset", **over))
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "REFUSED" in err
    assert not list(cli.RUNS_DIR.glob("*")) if cli.RUNS_DIR.exists() else True  # no run dir
    return err


def test_fill_from_required_for_partial_non_pilot_run(monkeypatch, capsys):
    _boom_client(monkeypatch)
    assert "--fill-from" in _refused(capsys, fill_from=None)


def test_fill_from_missing_file_refused_before_any_call(monkeypatch, capsys):
    _boom_client(monkeypatch)
    assert "file not found" in _refused(capsys, fill_from="out/nope.json")


def test_fill_from_wrong_model_label_refused(monkeypatch, rows, capsys):
    _boom_client(monkeypatch)
    ctl = _raw_file(rows, arm="control")
    assert "(raw)" in _refused(capsys, fill_from=str(ctl))


def test_fill_from_wrong_question_set_refused(monkeypatch, rows, capsys):
    _boom_client(monkeypatch)
    f = _raw_file(rows, qset_name="2026-12-20-llm.json")
    assert "question_set" in _refused(capsys, fill_from=str(f))


def test_fill_from_fails_writer_coverage_refused(monkeypatch, rows, capsys):
    _boom_client(monkeypatch)
    f = _raw_file(rows, drop={("mkt-1", None), ("mkt-2", None)})  # no market rows at all
    assert "writer's validation" in _refused(capsys, fill_from=str(f))


def test_fill_from_missing_unselected_row_refused(monkeypatch, rows, capsys):
    _boom_client(monkeypatch)
    monkeypatch.setattr(writer, "MIN_COVERAGE", 0.0)  # reach the per-row check, not the coverage one
    f = _raw_file(rows, drop={("mkt-2", None)})
    err = _refused(capsys, fill_from=str(f))
    assert "no forecast for 1 of 2 unselected" in err


def test_fill_from_not_json_refused(monkeypatch, capsys):
    _boom_client(monkeypatch)
    p = Path("out") / f"{DATE}.Example.1.json"
    p.parent.mkdir(parents=True)
    p.write_text("not json")
    assert "not valid JSON" in _refused(capsys, fill_from=str(p))


def test_fill_from_not_needed_for_pilot_and_refused_with_it(monkeypatch, rows, capsys):
    cli.cmd_search(_args(kinds="dataset", pilot=2))  # dry run, no fill needed
    raw = _raw_file(rows)
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args(kinds="dataset", pilot=2, fill_from=str(raw)))
    assert e.value.code == 2


# ---- hybrid file, history, selection.json -------------------------------------------------


def test_hybrid_file_content_and_validation(monkeypatch, rows):
    _install(monkeypatch, rows)
    raw = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw)))
    path = cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json"
    out = writer.validate_file(path, {"mkt-1", "mkt-2"},
                               {"ds-1": {"2027-01-08", "2027-02-01"}, "ds-2": {"2027-01-08"}})
    assert out["organization"] == ANON and out["model_organization"] == ANON
    assert out["model"] == f"{MODEL} (search)"
    by_key = {(f["id"], f["resolution_date"]): f for f in out["forecasts"]}
    assert len(by_key) == 5
    assert by_key[("mkt-1", None)]["forecast"] == RAW["mkt-1"]
    assert by_key[("mkt-2", None)]["forecast"] == RAW["mkt-2"]
    assert by_key[("mkt-1", None)]["reasoning"] == "raw arm (copied, not searched)"
    sp = {s.qid: s for s in build_call_specs(rows)}
    for qid in ("ds-1", "ds-2"):
        parsed = pipeline.forecast_specs([sp[qid]], {qid: stub_response_text(sp[qid])}, {})[0][qid]
        for rd, p in parsed.items():
            assert by_key[(qid, rd)]["forecast"] == p
            assert by_key[(qid, rd)]["reasoning"] == "search arm"
    assert [p.name for p in (cli.OUT_DIR / "search").iterdir()] == [path.name]


def test_history_has_only_selected_rows(monkeypatch, rows):
    _install(monkeypatch, rows)
    raw = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw)))
    hist = pipeline.load_history(cli.SEARCH_HISTORY_PATH)
    assert {(e.id, e.resolution_date) for e in hist} == {
        ("ds-1", "2027-01-08"), ("ds-1", "2027-02-01"), ("ds-2", "2027-01-08")}
    assert not any(e.id.startswith("mkt") for e in hist)
    assert not (cli.RUNS_DIR / "history.jsonl").exists()


def test_selection_json(monkeypatch, rows):
    _install(monkeypatch, rows)
    raw = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw)))
    sel = json.loads((_run_dir() / "selection.json").read_text())
    assert sel["kinds"] == "dataset"
    assert sel["selected_question_ids"] == ["ds-1", "ds-2"]
    assert sel["counts"]["selected_questions"] == 2
    assert sel["counts"]["selected_dataset"] == 2 and sel["counts"]["selected_market"] == 0
    assert sel["counts"]["copied_rows"] == 2 and sel["counts"]["round_questions"] == 4
    assert sel["fill_from"] == str(raw) and sel["nosearch_arm"] is True


# ---- no-search medium arm -----------------------------------------------------------------


def test_nosearch_request_shape(rows):
    for model_id in (MODEL, "claude-opus-5-5"):
        _shape(rows, get_model(model_id))
    # Opus 5.5 defaults to low effort; the control sends medium, like the search arm
    spec = build_call_specs(rows)[0]
    opus = get_model("claude-opus-5-5")
    assert build_request_params(spec, opus)["output_config"]["effort"] == "low"
    assert search.build_nosearch_request_params(spec, opus)["output_config"]["effort"] == "medium"
    # a default raw call is untouched
    assert "tools" not in build_request_params(spec, opus)


def _shape(rows, model):
    for spec in build_call_specs(rows):
        ns = search.build_nosearch_request_params(spec, model)
        se = search.build_search_request_params(spec, model, 2)
        assert "tools" not in ns
        assert ns["system"] == search.SEARCH_SYSTEM_INSTRUCTIONS + search.NOSEARCH_ADDENDUM
        assert "not available" in search.NOSEARCH_ADDENDUM
        assert ns["output_config"].get("effort") == se["output_config"].get("effort")
        assert ns["messages"] == se["messages"] and ns["max_tokens"] == se["max_tokens"]
        assert ns["output_config"] == se["output_config"]
        assert ns["model"] == se["model"] and ns.get("thinking") == se.get("thinking")
        # the ONLY difference is the tool and the one added sentence
        assert {k for k in se if se[k] != ns.get(k)} == {"tools", "system"}


def test_nosearch_arm_sent_calls_have_no_tools_and_same_prompt(monkeypatch, rows):
    c = _install(monkeypatch, rows)
    raw = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw)))
    assert len(c.nosearch_calls) == 2
    for qid, params in c.nosearch_calls:
        assert "tools" not in params
        assert params["system"] == search.SEARCH_SYSTEM_INSTRUCTIONS + search.NOSEARCH_ADDENDUM
    for qid, params in c.search_calls:
        assert params["system"] == search.SEARCH_SYSTEM_INSTRUCTIONS and "tools" in params


def test_nosearch_arm_is_local_only(monkeypatch, rows):
    _install(monkeypatch, rows)
    raw = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw)))
    run = _run_dir()
    resp = json.loads((run / "nosearch_responses.json").read_text())
    assert resp["arm"] == "nosearch_medium" and set(resp["texts"]) == {"ds-1", "ds-2"}
    fc = json.loads((run / "nosearch_forecasts.json").read_text())
    assert {(f["id"], f["resolution_date"]) for f in fc["forecasts"]} == {
        ("ds-1", "2027-01-08"), ("ds-1", "2027-02-01"), ("ds-2", "2027-01-08")}
    hist = pipeline.load_history(cli.NOSEARCH_HISTORY_PATH)
    assert {e.id for e in hist} == {"ds-1", "ds-2"}
    # never an FRI file: the only forecast files are the raw input and the one search file
    files = sorted(str(p) for p in cli.OUT_DIR.rglob("*.json"))
    assert files == sorted([str(raw), str(cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json")])
    assert not any("nosearch" in f for f in files)
    assert cli.NOSEARCH_HISTORY_PATH != cli.SEARCH_HISTORY_PATH


def test_nosearch_arm_can_be_turned_off_and_defaults_off_for_all(monkeypatch, rows):
    c = _install(monkeypatch, rows)
    raw = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw), nosearch_arm=False))
    assert c.nosearch_calls == []
    assert not (_run_dir() / "nosearch_responses.json").exists()


def test_nosearch_arm_allowed_in_pilot_when_asked(monkeypatch, rows):
    c = _install(monkeypatch, rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", pilot=2, nosearch_arm=True))
    run = next(cli.RUNS_DIR.glob("*-search-pilot-*"))
    assert (run / "nosearch_responses.json").exists() and len(c.nosearch_calls) == 2
    assert not cli.OUT_DIR.exists() or not list(cli.OUT_DIR.rglob("*.json"))
    # off by default in a pilot
    c2 = _install(monkeypatch, rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", pilot=2))
    assert c2.nosearch_calls == []


def test_nosearch_failure_does_not_block_search_file(monkeypatch, rows, capsys):
    _install(monkeypatch, rows)
    raw = _raw_file(rows)

    def boom(*a, **k):
        raise RuntimeError("control batch died")

    monkeypatch.setattr(cli, "_run_nosearch_arm", boom)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw)))
    assert (cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json").exists()
    assert "no-search arm failed" in capsys.readouterr().err


def test_nosearch_parse_failures_reported_not_blocking(monkeypatch, rows):
    c = _install(monkeypatch, rows)
    orig = c.messages.create

    def create(**params):
        m = orig(**params)
        if "tools" not in params:
            m.content = [SimpleNamespace(type="text", text="not json")]
        return m

    monkeypatch.setattr(c.messages, "create", staticmethod(create))
    raw = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw)))
    u = json.loads((_run_dir() / "usage.json").read_text())
    assert u["nosearch_medium"]["failures"] == 2
    assert (cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json").exists()
    assert not (cli.NOSEARCH_HISTORY_PATH.exists() and pipeline.load_history(cli.NOSEARCH_HISTORY_PATH))


def test_ceiling_includes_both_batches(monkeypatch, rows, capsys):
    model = get_model(MODEL)
    sel = [r for r in rows if r.kind == "dataset"]
    e_s = search.estimate_search_cost(sel, model, 2, False)
    e_n = estimate_cost(sel, model, False)
    assert e_n.ceiling_usd > 0
    raw = _raw_file(rows)
    between = e_s.ceiling_usd + e_n.ceiling_usd / 2
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args(kinds="dataset", fill_from=str(raw), max_usd=between))
    assert e.value.code == 2 and "exceeds --max-usd" in capsys.readouterr().err
    # without the control the same cap passes; with it and a roomy cap, usage.json shows both
    cli.cmd_search(_args(kinds="dataset", fill_from=str(raw), max_usd=between, nosearch_arm=False))
    cli.cmd_search(_args(kinds="dataset", fill_from=str(raw), max_usd=e_s.ceiling_usd + e_n.ceiling_usd + 0.01))
    u = json.loads(sorted(cli.RUNS_DIR.glob("*-search-2*"))[-1].joinpath("usage.json").read_text())
    assert u["ceiling_usd"] == pytest.approx(e_s.ceiling_usd + e_n.ceiling_usd)
    assert u["search_ceiling_usd"] == pytest.approx(e_s.ceiling_usd)
    assert u["nosearch_medium"]["ceiling_usd"] == pytest.approx(e_n.ceiling_usd)
    assert "actual_usd" in u["nosearch_medium"] and "total_actual_usd" in u


def test_nosearch_ceiling_has_no_search_allowance(rows):
    model = get_model(MODEL)
    e_n = search.estimate_nosearch_cost(rows, model, True)
    assert e_n == estimate_cost(rows, model, True)
    assert e_n.ceiling_usd < search.estimate_search_cost(rows, model, 1, True).ceiling_usd


def test_usage_json_nosearch_actual_in_real_run(monkeypatch, rows):
    _install(monkeypatch, rows)
    raw = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw)))
    u = json.loads((_run_dir() / "usage.json").read_text())
    ns = u["nosearch_medium"]
    assert ns["questions"] == 2 and ns["input_tokens"] == 200 and ns["output_tokens"] == 100
    assert u["total_actual_usd"] == pytest.approx(u["actual_usd"] + ns["actual_usd"])
    assert u["web_search_requests"] == 2  # the control's calls add no searches


# ---- search-failure detection -------------------------------------------------------------


def test_extract_search_log_counts_results_errors_and_code_errors():
    blocks = [
        SimpleNamespace(type="server_tool_use", name="web_search", input={"query": "a"}),
        SimpleNamespace(type="web_search_tool_result", content=[
            SimpleNamespace(url="u1", title="t", page_age=None),
            SimpleNamespace(url="u2", title="t", page_age=None)]),
        SimpleNamespace(type="server_tool_use", name="web_search", input={"query": "b"}),
        SimpleNamespace(type="web_search_tool_result",
                        content=SimpleNamespace(type="web_search_tool_result_error", error_code="too_many_requests")),
        SimpleNamespace(type="server_tool_use", name="code_execution", input={"code": "x"}),
        SimpleNamespace(type="code_execution_tool_result",
                        content=SimpleNamespace(type="code_execution_tool_result_error", error_code="unavailable")),
        SimpleNamespace(type="code_execution_tool_result",
                        content=SimpleNamespace(type="code_execution_result", return_code=1,
                                                stderr="Traceback boom", stdout="", content=[])),
        SimpleNamespace(type="code_execution_tool_result",
                        content=SimpleNamespace(type="code_execution_result", return_code=0,
                                                stderr="", stdout="ok", content=[])),
        SimpleNamespace(type="text", text="final"),
    ]
    log = search.extract_search_log(_msg(blocks))
    assert log["queries"] == ["a", "b"]
    assert log["n_result_blocks"] == 2 and log["n_results"] == 2
    assert log["errors"] == ["too_many_requests"]
    assert log["code_errors"] == ["unavailable", "return_code=1: Traceback boom"]


def test_search_failure_stats_counts():
    usage = {"a": {"web_search_requests": 2}, "b": {"web_search_requests": 1},
             "c": {"web_search_requests": 0}, "d": {"web_search_requests": 3}}
    log = {
        "a": {"queries": ["q"], "n_results": 5, "errors": [], "code_errors": []},
        "b": {"queries": ["q"], "n_results": 0, "errors": ["unavailable"], "code_errors": ["unavailable"]},
        "c": {"queries": [], "n_results": 0, "errors": [], "code_errors": []},
        # d: usage says it searched, nothing logged at all -> failed
    }
    st = search.search_failure_stats(["a", "b", "c", "d"], usage, log)
    assert st["questions_with_searches"] == 3 and st["questions_zero_searches"] == 1
    assert st["questions_failed_searches"] == 2 and st["failed_search_qids"] == ["b", "d"]
    assert st["total_search_results"] == 5 and st["search_tool_errors"] == 1
    assert st["code_execution_errors"] == 1
    assert search.too_many_failed_searches(st)  # 2 of 3
    ok = search.search_failure_stats(["a"], usage, log)
    assert not search.too_many_failed_searches(ok)


def test_threshold_is_strictly_more_than_25_percent():
    four = lambda n_fail: {"questions_with_searches": 4, "questions_failed_searches": n_fail}  # noqa: E731
    assert not search.too_many_failed_searches(four(1))  # exactly 25%
    assert search.too_many_failed_searches(four(2))
    assert not search.too_many_failed_searches({"questions_with_searches": 0, "questions_failed_searches": 0})


def test_run_prints_and_writes_search_health(monkeypatch, rows, capsys):
    _install(monkeypatch, rows, fail_results={"mkt-1"})  # 1 of 4 searched questions failed: 25%
    cli.cmd_search(_args(dry_run=False))
    out = capsys.readouterr().out
    assert "Search health: 4 questions with searches, 0 with zero searches, 1 with failed searches" in out
    u = json.loads((_run_dir() / "usage.json").read_text())
    assert u["questions_with_searches"] == 4 and u["questions_zero_searches"] == 0
    assert u["questions_failed_searches"] == 1 and u["total_search_results"] == 3
    assert (cli.OUT_DIR / "search").exists()


@pytest.mark.parametrize("error_object", [False, True])
def test_more_than_25_percent_failed_searches_refused(monkeypatch, rows, capsys, error_object):
    _install(monkeypatch, rows, fail_results={"mkt-1", "ds-1"}, error_object=error_object)
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args(dry_run=False))
    assert e.value.code == 2
    assert "searches failed on 2 of 4 questions" in capsys.readouterr().err
    assert not (cli.OUT_DIR / "search").exists()
    assert not (cli.RUNS_DIR / "history_search.jsonl").exists()
    assert json.loads((_run_dir() / "failed_searches.json").read_text()) == ["mkt-1", "ds-1"]
    # the paid replies stay on disk, and --allow-failures writes the file
    assert (_run_dir() / "raw_responses.json").exists()
    cli.cmd_search(_args(dry_run=False, allow_failures=True))
    assert (cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json").exists()


def test_failed_search_refusal_skips_the_nosearch_arm_spend(monkeypatch, rows):
    c = _install(monkeypatch, rows, fail_results={"ds-1", "ds-2"})
    raw = _raw_file(rows)
    with pytest.raises(SystemExit):
        cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(raw)))
    assert c.nosearch_calls == [] and not (cli.OUT_DIR / "search").exists()


def test_failed_searches_not_refused_in_pilot(monkeypatch, rows):
    _install(monkeypatch, rows, fail_results={"mkt-1", "ds-1", "ds-2", "mkt-2"})
    cli.cmd_search(_args(dry_run=False, pilot=4))
    rep = (next(cli.RUNS_DIR.glob("*-search-pilot-*")) / "report.md").read_text()
    assert "questions with failed searches: 4" in rep


# ---- `fbe live` refuses a search batch whatever the count ---------------------------------


def _live_args(**over):
    base = dict(
        model=MODEL, date=DATE, org="Example Org", max_usd=1000.0, seed=1, no_batch=False,
        dry_run=False, allow_failures=False, resume_batch="msgbatch_x", from_raw=None,
        public_arm="raw", anon_org=ANON, anon_slug=None,
    )
    base.update(over)
    return Namespace(**base)


def _results(msgs):
    return [SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="succeeded", message=m))
            for cid, m in msgs.items()]


def _resume_client(monkeypatch, rows, n_search):
    specs = build_call_specs(rows)
    msgs = {}
    for i, s in enumerate(specs):
        text = stub_response_text(s)
        if i < n_search:
            msgs[f"q{i:05d}"] = _msg(_blocks(text))
        else:
            msgs[f"q{i:05d}"] = _msg([SimpleNamespace(type="text", text=text)], searches=None)
    res = _results(msgs)

    class B:
        processing_status = "ended"
        id = "msgbatch_x"

    class C:
        class messages:
            class batches:
                retrieve = staticmethod(lambda bid: B)
                results = staticmethod(lambda bid: res)

    monkeypatch.setattr(cli, "_get_client", lambda: C)
    monkeypatch.setattr(pipeline, "public_base_rates", lambda *a, **k: {})


@pytest.mark.parametrize("allow", [False, True])
def test_live_refuses_when_only_one_reply_used_search(monkeypatch, rows, capsys, allow):
    _resume_client(monkeypatch, rows, n_search=1)  # 1 of 4 used search: 25% (and 1 of 100 below)
    with pytest.raises(SystemExit) as e:
        cli.cmd_live(_live_args(allow_failures=allow))
    assert e.value.code == 2
    assert batch_mod.NON_SEARCH_BATCH_ERROR in capsys.readouterr().err
    assert not (cli.OUT_DIR.exists() and list(cli.OUT_DIR.rglob("*.json")))
    assert not (cli.RUNS_DIR / "history.jsonl").exists()
    assert not list(cli.RUNS_DIR.glob("*/raw_responses.json"))  # never saved as a live run


def test_one_of_100_is_refused_regardless_of_the_2_percent_threshold(rows):
    specs = build_call_specs(rows)
    base = specs[0]
    import dataclasses
    many = [dataclasses.replace(base, qid=f"x{i}") for i in range(100)]
    msgs = {f"q{i:05d}": _msg([SimpleNamespace(type="text", text=stub_response_text(s))], searches=None)
            for i, s in enumerate(many)}
    msgs["q00007"] = _msg(_blocks(stub_response_text(many[7])))
    out = batch_mod.results_to_outcome(
        _results(msgs), {s.qid for s in many}, batch_mod.build_custom_id_map(many), server_tools=False)
    assert batch_mod.search_batch_error_count(out) == 1
    _, n_fail, _ = pipeline.forecast_specs(many, out.texts, out.errors)
    assert cli._failure_rate(n_fail, 100) <= cli.MAX_FAILURE_RATE  # the old gate would let it through
    with pytest.raises(SystemExit) as e:
        cli._refuse_if_search_batch(out)
    assert e.value.code == 2


def test_marker_is_one_shared_constant():
    assert batch_mod.NON_SEARCH_BATCH_ERROR == "server tool use in a non-search batch"
    src = Path(batch_mod.__file__).read_text()
    assert src.count('"server tool use in a non-search batch"') == 1
    assert "server tool use in a non-search batch" not in Path(cli.__file__).read_text().replace(
        "NON_SEARCH_BATCH_ERROR", "")


def test_live_without_search_replies_is_not_refused(monkeypatch, rows):
    _resume_client(monkeypatch, rows, n_search=0)
    cli.cmd_live(_live_args())
    assert list(cli.OUT_DIR.glob(f"{DATE}.*.1.json"))
