"""The web-search arm (`fbe search`): request shape, leak guard, response handling, cost and
output placement. Offline, $0: stub clients and messages only."""
import json
from argparse import Namespace
from types import SimpleNamespace

import pytest

import fbe.cli as cli
import fbe.pipeline as pipeline
import fbe.search as search
from fbe import batch as batch_mod
from fbe import writer
from fbe.cost import CostCapExceededError, enforce_cap, estimate_cost
from fbe.data import normalize_question_set
from fbe.forecast import SYSTEM_INSTRUCTIONS, build_call_specs, build_prompt, build_request_params, output_schema
from fbe.models import get_model

DATE = "2027-01-01"
ANON = "Anonymous 999"
MODEL = "claude-haiku-4-5"


@pytest.fixture(autouse=True)
def _offline(monkeypatch, question_set, resolution_set, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_question_set", lambda d, **kw: question_set)
    monkeypatch.setattr(pipeline, "load_resolution_set", lambda d, **kw: resolution_set)
    monkeypatch.setattr(search, "utc_today", lambda: __import__("datetime").date.fromisoformat(DATE))


def _args(**over):
    base = dict(
        model=MODEL, date=DATE, anon_org=ANON, anon_slug=None, max_usd=1000.0,
        max_searches=2, pilot=None, seed=1, no_batch=False, dry_run=True,
        allow_failures=False, resume_batch=None,
    )
    base.update(over)
    return Namespace(**base)


@pytest.fixture
def specs(question_set):
    rows, _ = normalize_question_set(question_set)
    return rows, build_call_specs(rows)


# ---- request shape ------------------------------------------------------------------------


def test_search_request_has_tool_and_search_instructions(specs):
    _, sp = specs
    model = get_model(MODEL)
    for spec in sp:
        p = search.build_search_request_params(spec, model, max_searches=3)
        assert p["tools"] == [{"type": "web_search_20260209", "name": "web_search", "max_uses": 3,
                               "allowed_callers": ["direct"]}]
        assert p["system"] == search.SEARCH_SYSTEM_INSTRUCTIONS
        assert "run at least one web search" in p["system"]
        assert "no access to any tool" not in p["system"]
        assert p["messages"][0]["content"] == build_prompt(spec)
        assert p["output_config"]["format"]["schema"] == output_schema(spec)
        assert all(t["type"] != "code_execution_20250825" and "code_execution" not in t["type"] for t in p["tools"])


def test_raw_and_backtest_requests_have_no_tools(specs):
    _, sp = specs
    for model_id in ("claude-haiku-4-5", "claude-sonnet-5", "claude-opus-5-5"):
        for spec in sp:
            p = build_request_params(spec, get_model(model_id))
            assert "tools" not in p
            assert p["system"] == SYSTEM_INSTRUCTIONS


def test_batch_requests_use_given_builder(specs):
    _, sp = specs
    reqs, _ = batch_mod.create_batch_requests(sp, get_model(MODEL), search.params_builder(2))
    assert all(r["params"]["tools"][0]["max_uses"] == 2 for r in reqs)
    reqs, _ = batch_mod.create_batch_requests(sp, get_model(MODEL))
    assert all("tools" not in r["params"] for r in reqs)


# ---- leak guard ---------------------------------------------------------------------------


def test_past_date_refused_for_non_pilot(monkeypatch, capsys):
    monkeypatch.setattr(search, "utc_today", lambda: __import__("datetime").date(2027, 1, 2))

    def boom(*a, **k):
        raise AssertionError("work started before the date guard")

    monkeypatch.setattr(cli, "load_question_set", boom)
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args())
    assert e.value.code == 2
    assert "REFUSED" in capsys.readouterr().err


def test_today_allowed_and_pilot_allowed_on_past_date(monkeypatch):
    cli.cmd_search(_args())
    monkeypatch.setattr(search, "utc_today", lambda: __import__("datetime").date(2027, 6, 1))
    cli.cmd_search(_args(pilot=2))


def test_anon_org_required_before_any_work(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_question_set", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    for bad in (None, "", " Anonymous 999", "Team X"):
        with pytest.raises(SystemExit) as e:
            cli.cmd_search(_args(anon_org=bad))
        assert e.value.code == 2


# ---- pilot --------------------------------------------------------------------------------


def test_pilot_writes_no_forecast_file_and_no_history(capsys):
    cli.cmd_search(_args(pilot=3))
    assert not (cli.OUT_DIR).exists()
    assert not list(cli.RUNS_DIR.glob("history*"))
    run = next(cli.RUNS_DIR.glob("*-search-pilot-*"))
    for name in ("raw_responses.json", "usage.json", "search_log.json", "report.md"):
        assert (run / name).exists()
    out = capsys.readouterr().out
    for needle in ("questions:", "total searches:", "searches per question:", "input tokens:",
                   "output tokens:", "actual cost USD:", "cost per question USD:",
                   "projected full-set cost USD:", "pause_turn stops:", "failures:"):
        assert needle in out


def test_pilot_sample_is_deterministic_and_stratified(specs):
    rows, _ = specs
    a = search.pilot_rows(rows, 2, seed=5)
    b = search.pilot_rows(rows, 2, seed=5)
    assert a == b
    kinds = {r.kind for r in a}
    assert kinds == {"market", "dataset"}


# ---- response handling --------------------------------------------------------------------


def _msg(blocks, stop_reason="end_turn", searches=1):
    return SimpleNamespace(
        content=blocks, stop_reason=stop_reason,
        usage=SimpleNamespace(
            input_tokens=100, output_tokens=50,
            server_tool_use=SimpleNamespace(web_search_requests=searches),
        ),
    )


def _blocks(final='{"probability": 0.3, "reasoning": "x"}', result_content=None):
    if result_content is None:
        result_content = [
            SimpleNamespace(type="web_search_result", url="https://a.example/1", title="t", page_age="2 days ago"),
            SimpleNamespace(type="web_search_result", url="https://a.example/2", title="u", page_age=None),
        ]
    return [
        SimpleNamespace(type="text", text="Let me search."),
        SimpleNamespace(type="server_tool_use", id="s1", name="web_search", input={"query": "q one"}),
        SimpleNamespace(type="web_search_tool_result", tool_use_id="s1", content=result_content),
        SimpleNamespace(type="text", text=final),
    ]


def _results(msgs):
    return [
        SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="succeeded", message=m))
        for cid, m in msgs.items()
    ]


def test_final_text_parsed_and_search_blocks_ignored():
    out = batch_mod.results_to_outcome(
        _results({"q00000": _msg(_blocks())}), {"q1"}, {"q00000": "q1"}, server_tools=True
    )
    assert out.texts == {"q1": '{"probability": 0.3, "reasoning": "x"}'}
    assert out.errors == {}
    log = out.search_log["q1"]
    assert log["queries"] == ["q one"]
    assert [r["url"] for r in log["results"]] == ["https://a.example/1", "https://a.example/2"]
    assert log["results"][0]["page_age"] == "2 days ago" and log["results"][1]["page_age"] is None
    assert out.usage["q1"]["web_search_requests"] == 1


@pytest.mark.parametrize("reason", ["pause_turn", "refusal", "max_tokens"])
def test_failing_stop_reasons_are_failures(reason):
    out = batch_mod.results_to_outcome(
        _results({"q00000": _msg(_blocks(), stop_reason=reason)}), {"q1"}, {"q00000": "q1"},
        server_tools=True,
    )
    assert out.errors == {"q1": f"stop_reason={reason}"} and out.texts == {}


def test_pause_turn_not_a_failure_without_server_tools():
    out = batch_mod.results_to_outcome(
        _results({"q00000": _msg([SimpleNamespace(type="text", text="{}")], stop_reason="pause_turn", searches=0)}),
        {"q1"}, {"q00000": "q1"},
    )
    assert "q1" in out.texts


def test_pause_turn_counts_toward_mass_failure(specs):
    _, sp = specs
    out = batch_mod.BatchOutcome(errors={s.qid: "stop_reason=pause_turn" for s in sp})
    _, n_fail, reasons = pipeline.forecast_specs(sp, out.texts, out.errors)
    assert n_fail == len(sp) and cli._failure_rate(n_fail, len(sp)) > cli.MAX_FAILURE_RATE
    assert set(reasons.values()) == {"stop_reason=pause_turn"}


def test_error_object_search_result_is_logged_not_raised():
    err = SimpleNamespace(type="web_search_tool_result_error", error_code="max_uses_exceeded")
    out = batch_mod.results_to_outcome(
        _results({"q00000": _msg(_blocks(result_content=err), searches=0)}),
        {"q1"}, {"q00000": "q1"}, server_tools=True,
    )
    assert out.search_log["q1"]["errors"] == ["max_uses_exceeded"]
    assert out.search_log["q1"]["results"] == []
    assert "q1" in out.texts


def test_sync_path_uses_server_tools(specs):
    _, sp = specs
    calls = []

    class C:
        class messages:
            @staticmethod
            def create(**params):
                calls.append(params)
                return _msg(_blocks())

    out = batch_mod.run_sync(
        C, sp[:1], get_model(MODEL), build_params=search.params_builder(2), server_tools=True
    )
    assert calls[0]["tools"][0]["max_uses"] == 2
    assert out.search_log[sp[0].qid]["queries"] == ["q one"]


def test_usage_without_server_tool_use_keeps_two_keys_and_missing_is_zero():
    m = SimpleNamespace(content=[], usage=SimpleNamespace(input_tokens=1, output_tokens=2))
    assert batch_mod._usage_dict(m) == {"input_tokens": 1, "output_tokens": 2}
    assert search.search_count({"input_tokens": 1}) == 0
    m2 = SimpleNamespace(content=[], usage=SimpleNamespace(input_tokens=1, output_tokens=2, server_tool_use=None))
    assert "web_search_requests" not in batch_mod._usage_dict(m2)


# ---- cost ---------------------------------------------------------------------------------


@pytest.mark.parametrize("use_batch", [True, False])
def test_ceiling_includes_search_fee_and_allowance_and_cap_refuses(specs, use_batch):
    rows, _ = specs
    model = get_model(MODEL)
    base = estimate_cost(rows, model, use_batch)
    est = search.estimate_search_cost(rows, model, 2, use_batch)
    price_in = model.batch_price_in() if use_batch else model.price_in_per_mtok
    n = base.n_calls
    expected = base.ceiling_usd + n * 2 * 0.01 + n * 2 * search.SEARCH_RESULT_TOKENS_PER_SEARCH * price_in / 1e6
    assert est.ceiling_usd == pytest.approx(expected)
    assert search.SEARCH_RESULT_TOKENS_PER_SEARCH == 60_000
    enforce_cap(est, est.ceiling_usd + 0.01)
    with pytest.raises(CostCapExceededError):
        enforce_cap(est, est.ceiling_usd - 0.01)


def test_cli_refuses_above_cap(capsys):
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args(max_usd=0.0001))
    assert e.value.code == 2 and "REFUSED" in capsys.readouterr().err
    assert not cli.RUNS_DIR.exists()


def test_actual_cost_adds_a_cent_per_search():
    model = get_model(MODEL)
    usage = {"a": {"input_tokens": 1_000_000, "output_tokens": 0, "web_search_requests": 3},
             "b": {"input_tokens": 0, "output_tokens": 0}}
    c = search.actual_search_cost(usage, model, use_batch=False)
    assert c["web_search_requests"] == 3
    assert c["search_fee_usd"] == pytest.approx(0.03)
    assert c["token_usd"] == pytest.approx(model.price_in_per_mtok)
    assert c["actual_usd"] == pytest.approx(model.price_in_per_mtok + 0.03)


def test_usage_json_has_searches_and_fee_separately():
    cli.cmd_search(_args(pilot=2))
    run = next(cli.RUNS_DIR.glob("*-search-pilot-*"))
    u = json.loads((run / "usage.json").read_text())
    assert {"web_search_requests", "search_fee_usd", "token_usd", "actual_usd"} <= set(u)


# ---- output -------------------------------------------------------------------------------


def test_non_pilot_output_is_file_two_in_search_dir_dryrun():
    cli.cmd_search(_args())
    path = cli.OUT_DIR / cli.DRYRUN_OUT_SUBDIR / "search" / f"{DATE}.anonymous-999.2.json"
    d = json.loads(path.read_text())
    assert d["model"] == f"{MODEL} (search)"
    assert d["organization"] == ANON and d["model_organization"] == ANON
    writer.validate_file(path)
    assert not list(cli.OUT_DIR.glob(f"{DATE}.*"))  # nothing beside fbe live's files


def test_real_run_writes_out_search_and_search_history_only(monkeypatch):
    # a non-dry-run with a stub client: one batch-free sync call per question
    rows, _ = normalize_question_set(json.loads(
        (__import__("pathlib").Path(__file__).parent / "fixtures" / "question_set_sample.json").read_text()))
    sp = build_call_specs(rows)
    by_prompt = {build_prompt(s): s for s in sp}

    class C:
        class messages:
            @staticmethod
            def create(**params):
                from fbe.forecast import stub_response_text
                spec = by_prompt[params["messages"][0]["content"]]
                return _msg(_blocks(final=stub_response_text(spec)))

    monkeypatch.setattr(cli, "_get_client", lambda: C)
    cli.cmd_search(_args(dry_run=False, no_batch=True))
    path = cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json"
    assert path.exists()
    assert not (cli.OUT_DIR / f"{DATE}.anonymous-999.2.json").exists()
    assert (cli.RUNS_DIR / "history_search.jsonl").exists()
    assert not (cli.RUNS_DIR / "history.jsonl").exists()
    run = next(cli.RUNS_DIR.glob("*-search-2*"))
    assert json.loads((run / "search_log.json").read_text())


def test_dry_run_history_is_separate_file():
    cli.cmd_search(_args())
    assert (cli.RUNS_DIR / "history_search.dryrun.jsonl").exists()
    assert not (cli.RUNS_DIR / "history.jsonl").exists()
    assert not (cli.RUNS_DIR / "history.dryrun.jsonl").exists()


def test_live_public_arm_choices_unchanged():
    p = cli.build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["live", "--model", "m", "--date", DATE, "--org", "O", "--max-usd", "1",
                      "--public-arm", "search"])
    a = p.parse_args(["search", "--date", DATE, "--anon-org", ANON, "--max-usd", "1"])
    assert a.max_searches == 2 and a.pilot is None


def test_search_requests_send_medium_effort_raw_keeps_default(specs):
    _, sp = specs
    for model_id in ("claude-sonnet-5", "claude-opus-5-5"):
        m = get_model(model_id)
        assert search.build_search_request_params(sp[0], m)["output_config"]["effort"] == "medium"
        assert search.SEARCH_EFFORT == "medium"
    opus = get_model("claude-opus-5-5")
    assert build_request_params(sp[0], opus)["output_config"]["effort"] == opus.default_effort == "low"


def test_only_web_search_tool_use_is_logged_and_code_results_ignored():
    blocks = [
        SimpleNamespace(type="thinking", thinking="..."),
        SimpleNamespace(type="server_tool_use", name="web_search", input={"query": "real"}),
        SimpleNamespace(type="server_tool_use", name="code_execution", input={"code": "x"}),
        SimpleNamespace(type="web_search_tool_result", content=[]),
        SimpleNamespace(type="code_execution_tool_result", content=SimpleNamespace()),
        SimpleNamespace(type="text", text="mid"),
        SimpleNamespace(type="text", text='{"probability": 0.2, "reasoning": "r"}'),
    ]
    log = search.extract_search_log(_msg(blocks))
    assert log["queries"] == ["real"] and log["errors"] == []
    assert search.extract_final_text(_msg(blocks)) == '{"probability": 0.2, "reasoning": "r"}'


def test_live_from_raw_refuses_a_search_run_and_writes_nothing(capsys):
    cli.cmd_search(_args())
    run = next(cli.RUNS_DIR.glob("*-search-2*"))
    assert json.loads((run / "raw_responses.json").read_text())["arm"] == "search"
    live = Namespace(
        model=MODEL, date=DATE, org="Owen Carlsen", max_usd=1000.0, seed=1, no_batch=False,
        dry_run=True, allow_failures=False, resume_batch=None, from_raw=str(run),
        public_arm="raw", anon_org=ANON, anon_slug=None,
    )
    with pytest.raises(SystemExit) as e:
        cli.cmd_live(live)
    assert e.value.code == 2 and "REFUSED" in capsys.readouterr().err
    assert not (cli.OUT_DIR / cli.DRYRUN_OUT_SUBDIR / f"{DATE}.OwenCarlsen.1.json").exists()
    assert not (cli.RUNS_DIR / "history.dryrun.jsonl").exists()
    # (cmd_live creates its empty run dir before loading; no file may be written anywhere)
    live_files = [p for p in cli.RUNS_DIR.rglob("*") if p.is_file() and "-live-" in str(p)]
    assert live_files == [] and not (cli.RUNS_DIR / "history.jsonl").exists()
    assert not list(cli.OUT_DIR.glob(f"{DATE}.*"))
    assert not list((cli.OUT_DIR / cli.DRYRUN_OUT_SUBDIR).glob(f"{DATE}.*"))


def test_old_run_dir_without_arm_still_loads(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    (d / "raw_responses.json").write_text(json.dumps(
        {"dry_run": True, "model_id": MODEL, "due_date": DATE, "texts": {"a": "t"}}))
    assert cli._load_raw_outcome(d, True, MODEL, DATE).texts == {"a": "t"}


def test_search_parser_has_no_from_raw():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["search", "--date", DATE, "--anon-org", ANON,
                                       "--max-usd", "1", "--from-raw", "x"])


def _real_run(monkeypatch, searches):
    rows, _ = normalize_question_set(json.loads(
        (__import__("pathlib").Path(__file__).parent / "fixtures" / "question_set_sample.json").read_text()))
    by_prompt = {build_prompt(s): s for s in build_call_specs(rows)}

    class C:
        class messages:
            @staticmethod
            def create(**params):
                from fbe.forecast import stub_response_text
                spec = by_prompt[params["messages"][0]["content"]]
                return _msg(_blocks(final=stub_response_text(spec)), searches=searches)

    monkeypatch.setattr(cli, "_get_client", lambda: C)


def test_zero_searches_refuses_unless_allow_failures(monkeypatch, capsys):
    _real_run(monkeypatch, searches=0)
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args(dry_run=False, no_batch=True))
    assert e.value.code == 2 and "no web search" in capsys.readouterr().err
    assert not (cli.OUT_DIR / "search").exists()
    assert not (cli.RUNS_DIR / "history_search.jsonl").exists()
    cli.cmd_search(_args(dry_run=False, no_batch=True, allow_failures=True))
    assert (cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json").exists()


def test_non_pilot_prints_search_summary(monkeypatch, capsys):
    _real_run(monkeypatch, searches=1)
    cli.cmd_search(_args(dry_run=False, no_batch=True))
    out = capsys.readouterr().out
    assert "questions with zero searches" in out and "search tool errors" in out


def test_pilot_report_prints_max_input_and_allowance(monkeypatch, capsys):
    _real_run(monkeypatch, searches=1)
    cli.cmd_search(_args(dry_run=False, no_batch=True, pilot=2))
    out = capsys.readouterr().out
    assert "max per-question input tokens: 100" in out and "ceiling assumed" in out
    assert "EXCEEDED" not in out


def test_input_allowance_flags_exceeded(specs):
    _, sp = specs
    assert search.input_allowance(sp[0], 2) > 2 * search.SEARCH_RESULT_TOKENS_PER_SEARCH


def test_pilot_flags_input_over_allowance(monkeypatch, capsys):
    _real_run(monkeypatch, searches=1)
    orig = batch_mod._usage_dict
    monkeypatch.setattr(batch_mod, "_usage_dict", lambda m: {**orig(m), "input_tokens": 10_000_000})
    cli.cmd_search(_args(dry_run=False, no_batch=True, pilot=2))
    assert "EXCEEDED the allowance" in capsys.readouterr().out


def test_live_resume_of_a_search_batch_is_refused(monkeypatch, capsys):
    rows, _ = normalize_question_set(json.loads(
        (__import__("pathlib").Path(__file__).parent / "fixtures" / "question_set_sample.json").read_text()))
    sp = build_call_specs(rows)
    from fbe.forecast import stub_response_text

    def pilot_shaped(spec):  # server_tool_use + web_search_tool_result + ONE text block
        return _blocks(final=stub_response_text(spec))[1:]

    results = _results({f"q{i:05d}": _msg(pilot_shaped(s), searches=2)
                        for i, s in enumerate(sp)})

    class B:
        processing_status = "ended"
        id = "msgbatch_x"

    class C:
        class messages:
            class batches:
                retrieve = staticmethod(lambda bid: B)
                results = staticmethod(lambda bid: results)

    monkeypatch.setattr(cli, "_get_client", lambda: C)
    monkeypatch.setattr(pipeline, "public_base_rates", lambda *a, **k: {})
    live = Namespace(
        model=MODEL, date=DATE, org="Owen Carlsen", max_usd=1000.0, seed=1, no_batch=False,
        dry_run=False, allow_failures=False, resume_batch="msgbatch_x", from_raw=None,
        public_arm="raw", anon_org=ANON, anon_slug=None,
    )
    with pytest.raises(SystemExit) as e:
        cli.cmd_live(live)
    assert e.value.code == 2 and "REFUSED" in capsys.readouterr().err
    assert not list(cli.OUT_DIR.rglob("*.json")) if cli.OUT_DIR.exists() else True
    assert not (cli.RUNS_DIR / "history.jsonl").exists()
