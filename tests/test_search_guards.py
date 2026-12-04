"""Guards on `fbe search`: --fill-from provenance, resume flag pairing, the no-search resume's
search-batch check, history consistency, and the failed-search rule. Offline, $0."""
import json
from pathlib import Path

import pytest

import fbe.cli as cli
import fbe.search as search
from fbe import batch as batch_mod
from fbe.forecast import build_call_specs, stub_response_text
from tests.test_search_dataset import (  # noqa: F401  (fixtures used via autouse import)
    ANON, DATE, MODEL, QSET_NAME, _args, _blocks, _boom_client, _install, _msg, _offline,
    _raw_file, _results, _run_dir, rows,
)
from types import SimpleNamespace


def _refused(capsys, fragment):
    err = capsys.readouterr().err
    assert "REFUSED" in err and fragment in err


# ---- N1 ------------------------------------------------------------------------------------


def test_fill_from_under_dryrun_dir_refused_when_not_dry_run(monkeypatch, rows, capsys):
    _boom_client(monkeypatch)
    p = _raw_file(rows, path=cli.OUT_DIR / cli.DRYRUN_OUT_SUBDIR / "x" / f"{DATE}.Example-Org.1.json")
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(p)))
    assert e.value.code == 2
    _refused(capsys, "dry-run output directory")
    assert not cli.RUNS_DIR.exists() or not list(cli.RUNS_DIR.glob("*-search-*"))


def test_fill_from_dryrun_path_allowed_in_dry_run(rows):
    p = _raw_file(rows, path=cli.OUT_DIR / cli.DRYRUN_OUT_SUBDIR / f"{DATE}.Example-Org.1.json")
    cli.cmd_search(_args(dry_run=True, kinds="dataset", fill_from=str(p)))


def test_fill_from_wrong_model_refused(monkeypatch, rows, capsys):
    _boom_client(monkeypatch)
    p = _raw_file(rows)  # model is f"{MODEL} (raw)"
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args(dry_run=False, model="claude-opus-5-5", kinds="dataset", fill_from=str(p)))
    assert e.value.code == 2
    _refused(capsys, "must be exactly 'claude-opus-5-5 (raw)'")


def test_fill_from_happy_path(monkeypatch, rows):
    _install(monkeypatch, rows)
    p = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(p)))
    assert (cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json").exists()


# ---- N2 ------------------------------------------------------------------------------------


def test_resume_nosearch_without_resume_batch_refused(monkeypatch, rows, capsys):
    _boom_client(monkeypatch)
    p = _raw_file(rows)
    with pytest.raises(SystemExit) as e:
        cli.cmd_search(_args(dry_run=False, kinds="dataset", fill_from=str(p),
                             resume_nosearch_batch="msgbatch_ns"))
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "REFUSED" in err and "pass both ids" in err and "nosearch/batch_id.txt" in err and "batch_id.txt (search)" in err
    assert not cli.RUNS_DIR.exists() or not list(cli.RUNS_DIR.glob("*-search-*"))


def test_docs_state_the_utc_date_guard():
    t = (Path(__file__).parent.parent / "docs" / "commands.md").read_text()
    assert "refused after the due date" in " ".join(t.split()) and "UTC" in t


# ---- N3 ------------------------------------------------------------------------------------


def test_nosearch_resume_of_a_search_batch_is_refused_and_search_file_survives(monkeypatch, rows, capsys):
    specs = build_call_specs([r for r in rows if r.kind == "dataset"])
    msgs = {f"q{i:05d}": _msg(_blocks(stub_response_text(s))) for i, s in enumerate(specs)}
    res = _results(msgs)
    c = _install(monkeypatch, rows)

    class B:
        processing_status = "ended"

    class Batches:
        retrieve = staticmethod(lambda bid: B)
        results = staticmethod(lambda bid: res)

    c.messages.batches = Batches
    p = _raw_file(rows)
    cli.cmd_search(_args(dry_run=False, no_batch=False, kinds="dataset", fill_from=str(p),
                         resume_batch="msgbatch_search", resume_nosearch_batch="msgbatch_wrong"))
    assert "WARNING: the no-search arm failed" in capsys.readouterr().err
    assert (cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json").exists()
    assert (cli.RUNS_DIR / "history_search.jsonl").exists()
    assert not (cli.RUNS_DIR / "history_nosearch_medium.jsonl").exists()
    assert not (_run_dir() / "nosearch_responses.json").exists()


# ---- N4 ------------------------------------------------------------------------------------


def test_search_history_skips_failed_questions_but_file_keeps_imputed(monkeypatch, rows):
    c = _install(monkeypatch, rows)
    orig = c.messages.create

    def create(**params):
        m = orig(**params)
        if "tools" in params and any(q == "ds-1" for q in [c.search_calls[-1][0]]):
            m.content[-1].text = "not a forecast"
        return m

    c.messages.create = staticmethod(create)
    cli.cmd_search(_args(dry_run=False, allow_failures=True))
    hist = [json.loads(l) for l in (cli.RUNS_DIR / "history_search.jsonl").read_text().splitlines()]
    assert "ds-1" not in {h["id"] for h in hist} and {"ds-2", "mkt-1", "mkt-2"} <= {h["id"] for h in hist}
    out = json.loads((cli.OUT_DIR / "search" / f"{DATE}.anonymous-999.2.json").read_text())
    assert {f["forecast"] for f in out["forecasts"] if f["id"] == "ds-1"} == {0.5}
    assert json.loads((_run_dir() / "search_failed_questions.json").read_text()) == ["ds-1"]


# ---- N6 ------------------------------------------------------------------------------------


def test_failed_search_rule_has_its_own_flag_and_a_minimum(monkeypatch, rows, capsys):
    stats = {"questions_with_searches": 12, "questions_failed_searches": 6}
    assert search.too_many_failed_searches(stats)
    assert search.MIN_SEARCHED_FOR_FAIL_RULE == 10
    p = cli.build_parser().parse_args(
        ["search", "--date", DATE, "--anon-org", ANON, "--max-usd", "1", "--allow-failed-searches"])
    assert p.allow_failed_searches is True


def _many_rows(rows, n):
    import dataclasses
    base = [r for r in rows if r.kind == "dataset"][0]
    return [dataclasses.replace(base, id=f"d{i}", question=f"distinct question {i}") for i in range(n)]


def _run_with_failures(monkeypatch, rows, n, n_fail, **over):
    rr = _many_rows(rows, n)
    monkeypatch.setattr(cli, "normalize_question_set", lambda qs: (rr, SimpleNamespace(
        n_market_questions=0, n_dataset_questions=n, n_combo_dropped=0)))
    c = _install(monkeypatch, rr, fail_results={f"d{i}" for i in range(n_fail)})
    cli.cmd_search(_args(dry_run=False, kinds="all", **over))
    return c


def test_25_percent_rule_refuses_at_10_and_allow_failures_does_not_waive(monkeypatch, rows, capsys):
    with pytest.raises(SystemExit) as e:
        _run_with_failures(monkeypatch, rows, 10, 5, allow_failures=True)
    assert e.value.code == 2
    assert "--allow-failed-searches" in capsys.readouterr().err
    assert not (cli.OUT_DIR / "search").exists()


def test_allow_failed_searches_waives(monkeypatch, rows):
    _run_with_failures(monkeypatch, rows, 10, 5, allow_failed_searches=True)
    assert list((cli.OUT_DIR / "search").glob("*.json"))


def test_below_10_searched_only_warns(monkeypatch, rows, capsys):
    _run_with_failures(monkeypatch, rows, 9, 5)
    assert "only warns" in capsys.readouterr().err
    assert list((cli.OUT_DIR / "search").glob("*.json"))
