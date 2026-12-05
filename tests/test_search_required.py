"""Required search wording, the --fill-from dry-run path check, and the refused no-search resume.
Offline."""
import json
from pathlib import Path

import pytest

import fbe.cli as cli
import fbe.search as search
from fbe.forecast import build_call_specs, stub_response_text
from tests.test_search_dataset import (  # noqa: F401
    DATE, MODEL, QSET_NAME, _args, _blocks, _install, _msg, _offline, _raw_file, _results,
    _run_dir, rows,
)
from tests.test_search_guards import _refused  # noqa: F401


def test_instructions_require_a_search_and_addendum_overrides_it():
    assert "run at least one web search" in search.SEARCH_SYSTEM_INSTRUCTIONS
    assert "may use web search" not in search.SEARCH_SYSTEM_INSTRUCTIONS
    assert "ignore the instruction to search" in search.NOSEARCH_ADDENDUM


def test_fill_from_dryrun_dir_check_is_case_insensitive(rows, capsys):
    p = _raw_file(rows, path=cli.OUT_DIR / cli.DRYRUN_OUT_SUBDIR / f"{DATE}.Example-Org.1.json")
    odd = Path(str(p).replace(cli.DRYRUN_OUT_SUBDIR, cli.DRYRUN_OUT_SUBDIR.upper()))
    with pytest.raises(SystemExit) as e:
        cli._load_fill_from(str(odd), QSET_NAME, rows, {"ds-1", "ds-2"}, MODEL, False)
    assert e.value.code == 2
    assert "dry-run output directory" in capsys.readouterr().err


def test_load_fill_from_requires_model_and_dry_run(rows):
    p = _raw_file(rows)
    with pytest.raises(TypeError):
        cli._load_fill_from(str(p), QSET_NAME, rows, {"ds-1", "ds-2"})


def test_refused_nosearch_resume_leaves_no_batch_id_files(monkeypatch, rows, capsys):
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
    assert "renamed to *.refused" in capsys.readouterr().err
    sub = _run_dir() / "nosearch"
    assert not (sub / "batch_id.txt").exists() and not (sub / "batch_id_map.json").exists()
    assert (sub / "batch_id.txt.refused").read_text() == "msgbatch_wrong"
