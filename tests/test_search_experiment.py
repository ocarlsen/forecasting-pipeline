"""scripts/search_experiment.py: the pre-registered analysis, on a small fixed fixture. Offline."""
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import pytest

from fbe import data
from fbe.forecast import build_call_specs, stub_response_text

_spec = importlib.util.spec_from_file_location(
    "search_experiment", Path(__file__).resolve().parent.parent / "scripts" / "search_experiment.py"
)
se = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(se)

DUE = "2027-01-01"
D7, D30 = "2027-01-08", "2027-01-31"
# id -> {date: (y, search, raw)}
CASES = {
    "a": {D7: (1, 0.8, 0.5), D30: (0, 0.3, 0.5)},   # raw 0.5 is a real answer, stays in
    "b": {D7: (0, 0.2, 0.5), D30: (1, 0.6, 0.5)},
    "c": {D7: (1, 0.9, 0.5), D30: (1, 0.9, 0.5)},   # raw failure (unparseable live reply)
    "d": {D7: (0, 0.1, 0.5), D30: (0, 0.1, 0.5)},   # search failure
}


def _qset():
    qs = [
        {"id": q, "source": "acled", "question": "Q {forecast_due_date} {resolution_date}",
         "resolution_criteria": "x", "background": "x", "freeze_datetime": "2025-01-01",
         "freeze_datetime_value": "1.0", "freeze_datetime_value_explanation": "x",
         "combination_of": "N/A", "resolution_dates": [D7, D30]}
        for q in CASES
    ]
    return {"forecast_due_date": DUE, "question_set": f"{DUE}-llm.json", "questions": qs}


def _fc_file(path, idx, shuffle=False):
    fcs = [{"id": q, "resolution_date": d, "forecast": v[idx]}
           for q, ds in CASES.items() for d, v in ds.items()]
    if shuffle:
        random.Random(7).shuffle(fcs)
    path.write_text(json.dumps({"forecasts": fcs}))


def _res_file(path, with_30=True, shuffle=False):
    res = [{"id": q, "source": "acled", "resolution_date": d, "resolved_to": float(v[0]),
            "resolved": True}
           for q, ds in CASES.items() for d, v in ds.items() if with_30 or d == D7]
    if shuffle:
        random.Random(3).shuffle(res)
    path.write_text(json.dumps({"forecast_due_date": DUE, "resolutions": res}))


def _setup(tmp_path, shuffle=False, with_30=True):
    qset = _qset()
    (tmp_path / "qset.json").write_text(json.dumps(qset))
    _fc_file(tmp_path / "search.json", 1, shuffle)
    _fc_file(tmp_path / "raw.json", 2, shuffle)
    _res_file(tmp_path / "res.json", with_30, shuffle)
    sr, lr = tmp_path / "srun", tmp_path / "lrun"
    sr.mkdir(), lr.mkdir()
    (sr / "search_failed_questions.json").write_text(json.dumps(["d"]))
    (sr / "search_log.json").write_text(json.dumps({"a": {"queries": ["q"]}, "b": {"queries": []}}))
    (sr / "nosearch_forecasts.json").write_text(json.dumps({"forecasts": [
        {"id": q, "resolution_date": d, "forecast": 0.4} for q in "ab" for d in (D7, D30)]}))
    norm, _ = data.normalize_question_set(qset)
    texts = {s.qid: stub_response_text(s) for s in build_call_specs(norm)}
    texts["c"] = "not json"
    (lr / "raw_responses.json").write_text(json.dumps(
        {"due_date": DUE, "texts": texts, "errors": {}}))
    return [
        "--search-file", str(tmp_path / "search.json"), "--raw-file", str(tmp_path / "raw.json"),
        "--search-run", str(sr), "--live-run", str(lr),
        "--resolution-set", str(tmp_path / "res.json"), "--question-set", str(tmp_path / "qset.json"),
    ]


def test_known_estimate_and_exclusions(tmp_path, capsys):
    argv = _setup(tmp_path)
    se.main(argv)
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert first == (f"resolution set sha256: "
                     f"{hashlib.sha256((tmp_path / 'res.json').read_bytes()).hexdigest()}  "
                     f"({tmp_path / 'res.json'})")
    assert "-0.1675" in out                      # mean of -.21, -.16, -.21, -.09
    assert "rows=4 questions=2" in out           # a and b only
    assert "search failures 1, raw failures 1" in out  # d and c; the 0.5s of a, b are NOT failures
    assert "interval excludes zero" in out


def test_row_order_does_not_change_the_interval(tmp_path, capsys):
    (tmp_path / "x").mkdir()
    se.main(_setup(tmp_path / "x"))
    plain = capsys.readouterr().out.splitlines()[1:]
    (tmp_path / "y").mkdir()
    se.main(_setup(tmp_path / "y", shuffle=True))
    shuffled = capsys.readouterr().out.splitlines()[1:]
    assert plain == shuffled


def test_no_30_day_rows_refused_after_printing_sha(tmp_path, capsys):
    argv = _setup(tmp_path, with_30=False)
    with pytest.raises(SystemExit) as e:
        se.main(argv)
    assert e.value.code == 2
    cap = capsys.readouterr()
    assert cap.out.startswith("resolution set sha256: ")
    assert "due+30" in cap.err


def test_primary_uses_a_fresh_seed_1_rng(tmp_path):
    rows = [dict(set=DUE, id=q, y=float(v[0]), search=v[1], raw=v[2])
            for q in "ab" for v in CASES[q].values()]
    a = se.paired_bootstrap(rows, "search", "raw", random.Random(1), 4000)
    b = se.paired_bootstrap(rows, "search", "raw", random.Random(1), 4000)
    assert a == b and a[0] == pytest.approx(-0.1675)
