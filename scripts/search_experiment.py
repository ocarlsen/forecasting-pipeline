"""The pre-registered search-experiment analysis (docs/search-experiment.md), offline, $0.

Reads the SUBMITTED search and raw files, the search run's failure and no-search records, the
live run's raw replies and FRI's resolution set for the round, and prints the primary result
(search minus raw, dataset rows, due+7 and due+30 pooled, paired bootstrap by question) and the
descriptive secondaries. Usage, from the repo root:

    .venv/bin/python scripts/search_experiment.py \\
        --search-file out/search/<date>.<slug>.2.json --raw-file out/<date>.<slug>.1.json \\
        --search-run runs/<ts>-search-<date> --live-run runs/<ts>-live-<date> \\
        --resolution-set <path to the downloaded resolution set> [--question-set <path>]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from fbe import data, pipeline  # noqa: E402
from fbe.forecast import build_call_specs  # noqa: E402
sys.path.insert(0, str(REPO / "scripts"))
from bootstrap import paired_bootstrap  # noqa: E402

N_BOOT = 4000
SEED = 1
HORIZONS = (7, 30)


def _load(path: Path):
    return json.loads(Path(path).read_text())


def _forecast_map(path: Path) -> dict[tuple, float]:
    return {(f["id"], f["resolution_date"]): float(f["forecast"]) for f in _load(path)["forecasts"]}


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_rows(due: dt.date, qset: dict, resolution_set: dict, search: dict, raw: dict,
               search_failed: set[str], raw_failed: set[str], nosearch: dict, searched: dict):
    """Returns (rows sorted by (id, resolution_date), exclusion counts)."""
    norm, _ = data.normalize_question_set(qset)
    dataset_ids = {r.id for r in norm if r.kind == "dataset"}
    horizon_dates = {(due + dt.timedelta(days=h)).isoformat(): h for h in HORIZONS}
    lookup = data.resolution_lookup(resolution_set)
    rows, excl = [], {"search_failed": set(), "raw_failed": set(), "missing_forecast": set()}
    for qid in sorted(dataset_ids):
        for rd in sorted(horizon_dates):
            res = data.find_resolution(lookup, qid, rd)
            if res is None:
                continue
            if qid in search_failed:
                excl["search_failed"].add(qid)
                continue
            if qid in raw_failed:
                excl["raw_failed"].add(qid)
                continue
            if (qid, rd) not in search or (qid, rd) not in raw:
                excl["missing_forecast"].add(qid)
                continue
            rows.append(dict(
                set=due.isoformat(), id=qid, resolution_date=rd, horizon=horizon_dates[rd],
                y=float(res["resolved_to"]), search=search[(qid, rd)], raw=raw[(qid, rd)],
                nosearch=nosearch.get((qid, rd)), searched=bool(searched.get(qid)),
            ))
    rows.sort(key=lambda r: (r["id"], r["resolution_date"]))
    return rows, excl


def has_resolved_30d(due: dt.date, qset: dict, resolution_set: dict) -> bool:
    norm, _ = data.normalize_question_set(qset)
    ids = {r.id for r in norm if r.kind == "dataset"}
    lookup = data.resolution_lookup(resolution_set)
    rd = (due + dt.timedelta(days=30)).isoformat()
    return any(data.find_resolution(lookup, q, rd) is not None for q in ids)


def _line(label: str, rows: list[dict], a: str, b: str) -> str:
    if not rows:
        return f"  {label}: no rows"
    d, lo, hi, k = paired_bootstrap(rows, a, b, random.Random(SEED), N_BOOT)  # fresh rng each
    return f"  {label}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  rows={len(rows)} questions={k}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--search-file", required=True, type=Path)
    ap.add_argument("--raw-file", required=True, type=Path)
    ap.add_argument("--search-run", required=True, type=Path)
    ap.add_argument("--live-run", required=True, type=Path)
    ap.add_argument("--resolution-set", required=True, type=Path)
    ap.add_argument("--question-set", type=Path, default=None,
                    help="the round's question set file (default: the cached download)")
    args = ap.parse_args(argv)

    print(f"resolution set sha256: {sha256_of(args.resolution_set)}  ({args.resolution_set})")
    resolution_set = _load(args.resolution_set)
    live = _load(args.live_run / "raw_responses.json")
    qset = _load(args.question_set) if args.question_set else data.load_question_set(live["due_date"])
    due = dt.date.fromisoformat(qset["forecast_due_date"])
    if not has_resolved_30d(due, qset, resolution_set):
        print(f"REFUSED: the resolution set has no resolved due+30 ({(due + dt.timedelta(days=30))}) "
              "dataset rows; a download without them is not the look", file=sys.stderr)
        sys.exit(2)

    norm, _ = data.normalize_question_set(qset)
    specs = build_call_specs(norm)
    _, _, raw_reasons = pipeline.forecast_specs(specs, live.get("texts", {}), live.get("errors", {}))
    search_failed = set(_load(args.search_run / "search_failed_questions.json"))
    ns = _load(args.search_run / "nosearch_forecasts.json") if (
        args.search_run / "nosearch_forecasts.json").exists() else {"forecasts": []}
    nosearch = {(f["id"], f["resolution_date"]): float(f["forecast"]) for f in ns["forecasts"]}
    log = _load(args.search_run / "search_log.json")
    searched = {q: len(v.get("queries", [])) > 0 for q, v in log.items()}

    rows, excl = build_rows(
        due, qset, resolution_set, _forecast_map(args.search_file), _forecast_map(args.raw_file),
        search_failed, set(raw_reasons), nosearch, searched,
    )
    print(f"round {due}: {len(rows)} resolved dataset rows from "
          f"{len({r['id'] for r in rows})} questions")
    print(f"excluded questions: search failures {len(excl['search_failed'])}, "
          f"raw failures {len(excl['raw_failed'])}, missing from a submitted file "
          f"{len(excl['missing_forecast'])}")
    if not rows:
        print("REFUSED: no rows left to compare", file=sys.stderr)
        sys.exit(2)

    d, lo, hi, k = paired_bootstrap(rows, "search", "raw", random.Random(SEED), N_BOOT)
    print("\nPRIMARY: dataset, search minus raw, Brier (negative = search better), 95% interval")
    print(f"  {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  rows={len(rows)} questions={k}")
    print("  interval excludes zero: " + ("YES" if lo > 0 or hi < 0 else "no"))

    print("\nSECONDARY (descriptive)")
    print(_line("7d only, search - raw", [r for r in rows if r["horizon"] == 7], "search", "raw"))
    print(_line("30d only, search - raw", [r for r in rows if r["horizon"] == 30], "search", "raw"))
    with_ns = [r for r in rows if r["nosearch"] is not None]
    print(_line("search - no-search medium", with_ns, "search", "nosearch"))
    print(_line("no-search medium - raw", with_ns, "nosearch", "raw"))
    print(_line("search - raw, questions that searched", [r for r in rows if r["searched"]], "search", "raw"))
    print(_line("search - raw, questions that did not search", [r for r in rows if not r["searched"]], "search", "raw"))


if __name__ == "__main__":
    main()
