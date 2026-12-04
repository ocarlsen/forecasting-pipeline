"""`fbe` command-line entry point."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
from pathlib import Path

from fbe import batch as batch_mod
from fbe import pipeline, writer
from fbe import search as search_mod
from fbe.calibrate import CALIBRATOR_VERSION
from fbe.cost import CostCapExceededError, actual_cost_usd, enforce_cap, estimate_cost
from fbe.data import (
    DatasetFetchError,
    find_resolution,
    list_question_set_dates,
    load_question_set,
    load_resolution_set,
    normalize_question_set,
    resolution_lookup,
)
from fbe.forecast import build_call_specs
from fbe.models import CutoffUnknownError, ModelSpec, get_model
from fbe.score import ScoredRow, score

RUNS_DIR = Path("runs")
OUT_DIR = Path("out")
HISTORY_PATH = RUNS_DIR / "history.jsonl"
DRYRUN_HISTORY_PATH = RUNS_DIR / "history.dryrun.jsonl"

DRYRUN_OUT_SUBDIR = "dryrun"  # a dry run's stub forecasts never share a path with a real run's

LIVE_ARMS = ("raw", "control", "platt")  # the three files `fbe live` writes
SEARCH_OUT_SUBDIR = "search"  # `fbe search` output; never shares a path with `fbe live`'s files
SEARCH_HISTORY_PATH = RUNS_DIR / "history_search.jsonl"  # never the raw arm's Platt pool
SEARCH_DRYRUN_HISTORY_PATH = RUNS_DIR / "history_search.dryrun.jsonl"
NOSEARCH_HISTORY_PATH = RUNS_DIR / "history_nosearch_medium.jsonl"  # local-only control arm
NOSEARCH_DRYRUN_HISTORY_PATH = RUNS_DIR / "history_nosearch_medium.dryrun.jsonl"
KIND_CHOICES = ("all", "dataset", "market")
FILL_REASONING = "raw arm (copied, not searched)"

MAX_FAILURE_RATE = 0.02  # refuse to write or score a round whose failure rate is above this


def _get_client():
    if os.environ.get("ANTHROPIC_API_KEY") is None:
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set. fbe reads the key only from that env var and "
            "never looks at .env files -- set it in your shell to run a live (non --dry-run) call."
        )
    import anthropic

    return anthropic.Anthropic()


def _cutoff_ok(model: ModelSpec, due_date: dt.date) -> bool:
    try:
        model.allowed_for_backtest(due_date)
        return True
    except CutoffUnknownError:
        return False


def _resolve_common_sets(
    model_ids: list[str], explicit_sets: str | None, require_resolved: bool = True
) -> list[str]:
    """Shared by `plan`/`backtest`: the set of due dates every requested model can legally be
    used on. With an explicit --sets, refuses loudly (not silent skip) if ANY requested model
    fails the cutoff check on ANY requested set. Without one, defaults to the intersection of
    (cutoff-allowed for every model) AND (a resolution set exists with >0 resolved rows)."""
    models = [get_model(m) for m in model_ids]
    if explicit_sets:
        dates = sorted(set(explicit_sets.split(",")))
        for date_str in dates:
            due = dt.date.fromisoformat(date_str)
            for model in models:
                if not _cutoff_ok(model, due):
                    raise SystemExit(
                        f"REFUSED: set {date_str} is not usable by {model.model_id} "
                        f"(due_date must be after its training cutoff {model.cutoff_date}, "
                        f"{model.cutoff_url}). Remove it from --sets or drop that model."
                    )
        return dates

    all_dates = list_question_set_dates()
    chosen = []
    for date_str in all_dates:
        due = dt.date.fromisoformat(date_str)
        if not all(_cutoff_ok(model, due) for model in models):
            continue
        if require_resolved:
            rset = load_resolution_set(date_str)
            if rset is None:
                continue
            if not any(r.get("resolved") for r in rset.get("resolutions", [])):
                continue
        chosen.append(date_str)
    return chosen


def cmd_sets(args: argparse.Namespace) -> None:
    dates = list_question_set_dates(refresh=args.refresh)
    for d in dates:
        rset = load_resolution_set(d, refresh=args.refresh)
        if rset is None:
            print(f"{d}  (not yet resolved)")
            continue
        n = len(rset.get("resolutions", []))
        n_resolved = sum(1 for r in rset["resolutions"] if r.get("resolved"))
        print(f"{d}  {n_resolved}/{n} resolved")


def _load_normalized(date_str: str):
    qset = load_question_set(date_str)
    rows, stats = normalize_question_set(qset)
    return qset, rows, stats


def cmd_plan(args: argparse.Namespace) -> None:
    model_ids = args.model.split(",")
    set_dates = _resolve_common_sets(model_ids, args.sets)
    print(f"comparing on {len(set_dates)} common sets: {set_dates}")
    grand_total = 0.0
    for date_str in set_dates:
        _, rows, stats = _load_normalized(date_str)
        sampled = pipeline.sample_rows(rows, args.sample, seed=args.seed)
        print(
            f"\n=== {date_str} ({stats.n_market_questions} market Q / "
            f"{stats.n_dataset_questions} dataset Q / {stats.n_combo_dropped} combo dropped) "
            f"-> sampled {args.sample or 'ALL'} ==="
        )
        for model_id in model_ids:
            model = get_model(model_id)
            est = estimate_cost(sampled, model, use_batch=not args.no_batch)
            grand_total += est.ceiling_usd
            print(
                f"  {model_id:22s} {est.n_calls:4d} calls  "
                f"~{est.ceiling_input_tokens:>8,} in / {est.ceiling_output_tokens:>8,} out tok  "
                f"ceiling ${est.ceiling_usd:.4f}"
                + ("  (batch price)" if est.use_batch else "  (sync price)")
            )
    print(f"\nTOTAL ceiling across all models/sets shown: ${grand_total:.4f}")


def _write_report(run_dir: Path, lines: list[str]) -> None:
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")


def _run_forecast(
    model: ModelSpec,
    specs,
    dry_run: bool,
    seed: int,
    no_batch: bool,
    run_dir: Path | None,
    resume_batch: str | None,
):
    """Dispatch one round's calls: the stub under --dry-run, an existing batch under
    --resume-batch, the synchronous path under --no-batch, else a new batch."""
    if dry_run:
        return batch_mod.run_stub(specs, seed=seed)
    client = _get_client()
    if resume_batch:
        outcome = batch_mod.run_batch_resume(client, resume_batch, specs, run_dir=run_dir)
    elif no_batch:
        outcome = batch_mod.run_sync(client, specs, model)
    else:
        outcome = batch_mod.run_batch(client, specs, model, run_dir=run_dir)
    _refuse_if_search_batch(outcome)
    return outcome


def _refuse_if_search_batch(outcome: batch_mod.BatchOutcome) -> None:
    """A reply that used a server tool is a search arm's reply. If even one is in a `live` or
    `backtest` outcome (a search batch resumed with the wrong command), refuse, however few,
    and whatever --allow-failures says: the other replies of that batch are search replies too."""
    n = batch_mod.search_batch_error_count(outcome)
    if n:
        print(
            f"REFUSED: {n} reply(ies) used a server tool ({batch_mod.NON_SEARCH_BATCH_ERROR!r}); "
            "this batch came from `fbe search`, so its answers are not raw answers. Resume it "
            "with `fbe search --resume-batch`. Nothing was written.",
            file=sys.stderr,
        )
        sys.exit(2)


def _guard_dry_run_path(path: Path, dry_run: bool) -> None:
    """A dry run may only write under out/dryrun/. Refuse any other target, so a stub-model
    file can never overwrite a real run's output, whatever path logic changes later."""
    if not dry_run:
        return
    dry_dir = (OUT_DIR / DRYRUN_OUT_SUBDIR).resolve()
    if dry_dir not in path.resolve().parents:
        raise SystemExit(
            f"REFUSED: a --dry-run must not write {path}; dry-run output goes under {dry_dir}"
        )


def _write_raw_responses(
    path: Path, outcome, dry_run: bool, model_id: str, due_date: str, arm: str | None = None
) -> None:
    """`arm` is recorded only for a non-live arm ("search"); a missing key means a live run."""
    path.write_text(
        json.dumps(
            {
                **({"arm": arm} if arm else {}),
                "dry_run": dry_run,
                "model_id": model_id,
                "due_date": due_date,
                "texts": outcome.texts,
                "errors": outcome.errors,
                "stop_reasons": outcome.stop_reasons,
                "usage": outcome.usage,
            },
            indent=2,
        )
    )


def _load_raw_outcome(
    run_dir: Path, dry_run: bool, model_id: str, due_date: str
) -> batch_mod.BatchOutcome:
    path = run_dir / "raw_responses.json"
    if not path.exists():
        raise SystemExit(f"REFUSED: {path} not found; --from-raw needs a prior live run's directory")
    data = json.loads(path.read_text())
    if not all(k in data for k in ("dry_run", "model_id", "due_date")):
        raise SystemExit(f"REFUSED: {path} is missing provenance (dry_run, model_id, due_date)")
    arm = data.get("arm", "live")  # no key = an old live run dir
    if arm != "live":
        print(
            f"REFUSED: {path} is a {arm!r} arm run, not a live run; re-scoring it as live "
            "would write its forecasts into the raw file and the Platt history",
            file=sys.stderr,
        )
        sys.exit(2)
    if data["dry_run"] and not dry_run:
        raise SystemExit(
            f"REFUSED: {path} holds stub replies from a --dry-run; re-score it only with --dry-run"
        )
    if data["model_id"] != model_id:
        raise SystemExit(
            f"REFUSED: {path} was produced by {data['model_id']}, not --model {model_id}"
        )
    if data["due_date"] != due_date:
        raise SystemExit(
            f"REFUSED: {path} is for round {data['due_date']}, not --date {due_date}"
        )
    return batch_mod.BatchOutcome(
        texts=data.get("texts", {}),
        errors=data.get("errors", {}),
        stop_reasons=data.get("stop_reasons", {}),
        usage=data.get("usage", {}),
    )


def _failure_rate(n_failures: int, n_specs: int) -> float:
    return (n_failures / n_specs) if n_specs else 0.0


def _write_failures_json(path: Path, specs, failure_reasons: dict[str, str], outcome) -> None:
    by_qid = {s.qid: s for s in specs}
    rows = [
        {
            "id": qid,
            "source": by_qid[qid].source if qid in by_qid else None,
            "reason": reason,
            "stop_reason": outcome.stop_reasons.get(qid),
        }
        for qid, reason in failure_reasons.items()
    ]
    path.write_text(json.dumps(rows, indent=2))


def _round_for_model(
    model: ModelSpec,
    rows,
    dry_run: bool,
    seed: int,
    no_batch: bool,
    platt_training_pool,
    dataset_base_rates,
    run_dir: Path | None = None,
):
    specs = build_call_specs(rows)
    outcome = _run_forecast(model, specs, dry_run, seed, no_batch, run_dir, resume_batch=None)
    raw_by_qid, n_failures, failure_reasons = pipeline.forecast_specs(
        specs, outcome.texts, outcome.errors
    )
    arm_results, notes = pipeline.compute_arms(
        rows, raw_by_qid, platt_training_pool, dataset_base_rates
    )
    return specs, outcome, raw_by_qid, arm_results, notes, n_failures, failure_reasons


def _outcomes_for_rows(rows, date_str: str) -> dict:
    rset = load_resolution_set(date_str)
    lookup = resolution_lookup(rset)
    outcomes = {}
    for row in rows:
        r = find_resolution(lookup, row.id, row.resolution_date)
        if r is not None:
            outcomes[(row.id, row.resolution_date)] = float(r["resolved_to"])
    return outcomes


def _score_report_lines(rows, arm_results, outcomes, prefix="  ") -> tuple[list[str], dict]:
    """Per-arm market/dataset/overall Brier (with n), plus always-0.5 and market-copier on the
    SAME rows. Returns (report lines, {arm: ScoreResult-as-dict}) for scores.json."""
    lines = []
    summary = {}
    for arm in ("raw", "control", "platt"):
        s, _scored = pipeline.score_rows_for_arm(rows, arm_results, outcomes, arm)
        fallback = ""
        if s.overall_brier is not None and (s.market_brier is None or s.dataset_brier is None):
            only = "market" if s.dataset_brier is None else "dataset"
            fallback = f" (overall falls back to {only} only -- the other type had 0 resolved rows)"
        lines.append(
            f"{prefix}{arm:7s} market Brier={s.market_brier} (n={s.n_market})  "
            f"dataset Brier={s.dataset_brier} (n={s.n_dataset})  overall={s.overall_brier}{fallback}"
        )
        summary[arm] = {
            "market_brier": s.market_brier,
            "dataset_brier": s.dataset_brier,
            "overall_brier": s.overall_brier,
            "n_market": s.n_market,
            "n_dataset": s.n_dataset,
        }

    half_scored = [
        ScoredRow(kind=row.kind, outcome=outcomes[(row.id, row.resolution_date)], p=0.5)
        for row in rows
        if (row.id, row.resolution_date) in outcomes
    ]
    half = score(half_scored) if half_scored else None
    if half:
        lines.append(f"{prefix}always-0.5 overall={half.overall_brier}")
        summary["always_half"] = {
            "market_brier": half.market_brier,
            "dataset_brier": half.dataset_brier,
            "overall_brier": half.overall_brier,
            "n_market": half.n_market,
            "n_dataset": half.n_dataset,
        }

    copier_scored = [
        ScoredRow(
            kind="market",
            outcome=outcomes[(row.id, row.resolution_date)],
            p=pipeline.market_anchor(row.freeze_datetime_value),
        )
        for row in rows
        if row.kind == "market" and (row.id, row.resolution_date) in outcomes
    ]
    copier = score(copier_scored) if copier_scored else None
    if copier:
        lines.append(
            f"{prefix}market-copier market Brier={copier.market_brier} (n={copier.n_market}) "
            "(dataset: not applicable -- freeze value isn't a probability for dataset questions)"
        )
        summary["market_copier"] = {
            "market_brier": copier.market_brier,
            "n_market": copier.n_market,
        }
    return lines, summary


def cmd_backtest(args: argparse.Namespace) -> None:
    model_ids = args.models.split(",")
    set_dates = _resolve_common_sets(model_ids, args.sets)
    print(f"comparing on {len(set_dates)} common sets: {set_dates}")
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RUNS_DIR / ts
    run_dir.mkdir(parents=True, exist_ok=True)

    total_ceiling = 0.0
    per_combo_rows = {}
    for date_str in set_dates:
        _, rows, _stats = _load_normalized(date_str)
        sampled = pipeline.sample_rows(rows, args.sample, seed=args.seed)
        per_combo_rows[date_str] = sampled
        for model_id in model_ids:
            model = get_model(model_id)
            est = estimate_cost(sampled, model, use_batch=not args.no_batch)
            total_ceiling += est.ceiling_usd
    # The cap is cumulative on ACTUAL spend: before each (model, set) round, refuse if
    # spent-so-far + that round's ceiling would exceed --max-usd. The full-run ceiling is
    # only a warning, since thinking-model ceilings run ~10x actual spend.
    if total_ceiling > args.max_usd:
        print(
            f"WARNING: full-run ceiling ${total_ceiling:.2f} exceeds --max-usd ${args.max_usd:.2f}; "
            "the run stops at the first round whose ceiling would cross the cap",
            file=sys.stderr,
        )
    spent_usd = 0.0
    budget_stopped = False

    report = [f"# Backtest run {ts}", "", f"Models: {model_ids}", f"Sets: {set_dates}", ""]
    raw_log = {}
    usage_log = {"ceiling_usd_total": total_ceiling, "dry_run": args.dry_run, "rounds": {}}
    scores_json = {"models": model_ids, "sets": set_dates, "scores": {m: {} for m in model_ids}}
    history_path = DRYRUN_HISTORY_PATH if args.dry_run else HISTORY_PATH

    for model_id in model_ids:
        if budget_stopped:
            break
        model = get_model(model_id)
        # prequential within THIS run, seeded with whatever this model has already earned in
        # runs/history.jsonl from a PRIOR (non-dry) backtest/live -- same pool `live` reads.
        history: list[pipeline.HistoryEntry] = [
            e for e in pipeline.load_history(HISTORY_PATH) if e.model_id == model_id
        ]
        report.append(f"\n## {model_id}\n")
        for date_str in set_dates:
            due_date = dt.date.fromisoformat(date_str)
            if not _cutoff_ok(model, due_date):
                report.append(f"- {date_str}: SKIPPED (cutoff)")
                continue
            rows = per_combo_rows[date_str]
            round_ceiling = estimate_cost(rows, model, use_batch=not args.no_batch).ceiling_usd
            if spent_usd + round_ceiling > args.max_usd:
                report.append(
                    f"- {date_str}: REFUSED (budget: spent ${spent_usd:.2f} + next ceiling "
                    f"${round_ceiling:.2f} > cap ${args.max_usd:.2f}); run stopped here"
                )
                budget_stopped = True
                break
            resolved_history = pipeline.resolve_history_entries(history)
            platt_pool = pipeline.leak_free_filter(resolved_history, due_date)
            dataset_base_rates = pipeline.public_base_rates(due_date)

            round_dir = run_dir / model_id / date_str
            (
                specs, outcome, raw_by_qid, arm_results, notes, n_failures, failure_reasons,
            ) = _round_for_model(
                model, rows, args.dry_run, args.seed, args.no_batch,
                platt_pool, dataset_base_rates, run_dir=round_dir,
            )

            in_tok, out_tok, actual_usd = actual_cost_usd(
                outcome.usage, model, use_batch=not args.no_batch
            )
            spent_usd += actual_usd
            usage_log["rounds"][f"{model_id}_{date_str}"] = {
                "input_tokens": in_tok, "output_tokens": out_tok, "actual_usd": actual_usd,
            }

            rate = _failure_rate(n_failures, len(specs))
            if rate > MAX_FAILURE_RATE and not args.allow_failures:
                round_dir.mkdir(parents=True, exist_ok=True)
                _write_failures_json(round_dir / "failures.json", specs, failure_reasons, outcome)
                report.append(
                    f"- {date_str}: REFUSED (mass failure: {n_failures}/{len(specs)} = "
                    f"{rate:.1%} > {MAX_FAILURE_RATE:.0%}; see {round_dir}/failures.json; "
                    "pass --allow-failures to score anyway)"
                )
                continue

            outcomes = _outcomes_for_rows(rows, date_str)
            lines, summary = _score_report_lines(rows, arm_results, outcomes)
            report.append(
                f"- {date_str}: {len(rows)} rows, {len(outcomes)} resolved, "
                f"{n_failures} parse failures -> 0.5 ({rate:.1%})"
            )
            report.append(f"  platt fit: market -> {notes['market_platt']}; dataset -> {notes['dataset_platt']}")
            report.extend(lines)
            scores_json["scores"][model_id][date_str] = summary

            raw_log[f"{model_id}_{date_str}"] = {"texts": outcome.texts, "errors": outcome.errors}

            new_entries = [
                pipeline.HistoryEntry(
                    due_date=date_str, id=row.id, source=row.source, kind=row.kind,
                    resolution_date=row.resolution_date,
                    raw_p=raw_by_qid[row.id][row.resolution_date], model_id=model_id,
                )
                for row in rows
            ]
            history = pipeline.merge_history(history, new_entries)
            pipeline.append_history(history_path, new_entries)

        # per-model aggregate across every set actually scored (not skipped/refused).
        model_scores = scores_json["scores"][model_id]
        if model_scores:
            report.append(f"\n  AGGREGATE across {len(model_scores)} scored set(s):")
            for arm in ("raw", "control", "platt"):
                total_brier = 0.0
                total_n = 0
                for date_str, per_arm in model_scores.items():
                    s = per_arm[arm]
                    if s["overall_brier"] is None:
                        continue
                    n = s["n_market"] + s["n_dataset"]
                    total_brier += s["overall_brier"] * n
                    total_n += n
                avg = (total_brier / total_n) if total_n else None
                report.append(f"    {arm:7s} overall Brier (n-weighted avg) = {avg}  (n={total_n})")

    (run_dir / "raw_responses.json").write_text(json.dumps(raw_log, indent=2))
    (run_dir / "usage.json").write_text(json.dumps(usage_log, indent=2))
    (run_dir / "scores.json").write_text(json.dumps(scores_json, indent=2))
    _write_report(run_dir, report)
    print(f"Wrote {run_dir}/report.md and {run_dir}/scores.json")
    print("\n".join(report))


def cmd_pick(args: argparse.Namespace) -> None:
    """pick never calls a model: it reads a prior `fbe backtest` run's scores.json
    (--run runs/<ts>) and applies the rule to already-computed numbers."""
    run_dir = Path(args.run)
    scores_path = run_dir / "scores.json"
    if not scores_path.exists():
        raise SystemExit(
            f"REFUSED: {scores_path} not found. Run `fbe backtest --models ... --sets ...` "
            "first (with all candidate models you want to pick among), then `fbe pick --run "
            f"{run_dir}`."
        )
    scores_json = json.loads(scores_path.read_text())
    model_ids = scores_json["models"]

    # "common sets" = sets where EVERY model has a recorded score (i.e. wasn't cutoff-skipped).
    common_sets = [
        date_str
        for date_str in scores_json["sets"]
        if all(date_str in scores_json["scores"].get(m, {}) for m in model_ids)
    ]
    print(f"comparing on {len(common_sets)} common sets: {common_sets}")
    if not common_sets:
        raise SystemExit(
            "REFUSED: no set in this run has a recorded score for every candidate model -- "
            "nothing to compare blind."
        )

    rng = random.Random(args.seed)
    labels = ["A", "B", "C"][: len(model_ids)]
    shuffled = model_ids[:]
    rng.shuffle(shuffled)
    mapping = dict(zip(labels, shuffled))

    agg = {}
    for label, model_id in mapping.items():
        total_brier = 0.0
        total_n = 0
        for date_str in common_sets:
            raw = scores_json["scores"][model_id][date_str]["raw"]
            if raw["overall_brier"] is None:
                continue
            n = raw["n_market"] + raw["n_dataset"]
            total_brier += raw["overall_brier"] * n
            total_n += n
        avg = total_brier / total_n if total_n else float("inf")
        model = get_model(model_id)
        agg[label] = (avg, model.price_in_per_mtok + model.price_out_per_mtok, total_n)
        print(f"Model {label}: overall raw Brier = {avg:.4f} (n={total_n})")

    print("\nRule: lowest overall raw Brier on the common sets wins; ties broken by the cheaper model.")
    best_label = min(agg, key=lambda l: (agg[l][0], agg[l][1]))
    print(f"Picked: {best_label} -> revealing mapping...")
    print(f"Mapping: {mapping}")
    print(f"Chosen model: {mapping[best_label]}")

    (run_dir / "pick_mapping.json").write_text(
        json.dumps(
            {
                "mapping": mapping,
                "scores": {l: {"avg_overall_raw_brier": v[0], "n": v[2]} for l, v in agg.items()},
                "common_sets": common_sets,
                "chosen_label": best_label,
                "chosen_model": mapping[best_label],
                "rule": "lowest overall raw Brier on common sets, ties to cheaper",
            },
            indent=2,
        )
    )


_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
# FRI wiki 6.1: an anonymous team's file is `<due_date>.anonymous-{N}.<i>.json`, fields "Anonymous {N}".
_FRI_ANON_ORG_RE = re.compile(r"^Anonymous ([0-9]+)$")  # ASCII only: \d matches any Unicode digit


def _same_name(a: str, b: str) -> bool:
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def _check_anon_org(anon_org: str | None) -> None:
    if anon_org is None or not anon_org.strip():
        print(
            "REFUSED: --anon-org is required (FRI allows at most one public file per round; "
            "the other two must be anonymous) and must not be blank",
            file=sys.stderr,
        )
        sys.exit(2)
    if anon_org != " ".join(anon_org.split()):
        print(f"REFUSED: --anon-org {anon_org!r} has leading, trailing or repeated whitespace", file=sys.stderr)
        sys.exit(2)


def _derive_anon_slug(anon_org: str, anon_slug: str | None) -> str:
    if anon_slug is None:
        m = _FRI_ANON_ORG_RE.match(anon_org)
        if not m:
            print(
                f"REFUSED: --anon-org {anon_org!r} is not FRI's 'Anonymous N' form, so there is no "
                "documented filename for it; pass --anon-slug",
                file=sys.stderr,
            )
            sys.exit(2)
        anon_slug = f"anonymous-{m.group(1)}"
    elif not _SLUG_RE.match(anon_slug):
        print(f"REFUSED: --anon-slug {anon_slug!r} must match [A-Za-z0-9_-]+", file=sys.stderr)
        sys.exit(2)
    return anon_slug


def _resolve_arm_identities(args: argparse.Namespace) -> dict[str, tuple[str, str, str]]:
    """arm -> (organization, model_organization, filename slug). FRI allows at most one public
    file per round: the --public-arm file carries --org; every other arm is anonymous."""
    public_arm = getattr(args, "public_arm", None) or "raw"
    anon_org = getattr(args, "anon_org", None)
    if public_arm not in LIVE_ARMS:
        print(f"REFUSED: --public-arm {public_arm!r} must be one of raw, control, platt", file=sys.stderr)
        sys.exit(2)
    _check_anon_org(anon_org)
    if _same_name(anon_org, args.org):
        print(f"REFUSED: --anon-org {anon_org!r} matches --org; the anonymous files would be public", file=sys.stderr)
        sys.exit(2)
    anon_slug = _derive_anon_slug(anon_org, getattr(args, "anon_slug", None))
    try:
        public_slug = writer.filename_slug(args.org)
    except writer.ValidationError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        sys.exit(2)
    if anon_slug.casefold() == public_slug.casefold():
        print(f"REFUSED: --anon-slug {anon_slug!r} matches the public filename slug {public_slug!r}", file=sys.stderr)
        sys.exit(2)
    return {
        arm: (args.org, writer.MODEL_ORGANIZATION, public_slug)
        if arm == public_arm
        else (anon_org, anon_org, anon_slug)
        for arm in LIVE_ARMS
    }


def cmd_live(args: argparse.Namespace) -> None:
    try:
        due_date = dt.date.fromisoformat(args.date)
    except ValueError:
        print(
            f"REFUSED: --date {args.date!r} is not a valid ISO date (expected YYYY-MM-DD)",
            file=sys.stderr,
        )
        sys.exit(2)
    arm_orgs = _resolve_arm_identities(args)  # refuses before any fetch, model call or cost
    model = get_model(args.model)
    try:
        model.allowed_for_backtest(due_date)  # same rule: model must already "exist" for this date
    except CutoffUnknownError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        sys.exit(2)

    qset = load_question_set(args.date)
    rows, stats = normalize_question_set(qset)
    print(
        f"{args.date}: {stats.n_market_questions} market Q, {stats.n_dataset_questions} dataset Q, "
        f"{stats.n_combo_dropped} combo dropped"
    )

    est = estimate_cost(rows, model, use_batch=not args.no_batch)
    print(f"Ceiling: {est.n_calls} calls, ${est.ceiling_usd:.4f}")
    if not getattr(args, "from_raw", None):  # a re-score makes no model call, so no cost gate
        try:
            enforce_cap(est, args.max_usd)
        except CostCapExceededError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            sys.exit(2)

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RUNS_DIR / f"{ts}-live-{args.date}"
    run_dir.mkdir(parents=True, exist_ok=True)

    specs = build_call_specs(rows)
    from_raw = getattr(args, "from_raw", None)
    if from_raw:
        outcome = _load_raw_outcome(Path(from_raw), args.dry_run, args.model, args.date)
        _refuse_if_search_batch(outcome)
        print(f"Re-scoring from {from_raw}/raw_responses.json (no model call)")
    else:
        outcome = _run_forecast(
            model, specs, args.dry_run, args.seed, args.no_batch, run_dir, args.resume_batch
        )
    # Persist the paid replies before anything else can fail (base-rate fetch, coverage
    # check, validation): a later error must never lose a round that was already paid for.
    _write_raw_responses(
        run_dir / "raw_responses.json", outcome, args.dry_run, args.model, args.date
    )
    raw_by_qid, n_failures, failure_reasons = pipeline.forecast_specs(
        specs, outcome.texts, outcome.errors
    )
    rate = _failure_rate(n_failures, len(specs))
    if rate > MAX_FAILURE_RATE and not args.allow_failures:
        _write_failures_json(run_dir / "failures.json", specs, failure_reasons, outcome)
        print(
            f"REFUSED: mass failure ({n_failures}/{len(specs)} = {rate:.1%} > "
            f"{MAX_FAILURE_RATE:.0%}); see {run_dir}/failures.json; pass --allow-failures to "
            "write all-0.5-imputed files anyway",
            file=sys.stderr,
        )
        sys.exit(2)

    # The Platt pool is THIS model's own backtest + prior live rounds (never a dry-run's --
    # those live in history.dryrun.jsonl, never HISTORY_PATH). Resolution-set fetches are
    # refreshed so a just-resolved outcome is seen, not a stale cache hit.
    history = [e for e in pipeline.load_history(HISTORY_PATH) if e.model_id == args.model]
    resolved_history = pipeline.resolve_history_entries(history, refresh=True)
    platt_pool = pipeline.leak_free_filter(resolved_history, due_date)
    dataset_base_rates = pipeline.public_base_rates(due_date, refresh=True)
    arm_results, notes = pipeline.compute_arms(rows, raw_by_qid, platt_pool, dataset_base_rates)
    print(f"Platt fit on {notes['market_n']} market / {notes['dataset_n']} dataset rows")
    print(f"  market: {notes['market_platt']}")
    print(f"  dataset: {notes['dataset_platt']}")
    print(f"Parse/stop-reason failures imputed to 0.5: {n_failures} ({rate:.1%})")

    in_tok, out_tok, actual_usd = actual_cost_usd(outcome.usage, model, use_batch=not args.no_batch)
    (run_dir / "usage.json").write_text(
        json.dumps(
            {
                "ceiling_usd": est.ceiling_usd,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "actual_usd": actual_usd,
                "dry_run": args.dry_run,
            },
            indent=2,
        )
    )

    expected_market_ids = {r.id for r in rows if r.kind == "market"}
    expected_dataset_question_dates: dict[str, set[str]] = {}
    for r in rows:
        if r.kind == "dataset":
            expected_dataset_question_dates.setdefault(r.id, set()).add(r.resolution_date)

    out_dir = OUT_DIR / DRYRUN_OUT_SUBDIR if args.dry_run else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for arm in ("raw", "control", "platt"):
        frows = [
            writer.ForecastRow(
                id=row.id,
                source=row.source,
                forecast=getattr(arm_results[(row.id, row.resolution_date)], f"{arm}_p"),
                resolution_date=row.resolution_date,
                reasoning=f"{CALIBRATOR_VERSION if arm == 'platt' else arm} arm",
            )
            for row in rows
        ]
        org, model_org, slug = arm_orgs[arm]
        path = out_dir / writer.filename_for(args.date, org, arm, slug)
        _guard_dry_run_path(path, args.dry_run)
        writer.write_forecast_file(
            path, org, args.model, arm,
            qset.get("question_set", f"{args.date}-llm.json"),
            frows, expected_market_ids, expected_dataset_question_dates, model_org,
        )
        writer.validate_file(path, expected_market_ids, expected_dataset_question_dates)
        written[arm] = str(path)
        print(f"Wrote + validated {path} (organization={org!r}, model_organization={model_org!r})")

    # Never pollute the real history with a dry run; every entry carries its model_id.
    history_path = DRYRUN_HISTORY_PATH if args.dry_run else HISTORY_PATH
    new_entries = [
        pipeline.HistoryEntry(
            due_date=args.date, id=row.id, source=row.source, kind=row.kind,
            resolution_date=row.resolution_date,
            raw_p=raw_by_qid[row.id][row.resolution_date], model_id=args.model,
        )
        for row in rows
    ]
    pipeline.append_history(history_path, new_entries)
    print(json.dumps(written, indent=2))


def _run_search_forecast(
    model: ModelSpec, specs, args, run_dir: Path | None,
) -> batch_mod.BatchOutcome:
    """Dispatch the search arm's calls: the stub under --dry-run, an existing batch under
    --resume-batch, the synchronous path under --no-batch, else a new batch."""
    if args.dry_run:
        return batch_mod.run_stub(specs, seed=args.seed)
    client = _get_client()
    build = search_mod.params_builder(args.max_searches)
    if args.resume_batch:
        return batch_mod.run_batch_resume(
            client, args.resume_batch, specs, run_dir=run_dir, server_tools=True
        )
    if args.no_batch:
        return batch_mod.run_sync(client, specs, model, build_params=build, server_tools=True)
    return batch_mod.run_batch(
        client, specs, model, run_dir=run_dir, build_params=build, server_tools=True
    )


def _pilot_report(
    args, model, rows, pilot_specs, outcome, failure_reasons, cost
) -> list[str]:
    use_batch = not args.no_batch
    n = len(pilot_specs)
    n_pause = sum(1 for r in outcome.stop_reasons.values() if r == "pause_turn")
    per_q = {
        s.qid: search_mod.question_cost_usd(outcome.usage.get(s.qid, {}), model, use_batch)
        for s in pilot_specs
    }
    kind_by_qid = {s.qid: s.kind for s in pilot_specs}
    full_specs = build_call_specs(rows)
    full_counts = {"market": 0, "dataset": 0}
    for s in full_specs:
        full_counts[s.kind] += 1
    projected, means = search_mod.project_full_cost(per_q, kind_by_qid, full_counts)
    n_search = cost["web_search_requests"]
    over = []
    max_in, max_in_allow = 0, 0
    for s in pilot_specs:
        used = outcome.usage.get(s.qid, {}).get("input_tokens", 0)
        allow = search_mod.input_allowance(s, args.max_searches)
        if used > max_in:
            max_in, max_in_allow = used, allow
        if used > allow:
            over.append(s.qid)
    max_in_line = (
        f"max per-question input tokens: {max_in} (ceiling assumed {max_in_allow} for that "
        f"call: base input + {args.max_searches} x {search_mod.SEARCH_RESULT_TOKENS_PER_SEARCH})"
        + (f"; EXCEEDED the allowance on {len(over)} question(s): {over}" if over else "")
    )
    lines = [
        f"# Search pilot {args.date} ({'dry run' if args.dry_run else 'live'})",
        f"model: {args.model}; max searches per question: {args.max_searches}; "
        f"{'batch' if use_batch else 'sync'} pricing",
        f"questions: {n} ({sum(1 for s in pilot_specs if s.kind == 'market')} market, "
        f"{sum(1 for s in pilot_specs if s.kind == 'dataset')} dataset)",
        f"total searches: {n_search}",
        f"searches per question: {n_search / n if n else 0.0:.2f}",
        f"input tokens: {cost['input_tokens']}",
        max_in_line,
        f"output tokens: {cost['output_tokens']}",
        f"actual cost USD: {cost['actual_usd']:.4f} (tokens {cost['token_usd']:.4f} + "
        f"search fee {cost['search_fee_usd']:.4f})",
        f"cost per question USD: {cost['actual_usd'] / n if n else 0.0:.4f}",
        f"projected full-set cost USD: {projected:.2f} "
        f"({full_counts['market']} market x {_fmt_mean(means['market'])} + "
        f"{full_counts['dataset']} dataset x {_fmt_mean(means['dataset'])})",
        f"pause_turn stops: {n_pause}",
        f"failures: {len(failure_reasons)}",
    ]
    return lines


def _fmt_mean(m: float | None) -> str:
    return f"${m:.4f}" if m is not None else "overall mean"


def _load_fill_from(
    path_str: str, qset_name: str, rows, selected_qids: set[str],
    model_id: str | None = None, dry_run: bool = True,
) -> dict:
    """Validate the raw file named by --fill-from and return {(id, resolution_date): forecast}
    for every row NOT selected for search. Refuses (exit 2) before any paid call."""
    path = Path(path_str)

    def refuse(msg: str):
        print(f"REFUSED: --fill-from {path}: {msg}", file=sys.stderr)
        sys.exit(2)

    if not dry_run:
        dry_dir = (OUT_DIR / DRYRUN_OUT_SUBDIR).resolve()
        if dry_dir == path.resolve() or dry_dir in path.resolve().parents:
            refuse(f"this is under the dry-run output directory {dry_dir}; stub forecasts are "
                   "never a real raw file")
    if not path.is_file():
        refuse("file not found")
    try:
        data = json.loads(path.read_text())
    except ValueError as e:
        refuse(f"not valid JSON ({e})")
    if not isinstance(data, dict):
        refuse("not a forecast file (top level is not an object)")
    expected_market_ids = {r.id for r in rows if r.kind == "market"}
    expected_dataset_question_dates: dict[str, set[str]] = {}
    for r in rows:
        if r.kind == "dataset":
            expected_dataset_question_dates.setdefault(r.id, set()).add(r.resolution_date)
    try:
        writer.validate_schema(data)
        writer.validate_filename(path)
        writer.validate_coverage(data, expected_market_ids, expected_dataset_question_dates)
    except (writer.ValidationError, TypeError, AttributeError, KeyError) as e:
        refuse(f"fails the writer's validation for this question set: {e}")
    if not str(data["model"]).endswith("(raw)"):
        refuse(f"model is {data['model']!r}; it must be the raw arm's file (model ends with '(raw)')")
    if model_id is not None and data["model"] != f"{model_id} (raw)":
        refuse(f"model is {data['model']!r}; it must be exactly {model_id + ' (raw)'!r} "
               "(the same --model, raw arm)")
    if data["question_set"] != qset_name:
        refuse(f"question_set is {data['question_set']!r}, not {qset_name!r}")
    have = {(f["id"], f["resolution_date"]): float(f["forecast"]) for f in data["forecasts"]}
    need = [(r.id, r.resolution_date) for r in rows if r.id not in selected_qids]
    missing = [k for k in need if k not in have]
    if missing:
        refuse(
            f"no forecast for {len(missing)} of {len(need)} unselected row(s), e.g. "
            f"{missing[:3]}; it must hold every row that is not searched"
        )
    return {k: have[k] for k in need}


def _write_search_usage(
    run_dir: Path, args, est_total, est_search, cost, pilot, stats, nosearch: dict | None
) -> None:
    n_actual = nosearch["actual_usd"] if nosearch else 0.0
    (run_dir / "usage.json").write_text(
        json.dumps(
            {
                "ceiling_usd": est_total.ceiling_usd,
                "search_ceiling_usd": est_search.ceiling_usd,
                "input_tokens": cost["input_tokens"],
                "output_tokens": cost["output_tokens"],
                "web_search_requests": cost["web_search_requests"],
                "token_usd": cost["token_usd"],
                "search_fee_usd": cost["search_fee_usd"],
                "actual_usd": cost["actual_usd"],
                "total_actual_usd": cost["actual_usd"] + n_actual,
                "questions_with_searches": stats["questions_with_searches"],
                "questions_zero_searches": stats["questions_zero_searches"],
                "questions_failed_searches": stats["questions_failed_searches"],
                "total_search_results": stats["total_search_results"],
                "search_tool_errors": stats["search_tool_errors"],
                "code_execution_errors": stats["code_execution_errors"],
                "kinds": getattr(args, "kinds", "all"),
                "nosearch_medium": nosearch,
                "dry_run": args.dry_run,
                "pilot": bool(pilot),
            },
            indent=2,
        )
    )


def _run_nosearch_arm(model, specs, sel_rows, args, run_dir: Path, est) -> dict:
    """The local-only no-search medium arm: the search arm's system prompt (plus the one-line
    no-search addendum) and effort, no tools. Never writes an FRI file. Returns a usage summary."""
    use_batch = not args.no_batch
    build = search_mod.nosearch_params_builder()
    sub = run_dir / "nosearch"
    resume = getattr(args, "resume_nosearch_batch", None)
    if args.dry_run:
        outcome = batch_mod.run_stub(specs, seed=args.seed)
    else:
        client = _get_client()
        if resume:
            outcome = batch_mod.run_batch_resume(client, resume, specs, run_dir=sub)
        elif args.no_batch:
            outcome = batch_mod.run_sync(client, specs, model, build_params=build)
        else:
            outcome = batch_mod.run_batch(client, specs, model, run_dir=sub, build_params=build)
        n_search = batch_mod.search_batch_error_count(outcome)
        if n_search:  # same marker as `_refuse_if_search_batch`; raises (not exits) so only this arm stops
            raise RuntimeError(
                f"REFUSED: {n_search} reply(ies) used a server tool "
                f"({batch_mod.NON_SEARCH_BATCH_ERROR!r}); the batch id given as the no-search batch "
                "is a search batch. Nothing was written for the no-search arm"
            )
    _write_raw_responses(
        run_dir / "nosearch_responses.json", outcome, args.dry_run, args.model, args.date,
        arm="nosearch_medium",
    )
    raw_by_qid, n_failures, failure_reasons = pipeline.forecast_specs(
        specs, outcome.texts, outcome.errors
    )
    (run_dir / "nosearch_forecasts.json").write_text(
        json.dumps(
            {
                "arm": "nosearch_medium",
                "note": "local only, never an FRI file; failed questions are listed in "
                "failures and are not in forecasts or the history file",
                "forecasts": [
                    {"id": r.id, "resolution_date": r.resolution_date,
                     "forecast": raw_by_qid[r.id][r.resolution_date]}
                    for r in sel_rows if r.id not in failure_reasons
                ],
                "failures": failure_reasons,
            },
            indent=2,
        )
    )
    history_path = NOSEARCH_DRYRUN_HISTORY_PATH if args.dry_run else NOSEARCH_HISTORY_PATH
    pipeline.append_history(
        history_path,
        [
            pipeline.HistoryEntry(
                due_date=args.date, id=r.id, source=r.source, kind=r.kind,
                resolution_date=r.resolution_date,
                raw_p=raw_by_qid[r.id][r.resolution_date], model_id=args.model,
            )
            for r in sel_rows if r.id not in failure_reasons
        ],
    )
    in_tok, out_tok, usd = actual_cost_usd(outcome.usage, model, use_batch)
    return {
        "ceiling_usd": est.ceiling_usd,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "actual_usd": usd,
        "questions": len(specs),
        "failures": n_failures,
    }


def cmd_search(args: argparse.Namespace) -> None:
    try:
        due_date = dt.date.fromisoformat(args.date)
    except ValueError:
        print(
            f"REFUSED: --date {args.date!r} is not a valid ISO date (expected YYYY-MM-DD)",
            file=sys.stderr,
        )
        sys.exit(2)
    _check_anon_org(args.anon_org)
    anon_slug = _derive_anon_slug(args.anon_org, args.anon_slug)
    if args.max_searches < 1:
        print("REFUSED: --max-searches must be at least 1", file=sys.stderr)
        sys.exit(2)
    pilot = args.pilot
    if pilot is not None and pilot < 1:
        print("REFUSED: --pilot K needs K >= 1", file=sys.stderr)
        sys.exit(2)
    kinds = getattr(args, "kinds", "all")
    fill_from = getattr(args, "fill_from", None)
    if kinds not in KIND_CHOICES:
        print(f"REFUSED: --kinds must be one of {KIND_CHOICES}", file=sys.stderr)
        sys.exit(2)
    if kinds == "all" and fill_from:
        print("REFUSED: --fill-from is only for --kinds dataset or market", file=sys.stderr)
        sys.exit(2)
    if pilot is not None and fill_from:
        print("REFUSED: --fill-from does nothing in a --pilot run (no file is written)", file=sys.stderr)
        sys.exit(2)
    if pilot is None and kinds != "all" and not fill_from:
        print(
            f"REFUSED: --kinds {kinds} leaves the other questions unsearched; name the raw file "
            "for the same round with --fill-from out/<date>.<slug>.1.json",
            file=sys.stderr,
        )
        sys.exit(2)
    if pilot is None and getattr(args, "resume_nosearch_batch", None) and not args.resume_batch:
        print(
            "REFUSED: --resume-nosearch-batch needs --resume-batch too on a non-pilot run (a rerun "
            "without the search batch id would start a new, paid search batch); pass both ids from "
            "the run dir: batch_id.txt (search) and nosearch/batch_id.txt (no-search)",
            file=sys.stderr,
        )
        sys.exit(2)
    nosearch = getattr(args, "nosearch_arm", None)
    if nosearch is None:
        nosearch = pilot is None and kinds != "all"
    if pilot is None:
        try:
            search_mod.check_live_date(args.date)
        except ValueError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            sys.exit(2)
    model = get_model(args.model)
    try:
        model.allowed_for_backtest(due_date)
    except CutoffUnknownError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        sys.exit(2)

    qset = load_question_set(args.date)
    all_rows, stats = normalize_question_set(qset)
    print(
        f"{args.date}: {stats.n_market_questions} market Q, {stats.n_dataset_questions} dataset Q, "
        f"{stats.n_combo_dropped} combo dropped"
    )
    kind_rows = search_mod.select_rows(all_rows, kinds)
    if not kind_rows:
        print(f"REFUSED: the round has no {kinds} questions", file=sys.stderr)
        sys.exit(2)
    # `rows` is what the output file covers; `sel_rows` is what gets searched.
    sel_rows = search_mod.pilot_rows(kind_rows, pilot, args.seed) if pilot else kind_rows
    rows = sel_rows if pilot else all_rows
    selected_qids = {r.id for r in sel_rows}
    qset_name = qset.get("question_set", f"{args.date}-llm.json")
    fill_values: dict = {}
    if fill_from:  # validated before any cost gate, run dir or paid call
        fill_values = _load_fill_from(
            fill_from, qset_name, all_rows, selected_qids, model_id=args.model, dry_run=args.dry_run
        )
        print(f"Raw fill: {len(fill_values)} unselected row(s) copied from {fill_from}")

    use_batch = not args.no_batch
    est_search = search_mod.estimate_search_cost(sel_rows, model, args.max_searches, use_batch)
    est = est_search
    print(f"Ceiling: {est_search.n_calls} calls, ${est_search.ceiling_usd:.4f} (includes search fee and results)")
    if nosearch:
        est_ns = search_mod.estimate_nosearch_cost(sel_rows, model, use_batch)
        est = search_mod.combine_estimates(est_search, est_ns)
        print(
            f"No-search medium arm: {est_ns.n_calls} calls, ${est_ns.ceiling_usd:.4f}; "
            f"total ceiling ${est.ceiling_usd:.4f}"
        )
    else:
        est_ns = None
    try:
        enforce_cap(est, args.max_usd)
    except CostCapExceededError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        sys.exit(2)

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    kind = "search-pilot" if pilot else "search"
    run_dir = RUNS_DIR / f"{ts}-{kind}-{args.date}"
    run_dir.mkdir(parents=True, exist_ok=True)

    specs = build_call_specs(sel_rows)
    n_sel_market = sum(1 for s in specs if s.kind == "market")
    (run_dir / "selection.json").write_text(
        json.dumps(
            {
                "kinds": kinds,
                "pilot": bool(pilot),
                "nosearch_arm": bool(nosearch),
                "fill_from": fill_from,
                "selected_question_ids": sorted(selected_qids),
                "counts": {
                    "selected_questions": len(specs),
                    "selected_market": n_sel_market,
                    "selected_dataset": len(specs) - n_sel_market,
                    "selected_rows": len(sel_rows),
                    "copied_rows": len(fill_values),
                    "round_questions": len({r.id for r in all_rows}),
                    "round_rows": len(all_rows),
                },
            },
            indent=2,
        )
    )
    outcome = _run_search_forecast(model, specs, args, run_dir)
    _write_raw_responses(
        run_dir / "raw_responses.json", outcome, args.dry_run, args.model, args.date, arm="search"
    )
    (run_dir / "search_log.json").write_text(json.dumps(outcome.search_log, indent=2))
    raw_by_qid, n_failures, failure_reasons = pipeline.forecast_specs(
        specs, outcome.texts, outcome.errors
    )
    rate = _failure_rate(n_failures, len(specs))
    cost = search_mod.actual_search_cost(outcome.usage, model, use_batch=use_batch)
    sstats = search_mod.search_failure_stats(
        [s.qid for s in specs], outcome.usage, outcome.search_log
    )
    _write_search_usage(run_dir, args, est, est_search, cost, pilot, sstats, None)
    print(f"Parse/stop-reason failures: {n_failures} ({rate:.1%})")
    print(
        f"Searches: {cost['web_search_requests']} total; {sstats['questions_zero_searches']} of "
        f"{len(specs)} questions with zero searches; {sstats['search_tool_errors']} search tool errors"
    )
    print(
        f"Search health: {sstats['questions_with_searches']} questions with searches, "
        f"{sstats['questions_zero_searches']} with zero searches, "
        f"{sstats['questions_failed_searches']} with failed searches (zero results or only "
        f"errors), {sstats['total_search_results']} results in total, "
        f"{sstats['code_execution_errors']} code execution error(s)"
    )

    def run_nosearch() -> dict | None:
        if not nosearch:
            return None
        try:
            ns = _run_nosearch_arm(model, specs, sel_rows, args, run_dir, est_ns)
        except Exception as e:  # noqa: BLE001 -- the local control must never block the search file
            print(f"WARNING: the no-search arm failed ({type(e).__name__}: {e}); "
                  "its results are missing, the search arm is unaffected", file=sys.stderr)
            return None
        print(
            f"No-search medium arm (local only): {ns['questions']} questions, "
            f"{ns['failures']} failures, actual ${ns['actual_usd']:.4f}"
        )
        return ns

    if pilot:
        if failure_reasons:
            _write_failures_json(run_dir / "failures.json", specs, failure_reasons, outcome)
        lines = _pilot_report(args, model, kind_rows, specs, outcome, failure_reasons, cost)
        lines += [
            f"questions with searches: {sstats['questions_with_searches']}",
            f"questions with zero searches: {sstats['questions_zero_searches']}",
            f"questions with failed searches: {sstats['questions_failed_searches']}",
            f"total search results: {sstats['total_search_results']}",
        ]
        ns = run_nosearch()
        if ns:
            lines.append(
                f"no-search medium arm actual cost USD: {ns['actual_usd']:.4f} "
                f"({ns['failures']} failures)"
            )
            _write_search_usage(run_dir, args, est, est_search, cost, pilot, sstats, ns)
        _write_report(run_dir, lines)
        print("\n".join(lines))
        print(f"Pilot: no forecast file and no history entry written; artifacts in {run_dir}")
        return

    if rate > MAX_FAILURE_RATE and not args.allow_failures:
        _write_failures_json(run_dir / "failures.json", specs, failure_reasons, outcome)
        print(
            f"REFUSED: mass failure ({n_failures}/{len(specs)} = {rate:.1%} > "
            f"{MAX_FAILURE_RATE:.0%}); see {run_dir}/failures.json; pass --allow-failures to "
            "write all-0.5-imputed files anyway",
            file=sys.stderr,
        )
        sys.exit(2)

    if cost["web_search_requests"] == 0 and not args.dry_run and not args.allow_failures:
        print(
            "REFUSED: no web search happened in the whole run, so this would be a plain "
            "no-search file labelled (search); pass --allow-failures to write it anyway",
            file=sys.stderr,
        )
        sys.exit(2)

    too_many = search_mod.too_many_failed_searches(sstats)
    if too_many and sstats["questions_with_searches"] < search_mod.MIN_SEARCHED_FOR_FAIL_RULE:
        print(
            f"WARNING: searches failed on {sstats['questions_failed_searches']} of "
            f"{sstats['questions_with_searches']} questions that searched; fewer than "
            f"{search_mod.MIN_SEARCHED_FOR_FAIL_RULE} searched, so the failed-search rule only warns",
            file=sys.stderr,
        )
    elif too_many and not getattr(args, "allow_failed_searches", False):
        n_f, n_s = sstats["questions_failed_searches"], sstats["questions_with_searches"]
        (run_dir / "failed_searches.json").write_text(
            json.dumps(sstats["failed_search_qids"], indent=2)
        )
        print(
            f"REFUSED: searches failed on {n_f} of {n_s} questions that searched "
            f"({n_f / n_s:.1%} > {search_mod.MAX_SEARCH_FAILED_FRACTION:.0%}); see "
            f"{run_dir}/search_log.json and failed_searches.json; pass --allow-failed-searches "
            "to write the file anyway (--allow-failures does not waive this)",
            file=sys.stderr,
        )
        sys.exit(2)

    expected_market_ids = {r.id for r in rows if r.kind == "market"}
    expected_dataset_question_dates: dict[str, set[str]] = {}
    for r in rows:
        if r.kind == "dataset":
            expected_dataset_question_dates.setdefault(r.id, set()).add(r.resolution_date)

    out_dir = (OUT_DIR / DRYRUN_OUT_SUBDIR if args.dry_run else OUT_DIR) / SEARCH_OUT_SUBDIR
    frows = [
        writer.ForecastRow(
            id=row.id, source=row.source,
            forecast=(
                raw_by_qid[row.id][row.resolution_date]
                if row.id in selected_qids else fill_values[(row.id, row.resolution_date)]
            ),
            resolution_date=row.resolution_date,
            reasoning="search arm" if row.id in selected_qids else FILL_REASONING,
        )
        for row in rows
    ]
    path = out_dir / writer.filename_for(args.date, args.anon_org, "search", anon_slug)
    _guard_dry_run_path(path, args.dry_run)
    writer.write_forecast_file(
        path, args.anon_org, args.model, "search", qset_name,
        frows, expected_market_ids, expected_dataset_question_dates, args.anon_org,
    )
    writer.validate_file(path, expected_market_ids, expected_dataset_question_dates)
    print(
        f"Wrote + validated {path} (organization={args.anon_org!r}, "
        f"model_organization={args.anon_org!r})"
    )

    # The imputed 0.5 stays in the FRI file but never enters the history, as in the no-search arm.
    (run_dir / "search_failed_questions.json").write_text(json.dumps(sorted(failure_reasons), indent=2))
    # Search forecasts go to their own history file, never runs/history.jsonl (the raw arm's
    # Platt training pool). Only searched rows: copied raw rows never enter it.
    history_path = SEARCH_DRYRUN_HISTORY_PATH if args.dry_run else SEARCH_HISTORY_PATH
    pipeline.append_history(
        history_path,
        [
            pipeline.HistoryEntry(
                due_date=args.date, id=row.id, source=row.source, kind=row.kind,
                resolution_date=row.resolution_date,
                raw_p=raw_by_qid[row.id][row.resolution_date], model_id=args.model,
            )
            for row in sel_rows if row.id not in failure_reasons
        ],
    )
    # The local control runs AFTER the file is written, so a slow or failed control batch
    # can never make the round miss its deadline.
    ns = run_nosearch()
    if ns:
        _write_search_usage(run_dir, args, est, est_search, cost, pilot, sstats, ns)
    print(json.dumps({"search": str(path)}, indent=2))


def cmd_validate(args: argparse.Namespace) -> None:
    path = Path(args.file)
    data = json.loads(path.read_text())
    expected_market_ids = None
    expected_dataset_question_dates = None
    qset_name = data.get("question_set")
    if qset_name:
        date_str = qset_name.split("-llm.json")[0]
        try:
            qset = load_question_set(date_str)
            rows, _stats = normalize_question_set(qset)
            expected_market_ids = {r.id for r in rows if r.kind == "market"}
            expected_dataset_question_dates = {}
            for r in rows:
                if r.kind == "dataset":
                    expected_dataset_question_dates.setdefault(r.id, set()).add(r.resolution_date)
        except DatasetFetchError:
            print("(could not fetch referenced question set; skipping coverage check)")
    writer.validate_file(path, expected_market_ids, expected_dataset_question_dates)
    print(f"OK: {path} is schema-valid" + (" and >=95% covered" if expected_market_ids else ""))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fbe")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("sets")
    sp.add_argument("--refresh", action="store_true")
    sp.set_defaults(func=cmd_sets)

    sp = sub.add_parser("plan")
    sp.add_argument("--model", required=True, help="comma-separated model ids")
    sp.add_argument("--sets", default=None, help="comma-separated due dates (default: common sets)")
    sp.add_argument("--sample", type=int, default=None)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--no-batch", action="store_true")
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("backtest")
    sp.add_argument("--models", required=True)
    sp.add_argument("--sets", default=None, help="comma-separated due dates (default: common sets)")
    sp.add_argument("--sample", type=int, default=None)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--max-usd", type=float, required=True)
    sp.add_argument("--no-batch", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--allow-failures", action="store_true")
    sp.set_defaults(func=cmd_backtest)

    sp = sub.add_parser("pick")
    sp.add_argument("--run", required=True, help="a prior `fbe backtest` run dir, e.g. runs/20261028T000000Z")
    sp.add_argument("--seed", type=int, default=7)
    sp.set_defaults(func=cmd_pick)

    sp = sub.add_parser("live")
    sp.add_argument("--model", required=True)
    sp.add_argument("--date", required=True)
    sp.add_argument("--org", required=True)
    sp.add_argument("--public-arm", choices=sorted(LIVE_ARMS), default="raw",
                    help="the one arm whose file is public (organization=--org, model_organization=Anthropic); default raw")
    sp.add_argument("--anon-org", default=None,
                    help="REQUIRED: organization AND model_organization for the two non-public arms, e.g. 'Anonymous 999'")
    sp.add_argument("--anon-slug", default=None,
                    help="filename slug for the anonymous files, [A-Za-z0-9_-]+ (default: FRI's documented anonymous-N for --anon-org 'Anonymous N')")
    sp.add_argument("--max-usd", type=float, required=True)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--no-batch", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--allow-failures", action="store_true")
    sp.add_argument("--resume-batch", default=None, help="an existing batch id to resume/poll instead of creating a new one")
    sp.add_argument("--from-raw", default=None, metavar="RUN_DIR", help="re-score from RUN_DIR/raw_responses.json (a prior live run) instead of calling the model")
    sp.set_defaults(func=cmd_live)

    sp = sub.add_parser("search", help="web-search arm for a live round (file number 2, out/search/)")
    sp.add_argument("--model", default="claude-opus-5-5")
    sp.add_argument("--date", required=True)
    sp.add_argument("--anon-org", default=None,
                    help="REQUIRED: organization AND model_organization for the file, e.g. 'Anonymous 999'")
    sp.add_argument("--anon-slug", default=None,
                    help="filename slug, [A-Za-z0-9_-]+ (default: FRI's anonymous-N for --anon-org 'Anonymous N')")
    sp.add_argument("--max-usd", type=float, required=True)
    sp.add_argument("--max-searches", type=int, default=search_mod.DEFAULT_MAX_SEARCHES,
                    help="web searches allowed per question (the tool's max_uses)")
    sp.add_argument("--pilot", type=int, default=None, metavar="K",
                    help="cost pilot on K questions, any date; writes no forecast file and no history")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--no-batch", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--allow-failures", action="store_true")
    sp.add_argument("--allow-failed-searches", action="store_true",
                    help="write the file although more than 25%% of the questions that searched had every search fail (--allow-failures does not waive this)")
    sp.add_argument("--resume-batch", default=None, help="an existing batch id to resume/poll instead of creating a new one")
    sp.add_argument("--kinds", choices=KIND_CHOICES, default="all",
                    help="search only these questions (default all); dataset or market needs --fill-from for the rest")
    sp.add_argument("--fill-from", default=None, metavar="PATH",
                    help="the raw file fbe live wrote for the same round; its forecasts fill the rows not searched (required for --kinds dataset|market, except --pilot)")
    sp.add_argument("--nosearch-arm", action=argparse.BooleanOptionalAction, default=None,
                    help="also run the local-only no-search medium control on the selected questions (default on for a non-pilot --kinds dataset|market run)")
    sp.add_argument("--resume-nosearch-batch", default=None, help="an existing no-search batch id to resume/poll")
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("validate")
    sp.add_argument("file")
    sp.set_defaults(func=cmd_validate)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
