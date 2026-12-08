# Search experiment: analysis plan

This plan is written before any question of the rounds it covers has resolved. It fixes what is
compared and when, so the result cannot be chosen after the data is seen.

History: the plan was first fixed on 2026-12-04 for the 2026-12-06 round alone (commit 0fc2033).
It was amended on 2026-12-08, before any row of either round resolved (the first 2026-12-06 rows
resolve on 2026-12-13), to pool the 2026-12-06 and 2026-12-20 rounds and to add an exploratory
market arm in the 2026-12-20 round. The 2026-12-04 text is in the git history.

## Design

Two rounds, 2026-12-06 and 2026-12-20, with the same model. Three arms are forecast for the same
questions in each round:

- **raw**: the `fbe live` raw arm (the model's default effort, no tool).
- **search**: web search on, medium effort, the search system prompt, which tells the model to
  run at least one web search before answering (a pilot with search merely allowed saw the model
  skip it on 5 of 10 dataset questions). `max_uses` is 2 searches per question.
- **no-search medium**: the search arm's system prompt plus one addendum saying search is
  unavailable and overriding the instruction to search, medium effort, no tool. Its prompt
  differs from the search arm's by that addendum only. It is a local control and is never submitted to FRI.

Search differs from raw in three ways at once (the tool, the effort, and the system prompt). The
no-search medium arm separates them: search minus no-search medium is the effect of the tool,
and no-search medium minus raw is the effect of effort and prompt together.

What each round searches:

- **2026-12-06**: dataset questions only (`fbe search --kinds dataset`). The search file
  submitted to FRI is a hybrid: search forecasts on dataset rows and raw forecasts copied onto
  market rows, so its FRI score is not the search arm's score.
- **2026-12-20**: dataset and market questions (`fbe search --kinds all --nosearch-arm`). All
  three arms cover both kinds. The market rows are an exploratory arm (see below), not part of
  the primary.

The comparisons below use rows scored by us, never FRI's scores.

## Primary analysis

One primary result: dataset questions, the search arm minus the raw arm, in plain Brier score,
pooled over both rounds and over the 7-day and the 30-day horizons together.

- Pooling: every included dataset row of both rounds enters one row-weighted mean, as in the
  single-round plan. Rounds are not weighted separately.
- Interval: a paired bootstrap clustered by question id ACROSS rounds: a dataset question that
  appears in both rounds is one cluster holding all its rows from both rounds (its rounds and
  horizons move together). 4,000 draws, a percentile 95% interval, `random.Random(1)` as its
  first and only use of that generator. Rows are sorted by (question id, round, resolution date)
  before any resampling, so the interval does not depend on file order.
- Significant means the primary interval excludes zero. An interval that includes zero is
  reported as not distinguishable from zero, not as "no effect".
- The result is an effect of "the search arm": search plus medium effort plus the search prompt.
  It is not reported as an effect of search alone. The no-search medium arm is what separates
  them, and that comparison is secondary.

The analysis is one script, `scripts/search_experiment.py`; nothing else produces the primary
result. It is extended to take both rounds before the look, to exactly this specification. It
prints each resolution set's sha256 first and refuses (exit 2) if either set has no resolved
due+30 dataset rows.

### Inclusion

- Rows: one per dataset question, round and resolution date, where the date is the round's due
  date plus 7 or plus 30 days, resolved in FRI's published resolution set for that round, as
  downloaded at the look. Unresolved rows are excluded. The outcome is `resolved_to`.
- Values come from the SUBMITTED files of each round (the search file in `out/search/` and the
  raw file in `out/`), never from the history files.
- Questions whose search-arm or raw-arm answer failed in a round are excluded from that round's
  rows, and their number is counted in the report per round. Failure is never inferred from a
  value of 0.5 (a real answer can be 0.5). Search failures are the ids in the search run's
  `search_failed_questions.json` (answers that failed to parse, not searches that returned
  nothing); raw failures are the questions for which `pipeline.forecast_specs`, run on the live
  run's `raw_responses.json` and the round's specs, returns a failure reason.
- Questions whose searches returned no results (see below) but whose answer parsed stay in.

### Looks

- One look: the first download, on or after 2027-01-26, of FRI's 2026-12-20 resolution set that
  contains its due+30 (2027-01-19) dataset rows. The 2026-12-06 resolution set is downloaded at
  the same time. Both sha256s are recorded before any score is computed. A download without the
  due+30 rows is not the look, and the script refuses it.
- There is no separate look at the 2026-12-06 round on 2027-01-12. Its single-round result is a
  secondary, computed at this one look.
- FRI's preliminary leaderboard will show the submitted files' scores earlier. That view is not
  the analysis and changes nothing in this plan.

### If the 2026-12-20 search arm is not submitted

If the 2026-12-20 search run is refused, or its search file is not uploaded to FRI, the round
adds nothing to this experiment, and the primary is the 2026-12-06 round alone, exactly as fixed
on 2026-12-04: same specification with one round, one look at the first download on or after
2027-01-12 that contains the 2026-12-06 due+30 rows. This is decided before the round runs.

### Later rounds

This plan covers the 2026-12-06 and 2026-12-20 rounds. Any pooling with later rounds is a new
plan, written before that round's data resolves. A null result here is reported as null.

## Secondary analyses (dataset)

All are descriptive, at the same look, with the same bootstrap (a fresh seed-1 generator each),
pooled over both rounds unless stated:

- The 7-day-only and the 30-day-only differences, search minus raw.
- Each round alone, search minus raw (clustered by question id within the round).
- Search minus no-search medium: the search effect.
- No-search medium minus raw: the effort and prompt effect.
- The split by whether the model actually searched on a question (from `search_log.json`). This is descriptive only,
  because the model chooses when to search, so the two groups are not comparable by design.

## Exploratory market arm (2026-12-20 only)

The 2026-12-20 round also searches the market questions. This arm is exploratory and secondary:

- It is never reported as a primary result, and no significance claim is made from it. One round
  cannot reach significance on market questions (the 2026-12-04 power analysis: only dataset
  questions can, in one round), and the prompt already shows the model the freeze-date market
  price, so no arm is an independent forecast of the market.
- Analysis, descriptive only, at the same look: on market questions of the 2026-12-20 round that
  are resolved in the resolution set downloaded at the look, plain Brier of search, raw and
  no-search medium, the differences search minus raw and search minus no-search medium with the
  same bootstrap (a fresh seed-1 generator each, clustered by question id), and the
  market-copier (the freeze-date price) on the same rows for reference. Row and question counts,
  and the count of market questions unresolved at the look, are reported with it.
- The same failure exclusions as the primary apply, per question.
- It is reported as "on these N rows", never as the search arm beating, tying or matching the
  market.

## Search failures

The search-failure rate is reported next to every result, per round and per kind: questions with
searches, with zero searches and with failed searches (zero results returned, or only errors),
from `usage.json`. Questions whose searches returned no results stay in the analysis if the
answer parsed; they are not dropped or imputed.

## Notes

- The no-search arm's failed parses are left out of its history file, so its comparisons use the
  questions it answered; the count is reported.
- Plain Brier here is our own score on resolved rows. It is not FRI's difficulty-adjusted index
  and is not compared with it.
