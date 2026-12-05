# Search experiment: analysis plan

This plan is written before any question of the round it covers has resolved. It fixes what is
compared and when, so the result cannot be chosen after the data is seen.

## Design

The 2026-12-06 round searches the dataset questions only (`fbe search --kinds dataset`). Three
arms are forecast for the same dataset questions with the same model:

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

Market questions are not searched in this round, so the search file submitted to FRI is a hybrid:
search forecasts on dataset rows and raw forecasts copied onto market rows. Its FRI score is
therefore not the search arm's score. The comparison below uses the dataset rows only, scored
by us.

## Primary analysis

This plan was fixed on 2026-12-04 and is committed before the round's questions are released.

The analysis is one script, `scripts/search_experiment.py`; nothing else produces the primary
result:

```
.venv/bin/python scripts/search_experiment.py \
  --search-file out/search/2026-12-06.<slug>.2.json --raw-file out/2026-12-06.OwenCarlsen.1.json \
  --search-run runs/<ts>-search-2026-12-06 --live-run runs/<ts>-live-2026-12-06 \
  --resolution-set <the downloaded 2026-12-06 resolution set>
```

It prints the resolution set's sha256 first, refuses (exit 2) if the set has no resolved due+30
rows, and sorts the rows by (question id, resolution date) before any resampling, so the
interval does not depend on file order. The primary uses `random.Random(1)` as its first and only
use of that generator; each secondary uses its own fresh `random.Random(1)`.

- One primary result: dataset questions, the search arm minus the raw arm, in plain Brier score,
  pooled over the 7-day and the 30-day horizons together.
- Interval: a paired bootstrap clustered by question id (all horizons of a question move
  together), 4,000 draws, a percentile 95% interval, seed 1, computed with `paired_bootstrap` in
  `scripts/bootstrap.py` (`random.Random(1)`).
- The 7-day-only and the 30-day-only differences are secondary and descriptive.
- Significant means the primary interval excludes zero. An interval that includes zero is
  reported as not distinguishable from zero, not as "no effect".
- The result is an effect of "the search arm": search plus medium effort plus the search prompt.
  It is not reported as an effect of search alone. The no-search medium arm is what separates
  them, and that comparison is secondary.

### Inclusion

- Rows: one per dataset question and resolution date, where the date is the due date plus 7 or
  plus 30 days, resolved in FRI's published resolution set for the 2026-12-06 round, as
  downloaded at the look. Unresolved rows are excluded. The outcome is `resolved_to`.
- Values come from the SUBMITTED files (the search file in `out/search/` and the raw file in
  `out/`), never from the history files.
- Questions whose search-arm or raw-arm answer failed are excluded from the paired comparison,
  and their number is counted in the report. Failure is never inferred from a value of 0.5 (a
  real answer can be 0.5). Search failures are the ids in the search run's
  `search_failed_questions.json` (answers that failed to parse, not searches that returned nothing); raw failures are the questions for which
  `pipeline.forecast_specs`, run on the live run's `raw_responses.json` and the round's specs,
  returns a failure reason.
- Questions whose searches returned no results (see below) but whose answer parsed stay in.

### Looks

- One look: the first download of FRI's 2026-12-06 resolution set on or after 2027-01-12 that
  contains the due+30 rows. Its sha256 is recorded before any score is computed (the script
  prints it first). A download without the due+30 rows is not the look, and the script refuses it.
- FRI's preliminary leaderboard will show the hybrid file's and the raw file's dataset scores
  earlier. That view is not the analysis and changes nothing in this plan.

### Later rounds

This plan covers the 2026-12-06 round alone. Any pooling with later rounds is a new plan, written
before that round's data resolves. A null result here is reported as null.

## Secondary analyses

All are descriptive, at the same look, with the same bootstrap (a fresh seed-1 generator each):

- The 7-day-only and the 30-day-only differences, search minus raw.

- Search minus no-search medium: the search effect.
- No-search medium minus raw: the effort and prompt effect.
- The split by whether the model actually searched on a question (from `search_log.json`). This is descriptive only,
  because the model chooses when to search, so the two groups are not comparable by design.

## Search failures

The search-failure rate is reported next to every result: questions with searches, with zero
searches and with failed searches (zero results returned, or only errors), from `usage.json`.
Questions whose searches returned no results stay in the primary analysis if the answer parsed; they are not dropped or imputed.

## Notes

- The no-search arm's failed parses are left out of its history file, so its comparisons use the
  questions it answered; the count is reported.
- Plain Brier here is our own score on resolved dataset rows. It is not FRI's difficulty-adjusted
  index and is not compared with it.
