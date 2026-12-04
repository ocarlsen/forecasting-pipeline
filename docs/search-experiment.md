# Search experiment: analysis plan

This plan is written before any question of the round it covers has resolved. It fixes what is
compared and when, so the result cannot be chosen after the data is seen.

## Design

The 2026-12-06 round searches the dataset questions only (`fbe search --kinds dataset`). Three
arms are forecast for the same dataset questions with the same model:

- **raw**: the `fbe live` raw arm (the model's default effort, no tool).
- **search**: web search on, medium effort, the search system prompt.
- **no-search medium**: the search arm's system prompt plus one sentence saying search is
  unavailable, medium effort, no tool. It is a local control and is never submitted to FRI.

Search differs from raw in three ways at once (the tool, the effort, and the system prompt). The
no-search medium arm separates them: search minus no-search medium is the effect of the tool,
and no-search medium minus raw is the effect of effort and prompt together.

Market questions are not searched in this round, so the search file submitted to FRI is a hybrid:
search forecasts on dataset rows and raw forecasts copied onto market rows. Its FRI score is
therefore not the search arm's score. The comparison below uses the dataset rows only, scored
by us.

## Primary analysis

This plan was fixed on 2026-12-04 and is committed before the round's questions are released.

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

- Rows resolved in FRI's published resolution set for the 2026-12-06 round, as downloaded on the
  look date. Unresolved rows are excluded.
- Questions whose search-arm or raw-arm answer failed (the imputed 0.5) are excluded from the
  paired comparison, and their number is counted in the report.
- Questions where search failed (see below) stay in.

### Looks

- One look, on or after 2027-01-12, after the 30-day horizon of the round has resolved and
  published.
- FRI's preliminary leaderboard will show the hybrid file's and the raw file's dataset scores
  earlier. That view is not the analysis and changes nothing in this plan.

### Later rounds

This plan covers the 2026-12-06 round alone. Any pooling with later rounds is a new plan, written
before that round's data resolves. A null result here is reported as null.

## Secondary analyses

All are descriptive, at the same look, with the same bootstrap:

- Search minus no-search medium: the search effect.
- No-search medium minus raw: the effort and prompt effect.
- The split by whether the model actually searched on a question. This is descriptive only,
  because the model chooses when to search, so the two groups are not comparable by design.

## Search failures

The search-failure rate is reported next to every result: questions with searches, with zero
searches and with failed searches (zero results returned, or only errors), from `usage.json`.
Questions where search failed stay in the primary analysis; they are not dropped or imputed.
The search file's failed-search refusal needs `--allow-failed-searches`, and a run that used it says so in the report.

## Notes

- The no-search arm's failed parses are left out of its history file, so its comparisons use the
  questions it answered; the count is reported.
- Plain Brier here is our own score on resolved dataset rows. It is not FRI's difficulty-adjusted
  index and is not compared with it.
