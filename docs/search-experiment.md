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

- Questions: dataset questions of the round.
- Comparison: the search arm minus the raw arm, in plain Brier score, on the 7-day and the 30-day
  horizons (each its own result).
- Interval: a paired bootstrap clustered by question id (all horizons of a question are resampled
  together), 4,000 draws, a 95% interval.
- Looks: one look only, on or after 2027-01-12, after the 30-day horizon of the 2026-12-06 round has
  resolved and published.
- Significant means the interval excludes zero. A difference whose interval includes zero is
  reported as not distinguishable from zero, not as "no effect".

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

## Notes

- The no-search arm's failed parses are left out of its history file, so its comparisons use the
  questions it answered; the count is reported.
- Plain Brier here is our own score on resolved dataset rows. It is not FRI's difficulty-adjusted
  index and is not compared with it.
