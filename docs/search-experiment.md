# Search experiment: analysis plan

This plan is written before any row used in its primary analysis has resolved. It fixes what is
compared and when, so the result cannot be chosen after the data is seen.

History: the plan was first fixed on 2026-12-04 for the 2026-12-06 round alone (commit 0fc2033).
It was amended on 2026-12-08, before any row of either round resolved (the first 2026-12-06 rows
resolve on 2026-12-13), to pool the 2026-12-06 and 2026-12-20 rounds and to add an exploratory
market arm in the 2026-12-20 round. It was amended again on 2026-12-26, to make the 2026-12-20
round alone the primary (next section). The earlier texts are in the git history.

### Amendment of 2026-12-26: 2026-12-20 alone is the primary

- **Decision.** The primary result uses the 2026-12-20 round alone. The 2026-12-06 round is
  reported separately, as a secondary. No estimate that combines the two rounds is computed
  anywhere, primary or secondary.
- **Reason.** The setup changed between the rounds, so they do not test the same thing. In
  2026-12-20 the search tool ran with `allowed_callers: ["direct"]` (#23), so there was no dynamic
  filtering, and the search and no-search medium arms shared a new system-prompt note (#22,
  shortened in #23).
- **Cost.** The primary has about half the data the pooled plan had, so a small effect is more
  likely to go undetected.
- **Timing.** The amendment was made before any 2026-12-20 dataset row resolved: the first ones
  resolve on 2026-12-27. Some 2026-12-20 market questions may already have closed; none has been
  scored by us, and they are not in the primary.
- **What had been seen.** Some 2026-12-06 rows had resolved and been scored. On 2026-12-21 an
  automated weekly check of our submitted files reported plain Brier for that round's raw and
  search files on 190 resolved dataset questions, and the author read it before making this
  decision. Analysing 2026-12-20 alone had already been recommended in the project notes on
  2026-12-20 (UTC), because of the changed setup and before that check ran. The 2026-12-06 result is therefore not a blind
  one, and it is reported with that caveat.
- **Unchanged.** The look date, and the comparison: dataset questions, search minus raw, plain
  Brier, the 7-day and 30-day horizons together.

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
  the primary. The search arm will be run in this round.

Run directories used: for 2026-12-06, the search run `20261206T003704Z-search-2026-12-06` (the
resumed run: its search file, `search_log.json` and `search_failed_questions.json` are identical
to the first attempt's, and it alone holds the no-search arm's forecasts) and the live run
`20261206T001722Z-live-2026-12-06`. For 2026-12-20 (uploaded 2026-12-19, PT):

- Live run: `20261220T001059Z-live-2026-12-20` (raw and Platt files uploaded).
- Search run: `20261220T013742Z-search-2026-12-20`. It wrote the uploaded search file and holds
  the no-search arm's forecasts (`nosearch/`). It was run without `--allow-failures`, and 1 of 485
  answers failed to parse (`DGS20`: only the first resolution date answered).
- Discarded search run: `20261220T003635Z-search-2026-12-20`, run earlier the same day. It was
  never uploaded. Every question's dynamic-filtering code errored at least once (804 errors), and
  61 of 485 answers said the search had failed (issue #20). The decision to discard it was made
  before any question resolved. Its search file is kept at
  `out/search/discarded/2026-12-20.anonymous-106.2.run1-20261220T003635Z.json`.
- Pilots on the 2026-12-20 set (no forecast file, no history):
  - `20261220T011209Z-search-pilot-2026-12-20`: diagnosis, with the full logging of #21.
  - `20261220T012339Z-search-pilot-2026-12-20`: the prompt note of #22.
  - `20261220T013549Z-search-pilot-2026-12-20`: direct calls (#23), 0 code errors.

**The 2026-12-20 arms differ from 2026-12-06.** Between the two rounds the setup changed in two
ways:

- the search tool now runs with `allowed_callers: ["direct"]` (#23), so there is no dynamic
  filtering;
- the search and no-search medium arms share a new system-prompt note (#22, shortened in #23).

This is why the two rounds are analysed separately.

The comparisons below use rows scored by us, never FRI's scores.

## Primary analysis

One primary result: dataset questions of the 2026-12-20 round, the search arm minus the raw arm,
in plain Brier score, over the 7-day and the 30-day horizons together.

- Every included dataset row of the round enters one row-weighted mean, as in the 2026-12-04
  single-round plan. No 2026-12-06 row enters it.
- Interval: a paired bootstrap clustered by question id (a question's 7-day and 30-day rows move
  together). 4,000 draws, a percentile 95% interval, `random.Random(1)` as its first and only use
  of that generator, computed with `paired_bootstrap` in `scripts/bootstrap.py` with the question
  id as the cluster key. Rows are sorted by (question id, resolution date) before any resampling,
  so the interval does not depend on file order.
- Significant means the primary interval excludes zero. An interval that includes zero is
  reported as not distinguishable from zero, not as "no effect".
- The result is an effect of "the search arm": search plus medium effort plus the search prompt.
  It is not reported as an effect of search alone. The no-search medium arm is what separates
  them, and that comparison is secondary.

The analysis is one script, `scripts/search_experiment.py`; nothing else produces the primary
result. Before the look it is extended to take both rounds and analyse each one separately, to
exactly this specification (issue #15). That work is developed and tested against synthetic fixtures only, and is merged
before any real resolution set is passed to it. It prints each resolution set's sha256 first and
refuses (exit 2) if either set has no resolved due+30 dataset rows.

### Inclusion

These rules apply to each round separately, for the primary and for the secondaries.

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
- There is no separate look at the 2026-12-06 round on 2027-01-12. Its result is a secondary,
  computed at this one look.
- FRI's preliminary leaderboard will show the submitted files' scores earlier. That view is not
  the analysis and changes nothing in this plan.
- Our own weekly check of submitted files does not score the 2026-12-20 round before the look.
  It has already scored the 2026-12-06 round and may do so again; that changes nothing in this
  plan either.

### No fallback to the 2026-12-06 round

The 2026-12-08 plan made the 2026-12-06 round alone the primary if the 2026-12-20 round had no
usable search arm. That fallback no longer applies. Both files it required exist from runs on the
2026-12-20 due date (UTC): the raw file of a completed `fbe live` run, and a search file covering
all 250 dataset questions from a completed `fbe search` run without `--allow-failures` (the run
directories are listed above).

The 2026-12-06 round is never the primary, whatever either round shows. If FRI never publishes the
2026-12-20 due+30 dataset rows, there is no primary result, and the report says so.

### Later rounds

This plan covers the 2026-12-06 and 2026-12-20 rounds. Any pooling with later rounds is a new
plan, written before that round's data resolves. A null result here is reported as null.

## Secondary analyses (dataset)

All are descriptive, at the same look, with the same bootstrap (a fresh seed-1 generator each,
clustered by question id within the round). Each is computed for one round at a time, and the
two rounds are never combined.

For the 2026-12-06 round, search minus raw over both horizons together: the primary's
specification applied to that round. It is not a second primary, and no significance claim is made
from it.

For each round separately:

- The 7-day-only and the 30-day-only differences, search minus raw.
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
  market-copier (the freeze-date price) on the same rows for reference. Intervals are labelled
  "descriptive interval". Row and question counts, and the count of market questions unresolved
  at the look, are reported with it.
- Caveats reported with it: the search arm is told to look for the most recent value, price or
  news, so it can read a market price newer than the freeze-date price shown to every arm; a gap
  between search and raw or the copier may be price freshness, not forecasting. Only markets
  that close by the look are scored, a short-dated subset that is not representative of the
  round's market questions.
- The same failure exclusions as the primary apply, per question.
- It is reported as "on these N rows", never as the search arm beating, tying or matching the
  market.

## Search failures

The search-failure rate is reported next to every result, per round and per kind: questions with
searches, with zero searches and with failed searches (zero results returned, or only errors),
from `usage.json` for the run totals and from `search_log.json` joined to the question set for
the split by kind. Questions whose searches returned no results stay in the analysis if the
answer parsed; they are not dropped or imputed.

## Notes

- The no-search arm's failed parses are left out of its history file, so its comparisons use the
  questions it answered; the count is reported.
- The intervals treat questions as independent. Different questions share drivers, so each
  round's intervals are conditional on that round's window (2026-12-06 to 2027-01-05, and
  2026-12-20 to 2027-01-19) and on question-level independence, and may be too narrow.
- The two rounds are not independent of each other: their windows overlap, and 51 of each round's
  250 dataset question ids appear in both. Agreement between them is not an independent
  replication.
- Plain Brier here is our own score on resolved rows. It is not FRI's difficulty-adjusted index
  and is not compared with it.
