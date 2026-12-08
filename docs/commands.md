# Commands

Every subcommand and flag of the `fbe` command, as defined in `fbe/cli.py`.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...   # only read from the env; never from a .env file
```

## The commands

```bash
fbe sets                                                    # list published sets + resolution counts
fbe plan --model claude-haiku-4-5,claude-sonnet-5,claude-opus-5-5 \
         --sample 150                                       # $0 ceiling estimate; --sets optional
fbe backtest --models claude-haiku-4-5,claude-sonnet-5,claude-opus-5-5 \
             --sets 2026-09-27,2026-10-11 --sample 50 --max-usd 5 --dry-run
fbe pick --run runs/20261028T002210Z                         # reads that backtest's scores.json
fbe live --model claude-haiku-4-5 --date 2026-11-08 \
         --org ocarlsen --anon-org "Anonymous 999" \
         --max-usd 60                                        # writes out/<date>.ocarlsen.1.json (public raw)
                                                             # + out/<date>.anonymous-999.{2,3}.json
fbe search --model claude-opus-5-5 --date 2026-11-22 --anon-org "Anonymous 999" \
           --max-usd 10 --pilot 10                          # cost pilot, any date, no forecast file
fbe search --model claude-opus-5-5 --date 2026-11-22 --anon-org "Anonymous 999" \
           --max-usd 190                                    # due date only; writes out/search/<date>.anonymous-999.2.json
                                                            # 190 is above the batch ceiling of a 250+250 Opus 5.5 round
                                                            # (~$181 with --max-searches 2; ~$352 with --no-batch)
fbe search --model claude-opus-5-5 --date 2026-11-22 --anon-org "Anonymous 999" \
           --kinds dataset --fill-from out/2026-11-22.ocarlsen.1.json \
           --max-usd 130                                    # dataset questions only (search + the local no-search
                                                            # control); the other rows are copied from the raw file
fbe search --model claude-opus-5-5 --date 2026-11-22 --anon-org "Anonymous 999" \
           --kinds dataset --max-usd 20 --pilot 8           # partial-search pilot: no --fill-from needed
fbe validate out/2026-11-08.ocarlsen.1.json
```

| command | required | optional |
|---|---|---|
| `fbe sets` | | `--refresh` re-fetches the set list and resolution sets instead of using the cache |
| `fbe plan` | `--model` (comma-separated ids) | `--sets`, `--sample N`, `--seed` (default 42), `--no-batch` |
| `fbe backtest` | `--models` (comma-separated ids), `--max-usd` | `--sets`, `--sample N`, `--seed` (default 42), `--no-batch`, `--dry-run`, `--allow-failures` |
| `fbe pick` | `--run` (a backtest run dir) | `--seed` (default 7; shuffles the A/B/C labels) |
| `fbe live` | `--model`, `--date`, `--org`, `--anon-org`, `--max-usd` | `--public-arm` (default `raw`), `--anon-slug SLUG`, `--seed` (default 42), `--no-batch`, `--dry-run`, `--allow-failures`, `--resume-batch ID`, `--from-raw RUN_DIR` |
| `fbe search` | `--date`, `--anon-org`, `--max-usd` | `--model` (default `claude-opus-5-5`), `--anon-slug SLUG`, `--max-searches N` (default 2), `--pilot K`, `--kinds {all,dataset,market}` (default `all`), `--fill-from PATH`, `--nosearch-arm` / `--no-nosearch-arm`, `--seed` (default 42), `--no-batch`, `--dry-run`, `--allow-failures`, `--resume-batch ID`, `--resume-nosearch-batch ID` |
| `fbe validate` | `FILE` | |

`plan` takes `--model`; `backtest` takes `--models`. Both accept a comma-separated list.

## Cost cap

`--max-usd` is required on `backtest` and `live` (no default, even under `--dry-run`), so there is
no accidental unbounded metered run.

On `backtest` the cap is cumulative on actual spend: before each (model, set) round the run refuses
if spent-so-far plus that round's ceiling would cross the cap, and stops there. The full-run
ceiling is only a warning, because thinking-model ceilings run far above actual spend.

On `live` the cap applies to the ceiling of the one round, so it refuses to start if the ceiling
exceeds `--max-usd`. A 500-question Opus 5.5 round ceilings at about $51, so pass `--max-usd` of at
least that.

## Which sets

`--sets` is optional on `plan` and `backtest`. When omitted, it defaults to the intersection of
(every requested model's cutoff allows that set) and (that set has at least one resolved row).
When you pass `--sets` and some requested model cannot use one of them because its cutoff forbids
it, the command refuses with a named model and set rather than skipping it. Both cases print
`comparing on N common sets: [...]`.

`pick` compares on the sets where every model in the run has a recorded score; a set one model
skipped or refused does not count.

## Batch, sync, dry run

Every metered path defaults to the Message Batches API (50% off); `--no-batch` forces the
synchronous fallback. `--dry-run` replaces the Anthropic call with a deterministic stub model
everywhere, so the entire pipeline, including the cost-cap check, runs for $0.

A batch's id is written to the run dir immediately after creation, before polling starts, so a
crash mid-poll never loses the only pointer to an already-billed batch. `--resume-batch ID` on
`live` resumes polling and fetching an existing batch instead of creating a new one.

## Mass-failure refusal

If more than 2% of a round's calls fail (truncated or unparseable reply, a `stop_reason` of
`max_tokens` or `refusal`, or a missing batch result), `fbe live` refuses to write the three
submission files at all, and `fbe backtest` refuses to score that one (model, set) round. Without
this, a double-digit share of "forecasts" could be the 0.5 imputation wearing a validated schema.
Every failure's id, reason and `stop_reason` (when known) are written to `failures.json` in the
run dir. `--allow-failures` overrides the refusal when you have already seen why and want the
imputed file anyway.

## History files

`fbe backtest` and `fbe live` (both without `--dry-run`) record every round's raw forecasts, tagged
with `model_id`, in `runs/history.jsonl`. Rows are keyed by model, set, source, question and
horizon, so re-running a round replaces its earlier rows instead of duplicating them. `--dry-run`
writes to `runs/history.dryrun.jsonl` the same way, so a rehearsal never pollutes the real calibration history. `fbe live` prints
`Platt fit on N market / M dataset rows` plus either the fitted (a, b) or the identity reason.

## Running live for real

1. `fbe plan ...` first. It is free and prints the ceiling before anything else runs.
2. `export ANTHROPIC_API_KEY=...` (never committed, never read from a file).
3. `fbe live --model <id> --date <due-date> --org <name> --anon-org <anonymous name> --max-usd <cap>`.
   FRI allows one public file per team per round. The `--public-arm` file (default `raw`) gets
   `organization` `<name>` and `model_organization` `Anthropic`; the other two get the anonymous
   name in both fields. Their filename slug defaults to FRI's documented `anonymous-N` when the
   anonymous name is `Anonymous N`; `--anon-slug` overrides it and is required for any other name.
   It refuses to start without `--anon-org`, and refuses if
   the ceiling exceeds `--max-usd`, refuses to write if more than 2% of calls failed, otherwise
   writes and validates the three files under `out/` and appends the round's raw forecasts to
   `runs/history.jsonl` for the next round's Platt fit.
4. Submit the three files. `model` cannot change after posting, so pick it first with
   `fbe backtest` (all candidates, same sets) and then `fbe pick --run <that run dir>`. `pick`
   only reads recorded scores; it never calls a model.

## The search arm

`fbe search` forecasts one live round with the same prompt and schema as `raw` plus the
`web_search_20260209` tool, with `--max-searches` (default 2) as the tool's `max_uses` per
question. `fbe live` and `fbe backtest` are unchanged and never attach a tool.

- **Date guard.** A run without `--pilot` is refused unless `--date` is today's date in UTC. A
  live round publishes its set at 0:00 UTC on the due date and forecasts are due at 23:59:59 UTC
  the same day, so any other date would let search see outcomes.
- **Pilot.** `--pilot K` takes K questions (about half market and half dataset, chosen with
  `--seed`) on any date. It writes no forecast file and no history entry. It writes the raw
  responses, `usage.json`, `search_log.json` and `report.md` to the run dir, and prints the
  question count, total searches, searches per question, tokens, actual cost, cost per question,
  the projected cost of the full set (market and dataset scaled separately), the number of
  `pause_turn` stops and the number of failures.
- **Cost ceiling.** `--max-usd` gates the token ceiling plus, per call, `--max-searches` times
  $0.01 plus an allowance of 60,000 search-result input tokens per allowed search at the model's
  input rate (batch-discounted when batching). The actual cost adds $0.01 per
  `web_search_requests` reported in the response usage. `usage.json` records searches and the
  search fee separately.
- **Zero searches.** A non-pilot run prints total searches, the number of questions with zero
  searches and the number of search tool errors, and refuses to write the file if the whole run
  made no search (unless `--allow-failures`).
- **Re-scoring and resuming.** The search run dir's `raw_responses.json` carries `"arm": "search"`
  and `fbe live --from-raw` refuses it. `fbe search` has no `--from-raw`. `--resume-batch` should take a batch id from that command's own run dir
  (`batch_id.txt`). `fbe live` and `fbe backtest` refuse a search batch's results however few replies
  used search: if ANY reply is recorded as `server tool use in a non-search batch` (one shared
  constant, `fbe.batch.NON_SEARCH_BATCH_ERROR`), the command exits 2 with `REFUSED` before it writes
  any file or history, whatever `--allow-failures` says and whatever the failure rate is. The same
  check covers `fbe live --from-raw`.
- **Failures.** The answer is read from the final text block. A `pause_turn` stop means the turn
  did not finish and is counted as a failure; this version does not continue it. `refusal` and
  `max_tokens` are failures as on `live`. An error object in a search result is logged in
  `search_log.json`, not raised. The 2% mass-failure refusal applies.
- **Partial search (`--kinds`).** `--kinds dataset` or `--kinds market` sends search calls only for
  that kind. The default `all` is today's behaviour exactly. A non-pilot partial run needs
  `--fill-from PATH`, the public raw file `fbe live` wrote for the same round (for example
  `out/<date>.<slug>.1.json`); it is refused (exit 2) before any paid call, cost gate or run dir
  unless the file parses with the writer's validation for the same question set, its `question_set`
  matches, its `model` is exactly `<--model> (raw)`, it is not under `out/dryrun/` (unless the run is a `--dry-run`), and it has a forecast for every row that is not searched
  (a market id, or a dataset id plus resolution date). The search file then holds the search
  forecast for the selected rows and the copied raw value for the rest (reasoning
  `raw arm (copied, not searched)`); everything else about it is as below. Only the selected rows
  go to `runs/history_search.jsonl`. The run dir gets `selection.json` (kinds, selected question
  ids, counts). `--fill-from` is refused with `--kinds all` and with `--pilot`.
- **No-search medium control (`--nosearch-arm`).** On by default for a non-pilot run with `--kinds`
  other than `all`; `--no-nosearch-arm` turns it off, `--nosearch-arm` turns it on in a pilot. For
  the same selected questions it runs a second batch with the search arm's system prompt, the same
  medium effort and no tools. The prompts differ by one sentence: because
  `SEARCH_SYSTEM_INSTRUCTIONS` tells the model to run at least one web search, the control's prompt ends with
  "Web search is not available for this call; ignore the instruction to search and answer from the information given." Its results are
  LOCAL ONLY and never an FRI file: `nosearch_responses.json` and `nosearch_forecasts.json` in the
  run dir, and `runs/history_nosearch_medium.jsonl` (failed questions are listed in the forecasts
  file and left out of the history). It runs after the search file is written, so a slow or failed
  control never delays the file; its failures are printed and recorded in `usage.json`, not
  blocking. Its ceiling (no search allowance) is added to the search ceiling for `--max-usd`, and
  `usage.json` has a separate `nosearch_medium` entry plus `total_actual_usd`.
  `--resume-nosearch-batch ID` resumes its batch. On a non-pilot run it is refused (exit 2, before
  any call) unless `--resume-batch` is given too; pass both ids from the run dir, `batch_id.txt`
  (search) and `nosearch/batch_id.txt` (no-search). A non-pilot rerun is refused after the due date
  in UTC (the live date guard), so the no-search batch must be collected on the due date. The
  no-search resume applies the same check as `fbe live`: if the batch id given is a search batch
  (any reply used a server tool), the no-search arm stops with a warning and writes nothing for
  itself (the `batch_id.txt` and `batch_id_map.json` the resume wrote in `nosearch/` are renamed
  to `*.refused`, so the run dir never offers the wrong id); the search file already written is untouched.
- **Search health.** For every question the log records the number of `web_search_tool_result`
  blocks, the results returned in them, the web search error codes and any error in a
  `code_execution_tool_result` block (the dynamic-filtering step: an `error_code`, or a nonzero
  `return_code` with its `stderr`). A question "searched" when it issued a search query or its usage
  reports web search requests; its search "failed" when it searched but got zero results or only
  errors. The run prints and `usage.json` records: questions with searches, with zero searches,
  with failed searches, total results. A non-pilot run is refused (exit 2) when more than 25% of the
  questions that searched had failed searches, unless `--allow-failures`.
- **Output.** One file, arm `search`, `model` `"<model-id> (search)"`, file number 2, with
  `--anon-org` as both `organization` and `model_organization`. It goes to `out/search/` (or
  `out/dryrun/search/` under `--dry-run`) so it can never overwrite the control file `fbe live`
  writes in `out/`. Its forecasts are appended to `runs/history_search.jsonl`, never to
  `runs/history.jsonl`; questions whose answer failed (imputed 0.5 in the FRI file) are left out of
  the history, as in the no-search arm, and listed in the run dir's `search_failed_questions.json`. `search_log.json` holds each question's queries and result URLs with
  `page_age` when present, plus the counts above.

## A dataset-only search round

Budget allows searching only part of a round, and dataset questions are cheaper and resolve within
weeks, so a live round can search just those. A full 250-dataset-question Opus 5.5 round with the
no-search control has a batch ceiling of about $126.5 ($95.7 search + $30.7 control, computed
from the constants in `fbe/search.py` and `fbe/cost.py` on the 2026-11-22 set, with `--max-searches 2`),
so use `--max-usd 130`. In order:

```bash
# 1. as usual, fbe live writes the three files, raw (.1) is the public one
fbe live --model claude-opus-5-5 --date <due> --org <name> --anon-org "Anonymous 999" --max-usd 60
# 2. on the due date (UTC), search the dataset questions and copy raw for the rest
fbe search --model claude-opus-5-5 --date <due> --anon-org "Anonymous 999" \
           --kinds dataset --fill-from out/<due>.<name-slug>.1.json --max-usd 130
```

To search every question instead, use `--kinds all` (no `--fill-from`) and turn the control on
with `--nosearch-arm`, which is off by default for `--kinds all`. On the 2026-12-06 set (245
market + 250 dataset questions) that ceiling is about $229.9 ($179.3 search + $50.6 control), so
use `--max-usd 245`: a 250 + 250 set's ceiling is about $232 to $237. The ceiling is a worst case;
the 2026-12-06 dataset run (search + control) cost 16.6% of its own ($21.05 of $126.46).

The analysis plan is in [search-experiment.md](search-experiment.md).

## Output files

`fbe live` writes `out/<date>.<org>.1.json` (raw), `.2.json` (control) and `.3.json` (platt). Each
file's `model` field is `"<model-id> (raw|control|platt)"`. `fbe validate` checks the schema and,
when it can fetch the referenced question set, that at least 95% of market and of dataset
questions are covered.
