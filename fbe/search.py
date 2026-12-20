"""The web-search arm (live rounds only): the `raw` arm's prompt and schema, plus Anthropic's
server-side web search tool.

`fbe/forecast.py` keeps its promise that raw and backtest requests never carry a tool. Only
the functions here attach one, and only `fbe search` calls them. A backtest cannot measure
this arm: search on a past date would see the outcomes.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
import random

from fbe.cost import CHARS_PER_TOKEN, CostEstimate, _input_chars, estimate_cost
from fbe.data import NormalizedRow
from fbe.forecast import CallSpec, build_prompt, build_request_params
from fbe.models import ModelSpec

WEB_SEARCH_TOOL_TYPE = "web_search_20260209"
DEFAULT_MAX_SEARCHES = 2

# At effort "low" (Opus 5.5's default) the model skipped the search entirely in smoke calls; at
# "medium" it searched. Search requests therefore always send this effort, whatever the model's
# default_effort. Raw and backtest requests keep the model default.
SEARCH_EFFORT = "medium"

# $10 per 1,000 searches.
SEARCH_FEE_USD = 0.01

# Conservative allowance of search-result input tokens per allowed search, so the --max-usd
# gate stays a true ceiling. Priced at the model's input rate (batch-discounted when batching).
SEARCH_RESULT_TOKENS_PER_SEARCH = 60_000

# How to read a search that errors (issue #20). In the Dec 20 round 61 of 485 answers said the
# search had failed and ignored results that had come back. No number here: `--max-searches` sets
# the cap. It is part of the shared instructions, so the no-search arm gets it too and the arms
# still differ only by the tool and NOSEARCH_ADDENDUM.
SEARCH_TOOL_NOTE = (
    " Searches are capped per question: run only the ones you need, and stop when the tool "
    "reports a limit. If a search returns an error, the results already returned are still "
    "valid: use them, and do not say the search failed."
)

SEARCH_SYSTEM_INSTRUCTIONS = (
    "You are a careful, calibrated forecaster for the ForecastBench benchmark. You will be "
    "given one question (or, for a dataset question, several resolution dates for the same "
    "underlying question) with its background, resolution criteria, and the most recently "
    "observed/market value as of the freeze date. Before answering, run at least one web search "
    "for the most recent value, price or news relevant to the question. Respond ONLY with your best-calibrated "
    "probability that the question resolves YES (or, for a numeric/threshold dataset question, "
    "that the stated condition holds), for each resolution date asked. Use the full [0,1] range; "
    "do not default to 0.5 out of caution."
    + SEARCH_TOOL_NOTE
)


# The no-search medium arm (a local control, never an FRI file) sends SEARCH_SYSTEM_INSTRUCTIONS,
# which tells the model to search, so it gets this one extra sentence overriding that. That is
# the only difference between its system prompt and the search arm's.
NOSEARCH_ADDENDUM = (
    " Web search is not available for this call; ignore the instruction to search and answer "
    "from the information given."
)

# `fbe search` refuses a run when more than this share of the questions that searched had every
# search fail (zero results returned, or only error objects).
MAX_SEARCH_FAILED_FRACTION = 0.25


# Direct calls only, no dynamic filtering (issue #20). On web_search_20260209 `allowed_callers`
# defaults to code execution: the model writes Python that calls web_search() in a sandbox. In
# the Dec 20 pilots that code crashed at least once on every question (it indexed the JSON string
# web_search() returns as a list, or looped past max_uses), and a prompt hint did not stop the
# first-step crash. Anthropic's web search docs: "To call web search directly, without dynamic
# filtering, set `allowed_callers: ["direct"]`."
WEB_SEARCH_ALLOWED_CALLERS = ["direct"]


def search_tool(max_searches: int) -> dict:
    return {
        "type": WEB_SEARCH_TOOL_TYPE,
        "name": "web_search",
        "max_uses": max_searches,
        "allowed_callers": list(WEB_SEARCH_ALLOWED_CALLERS),
    }


def build_search_request_params(
    spec: CallSpec, model: ModelSpec, max_searches: int = DEFAULT_MAX_SEARCHES,
    max_tokens: int | None = None,
) -> dict:
    """The raw arm's request (same prompt, same output schema) with the search system
    instructions and the web search tool."""
    params = build_request_params(spec, model, max_tokens)
    params["system"] = SEARCH_SYSTEM_INSTRUCTIONS
    assert params["messages"][0]["content"] == build_prompt(spec)
    params["tools"] = [search_tool(max_searches)]
    if "effort" in params["output_config"] or model.thinking_mode != "none":
        params["output_config"]["effort"] = SEARCH_EFFORT
    return params


def build_nosearch_request_params(
    spec: CallSpec, model: ModelSpec, max_tokens: int | None = None
) -> dict:
    """The search arm's request with NO tool: same prompt, schema and medium effort, and the
    search system instructions plus the one-line no-search addendum."""
    params = build_request_params(spec, model, max_tokens)
    params["system"] = SEARCH_SYSTEM_INSTRUCTIONS + NOSEARCH_ADDENDUM
    assert params["messages"][0]["content"] == build_prompt(spec)
    assert "tools" not in params
    if "effort" in params["output_config"] or model.thinking_mode != "none":
        params["output_config"]["effort"] = SEARCH_EFFORT
    return params


def nosearch_params_builder():
    """A `build_params(spec, model)` callable for fbe.batch (the no-search medium arm)."""
    return lambda spec, model: build_nosearch_request_params(spec, model)


def params_builder(max_searches: int):
    """A `build_params(spec, model)` callable for fbe.batch."""
    return lambda spec, model: build_search_request_params(spec, model, max_searches)


# ---- response handling -------------------------------------------------------------------


def extract_final_text(message) -> str | None:
    """The answer is the LAST text block; earlier text blocks (narration between searches) and
    the server_tool_use / web_search_tool_result / code_execution_tool_result blocks are ignored."""
    final = None
    for block in message.content:
        if getattr(block, "type", None) == "text":
            final = block.text
    return final


def _error_code(content) -> str | None:
    code = getattr(content, "error_code", None)
    if code is None and isinstance(content, dict):
        code = content.get("error_code")
    return None if code is None else str(code)


def _code_execution_error(content) -> str | None:
    """An error in a code_execution_tool_result block (the dynamic-filtering step): an error
    content (`error_code`, type code_execution_tool_result_error) or a result block with a
    nonzero `return_code` (its `stderr` text is appended, truncated). None when it ran clean."""
    code = _error_code(content)
    if code is not None:
        return code
    rc = getattr(content, "return_code", None)
    if isinstance(content, dict):
        rc = content.get("return_code", rc)
    if isinstance(rc, int) and not isinstance(rc, bool) and rc != 0:
        stderr = getattr(content, "stderr", None)
        if isinstance(content, dict):
            stderr = content.get("stderr", stderr)
        tail = f": {str(stderr).strip()[:200]}" if stderr else ""
        return f"return_code={rc}{tail}"
    return None


CODE_STDOUT_CAP = 4000  # stdout can echo whole result pages; stderr is kept in full


def _field(obj, name):
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _code_run(code, content) -> dict:
    """One dynamic-filtering step, for diagnosis (issue #20): the code the tool ran, its return
    code or error code, the FULL stderr (the short `code_errors` string cuts the traceback off
    before the exception line) and stdout capped at CODE_STDOUT_CAP characters."""
    stdout = _field(content, "stdout")
    stdout = None if stdout is None else str(stdout)
    if stdout is not None and len(stdout) > CODE_STDOUT_CAP:
        stdout = stdout[:CODE_STDOUT_CAP] + f"... [{len(stdout) - CODE_STDOUT_CAP} chars cut]"
    stderr = _field(content, "stderr")
    return {
        "code": code,
        "return_code": _field(content, "return_code"),
        "error_code": _error_code(content),
        "stderr": None if stderr is None else str(stderr),
        "stdout": stdout,
    }


def extract_search_log(message) -> dict:
    """Queries, result URLs (with page_age when present), error codes and counts from one
    response. A web_search_tool_result whose content is an error object rather than a list is
    recorded, never raised. `n_result_blocks` counts web_search_tool_result blocks, `n_results`
    the results returned in them, `errors` the web search error codes, `code_errors` the errors
    in code_execution_tool_result blocks. `code_runs` keeps every filtering step in full (code,
    return code, full stderr, capped stdout) and `narration` the text blocks before the final
    answer, so a filter failure and how the model read it can be diagnosed (issue #20)."""
    queries: list = []
    code_runs: list[dict] = []
    code_by_id: dict = {}
    texts: list[str] = []
    results: list[dict] = []
    errors: list[str] = []
    code_errors: list[str] = []
    n_result_blocks = 0
    for block in message.content:
        btype = getattr(block, "type", None)
        if btype == "server_tool_use":
            # Other server_tool_use blocks are the dynamic-filtering code, not searches.
            if getattr(block, "name", None) != "web_search":
                code_by_id[getattr(block, "id", None)] = _field(getattr(block, "input", None), "code")
                continue
            inp = getattr(block, "input", None)
            if isinstance(inp, dict):
                queries.append(inp.get("query"))
            else:
                queries.append(getattr(inp, "query", None))
        elif btype == "web_search_tool_result":
            n_result_blocks += 1
            content = getattr(block, "content", None)
            if isinstance(content, list):
                for item in content:
                    results.append(
                        {
                            "url": getattr(item, "url", None),
                            "title": getattr(item, "title", None),
                            "page_age": getattr(item, "page_age", None),
                        }
                    )
            else:
                errors.append(_error_code(content) or "unknown_error")
        elif btype == "code_execution_tool_result":
            content = getattr(block, "content", None)
            err = _code_execution_error(content)
            if err is not None:
                code_errors.append(err)
            code_runs.append(_code_run(code_by_id.get(getattr(block, "tool_use_id", None)), content))
        elif btype == "text":
            texts.append(getattr(block, "text", None))
    return {
        "queries": queries,
        "results": results,
        "errors": errors,
        "n_result_blocks": n_result_blocks,
        "n_results": len(results),
        "code_errors": code_errors,
        "code_runs": code_runs,
        "narration": texts[:-1],
    }


def search_failure_stats(qids, usage: dict, search_log: dict) -> dict:
    """Per-run search health. A question "searched" when it logged a web_search query or its
    usage reports web_search_requests; its search "failed" when it searched but got zero results
    back (none returned, or only error objects)."""
    with_searches = zero = failed = total_results = n_errors = n_code_errors = 0
    failed_qids: list[str] = []
    for qid in qids:
        log = search_log.get(qid, {})
        searched = len(log.get("queries", [])) > 0 or search_count(usage.get(qid, {})) > 0
        n_res = int(log.get("n_results", len(log.get("results", []))))
        total_results += n_res
        n_errors += len(log.get("errors", []))
        n_code_errors += len(log.get("code_errors", []))
        if not searched:
            zero += 1
            continue
        with_searches += 1
        if n_res == 0:
            failed += 1
            failed_qids.append(qid)
    return {
        "questions_with_searches": with_searches,
        "questions_zero_searches": zero,
        "questions_failed_searches": failed,
        "total_search_results": total_results,
        "search_tool_errors": n_errors,
        "code_execution_errors": n_code_errors,
        "failed_search_qids": failed_qids,
    }


def too_many_failed_searches(stats: dict) -> bool:
    searched = stats["questions_with_searches"]
    return searched > 0 and stats["questions_failed_searches"] / searched > MAX_SEARCH_FAILED_FRACTION


# ---- cost --------------------------------------------------------------------------------


def estimate_search_cost(
    rows: list[NormalizedRow], model: ModelSpec, max_searches: int, use_batch: bool = True
) -> CostEstimate:
    """The raw token ceiling plus, per call, max_searches x (the search fee + an allowance of
    search-result input tokens priced at the input rate)."""
    base = estimate_cost(rows, model, use_batch)
    price_in = model.batch_price_in() if use_batch else model.price_in_per_mtok
    extra_tokens = base.n_calls * max_searches * SEARCH_RESULT_TOKENS_PER_SEARCH
    extra_usd = (
        base.n_calls * max_searches * SEARCH_FEE_USD + extra_tokens * price_in / 1_000_000
    )
    return dataclasses.replace(
        base,
        ceiling_input_tokens=base.ceiling_input_tokens + extra_tokens,
        ceiling_usd=base.ceiling_usd + extra_usd,
    )


def estimate_nosearch_cost(
    rows: list[NormalizedRow], model: ModelSpec, use_batch: bool = True
) -> CostEstimate:
    """The no-search arm's ceiling: the raw token ceiling, no search fee or result allowance."""
    return estimate_cost(rows, model, use_batch)


def combine_estimates(a: CostEstimate, b: CostEstimate) -> CostEstimate:
    """One ceiling for two batches run in the same command."""
    return dataclasses.replace(
        a,
        n_calls=a.n_calls + b.n_calls,
        n_rows=a.n_rows + b.n_rows,
        ceiling_input_tokens=a.ceiling_input_tokens + b.ceiling_input_tokens,
        ceiling_output_tokens=a.ceiling_output_tokens + b.ceiling_output_tokens,
        ceiling_usd=a.ceiling_usd + b.ceiling_usd,
    )


def select_rows(rows: list[NormalizedRow], kinds: str) -> list[NormalizedRow]:
    """`--kinds`: all, dataset or market."""
    if kinds == "all":
        return list(rows)
    return [r for r in rows if r.kind == kinds]


def input_allowance(spec: CallSpec, max_searches: int) -> int:
    """Per-call input tokens the cost ceiling assumes: the base estimate plus the search-result
    allowance."""
    base = int(_input_chars(spec) / CHARS_PER_TOKEN) + 1
    return base + max_searches * SEARCH_RESULT_TOKENS_PER_SEARCH


def search_count(usage_one: dict) -> int:
    return int(usage_one.get("web_search_requests", 0) or 0)


def actual_search_cost(
    usage: dict[str, dict[str, int]], model: ModelSpec, use_batch: bool
) -> dict:
    """Real cost: token cost plus $0.01 per web_search_request actually performed."""
    in_tok = sum(u.get("input_tokens", 0) for u in usage.values())
    out_tok = sum(u.get("output_tokens", 0) for u in usage.values())
    searches = sum(search_count(u) for u in usage.values())
    price_in = model.batch_price_in() if use_batch else model.price_in_per_mtok
    price_out = model.batch_price_out() if use_batch else model.price_out_per_mtok
    token_usd = (in_tok * price_in + out_tok * price_out) / 1_000_000
    search_usd = searches * SEARCH_FEE_USD
    return {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "web_search_requests": searches,
        "token_usd": token_usd,
        "search_fee_usd": search_usd,
        "actual_usd": token_usd + search_usd,
    }


def question_cost_usd(usage_one: dict, model: ModelSpec, use_batch: bool) -> float:
    return actual_search_cost({"q": usage_one}, model, use_batch)["actual_usd"]


# ---- leak guard and pilot sampling -------------------------------------------------------


def utc_today() -> dt.date:
    return dt.datetime.now(dt.timezone.utc).date()


def check_live_date(date_str: str) -> None:
    """Live rounds publish the set at 0:00 UTC on the due date and forecasts are due 23:59:59
    UTC that day, so a non-pilot search run is only allowed on the due date itself. Any other
    date would let search see outcomes. Raises ValueError with the reason."""
    today = utc_today()
    if date_str != today.isoformat():
        raise ValueError(
            f"--date {date_str} is not today's date in UTC ({today.isoformat()}); a search run "
            "is only allowed on the round's due date, because search on a past date could see "
            "the outcomes. Use --pilot K to measure cost on any date"
        )


def pilot_rows(rows: list[NormalizedRow], k: int, seed: int) -> list[NormalizedRow]:
    """Deterministic pilot sample of K questions, about half market and half dataset, with all
    horizons of every sampled dataset question. If one kind has too few, the other fills in."""
    by_id: dict[str, list[NormalizedRow]] = {}
    for r in rows:
        by_id.setdefault(r.id, []).append(r)
    market_ids = sorted(q for q, g in by_id.items() if g[0].kind == "market")
    dataset_ids = sorted(q for q, g in by_id.items() if g[0].kind == "dataset")
    k = min(k, len(market_ids) + len(dataset_ids))
    n_market = min(math.ceil(k / 2), len(market_ids))
    n_dataset = min(k - n_market, len(dataset_ids))
    n_market = min(k - n_dataset, len(market_ids))
    rng = random.Random(seed)
    chosen = sorted(rng.sample(market_ids, n_market)) + sorted(rng.sample(dataset_ids, n_dataset))
    out: list[NormalizedRow] = []
    for qid in chosen:
        out.extend(by_id[qid])
    return out


def project_full_cost(
    per_question_usd: dict[str, float], kind_by_qid: dict[str, str],
    full_counts: dict[str, int],
) -> tuple[float, dict[str, float | None]]:
    """Scale the pilot's mean cost per question by the full set's question count, market and
    dataset separately. A kind absent from the pilot uses the overall mean."""
    by_kind: dict[str, list[float]] = {"market": [], "dataset": []}
    for qid, usd in per_question_usd.items():
        by_kind[kind_by_qid[qid]].append(usd)
    all_costs = [u for v in by_kind.values() for u in v]
    overall = sum(all_costs) / len(all_costs) if all_costs else 0.0
    means: dict[str, float | None] = {}
    total = 0.0
    for kind, costs in by_kind.items():
        mean = sum(costs) / len(costs) if costs else None
        means[kind] = mean
        total += full_counts.get(kind, 0) * (mean if mean is not None else overall)
    return total, means
