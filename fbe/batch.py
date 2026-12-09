"""Message Batches API path (default, 50% off), with a synchronous fallback.

The Batches API requires `custom_id` to match
`^[a-zA-Z0-9_-]{1,64}$`. Real ForecastBench question ids are NOT safe to use directly -- a
spot check across a real question set found ids containing dots (`polymarket`/`dbnomics`-style)
and ids over 64 characters (`kalshi` ids), both of which the pattern rejects. `custom_id` is
therefore always a synthetic `f"q{i:05d}"`, with an explicit `{custom_id: qid}` map built from
the same (deterministic) spec order and persisted to the run dir for audit. Results are then
matched back to the real qid via that map, keyed by `custom_id` -- NEVER by position.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from fbe.forecast import CallSpec, build_request_params, stub_response_text
from fbe.models import ModelSpec

# stop_reason values on an otherwise "succeeded" result that mean the reply is NOT usable --
# the model either ran out of room (thinking starved the JSON answer) or refused outright.
FAILURE_STOP_REASONS = {"max_tokens", "refusal"}
# With server tools (web search) a `pause_turn` means the turn did not finish. This version does
# not continue it, so it is a failure.
SERVER_TOOL_FAILURE_STOP_REASONS = FAILURE_STOP_REASONS | {"pause_turn"}


# The error a non-search caller records for a reply that used a server tool (a search batch
# resumed by `fbe live`/`fbe backtest`). Defined once; the CLI refuses on it.
NON_SEARCH_BATCH_ERROR = "server tool use in a non-search batch"


@dataclass
class BatchOutcome:
    texts: dict[str, str] = field(default_factory=dict)  # qid -> raw reply text
    errors: dict[str, str] = field(default_factory=dict)  # qid -> error description
    stop_reasons: dict[str, str | None] = field(default_factory=dict)  # qid -> stop_reason seen
    usage: dict[str, dict[str, int]] = field(
        default_factory=dict
    )  # qid -> {"input_tokens":.., "output_tokens":.. [, "web_search_requests":..]}
    search_log: dict[str, dict] = field(default_factory=dict)  # qid -> queries/results/errors


def search_batch_error_count(outcome: BatchOutcome) -> int:
    """How many replies were recorded as server-tool use in a non-search batch."""
    return sum(1 for e in outcome.errors.values() if e == NON_SEARCH_BATCH_ERROR)


def build_custom_id_map(specs: list[CallSpec]) -> dict[str, str]:
    """Deterministic custom_id -> qid map, built purely from spec order (so it can always be
    rebuilt identically from the same question set, e.g. to resume a batch in a new process)."""
    return {f"q{i:05d}": spec.qid for i, spec in enumerate(specs)}


def extract_text(message) -> str | None:
    for block in message.content:
        if getattr(block, "type", None) == "text":
            return block.text
    return None


def _usage_dict(message) -> dict[str, int]:
    usage = getattr(message, "usage", None)
    if usage is None:
        return {}
    out = {
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
    }
    # Present only when the response reports server tool use, so non-search callers see the
    # same two keys as before.
    stu = getattr(usage, "server_tool_use", None)
    if stu is not None:
        out["web_search_requests"] = int(getattr(stu, "web_search_requests", 0) or 0)
    return out


def _used_server_tools(message) -> bool:
    for block in getattr(message, "content", None) or []:
        if getattr(block, "type", None) == "server_tool_use":
            return True
    stu = getattr(getattr(message, "usage", None), "server_tool_use", None)
    return int(getattr(stu, "web_search_requests", 0) or 0) > 0


def _record_message(
    outcome: BatchOutcome, qid: str, message, server_tools: bool, from_batch: bool = True
) -> None:
    """Fold one successful response into the outcome (stop reason, usage, text or error)."""
    stop_reason = getattr(message, "stop_reason", None)
    outcome.stop_reasons[qid] = stop_reason
    outcome.usage[qid] = _usage_dict(message)
    if server_tools:
        from fbe.search import extract_final_text, extract_search_log

        outcome.search_log[qid] = extract_search_log(message)
    if not server_tools and _used_server_tools(message):
        # A search batch resumed by a non-search command: never read its answers as non-search.
        outcome.errors[qid] = NON_SEARCH_BATCH_ERROR
        return
    failing = SERVER_TOOL_FAILURE_STOP_REASONS if server_tools else FAILURE_STOP_REASONS
    if stop_reason in failing:
        outcome.errors[qid] = f"stop_reason={stop_reason}"
        return
    text = extract_final_text(message) if server_tools else extract_text(message)
    if text is None:
        outcome.errors[qid] = (
            "succeeded but no text block" if from_batch else "no text block in response"
        )
    else:
        outcome.texts[qid] = text


ERROR_MESSAGE_MAX = 300
_CAUSE_PREFIX = "batch result type=errored ("


def _error_cause(result) -> str:
    """` (<error.type>: <message>)` from an errored batch result, or "" if it carries none."""
    err = getattr(getattr(result, "error", None), "error", None)
    etype = getattr(err, "type", None)
    msg = getattr(err, "message", None)
    if not etype and not msg:
        return ""
    msg = " ".join(str(msg or "").split())[:ERROR_MESSAGE_MAX]
    return f" ({etype or 'error'}: {msg})"


def uniform_batch_error(outcome: BatchOutcome) -> str | None:
    """The shared `<type>: <message>` when EVERY request in the batch errored with the same
    cause (at least one), else None."""
    errs = set(outcome.errors.values())
    if outcome.texts or not outcome.errors or len(errs) != 1:
        return None
    err = next(iter(errs))
    if not (err.startswith(_CAUSE_PREFIX) and err.endswith(")")):
        return None
    return err[len(_CAUSE_PREFIX):-1]


def _report_uniform_error(outcome: BatchOutcome) -> None:
    cause = uniform_batch_error(outcome)
    if cause:
        n = len(outcome.errors)
        print(f"[batch] all {n} request{'' if n == 1 else 's'} errored: {cause}")


def results_to_outcome(
    results, expected_ids: set[str], custom_id_to_qid: dict[str, str],
    server_tools: bool = False,
) -> BatchOutcome:
    """Build a BatchOutcome from a batch `results()` iterable, keyed by the REAL qid
    (recovered via `custom_id_to_qid`), regardless of the order results arrive in.

    A "succeeded" result whose message.stop_reason is max_tokens or refusal is recorded as a
    failure even though the Batches API itself calls it "succeeded" -- the JSON
    answer in that case is truncated/absent and must never be scored as if it were real.
    """
    outcome = BatchOutcome()
    seen: set[str] = set()
    for r in results:
        cid = r.custom_id
        qid = custom_id_to_qid.get(cid, cid)  # fall back to cid itself if map is somehow stale
        seen.add(qid)
        rtype = r.result.type
        if rtype == "succeeded":
            _record_message(outcome, qid, r.result.message, server_tools)
        else:
            outcome.stop_reasons[qid] = None
            outcome.errors[qid] = f"batch result type={rtype}" + _error_cause(r.result)
    for missing in expected_ids - seen:
        outcome.stop_reasons[missing] = None
        outcome.errors[missing] = "no batch result returned"
    return outcome


def run_stub(specs: list[CallSpec], seed: int = 0) -> BatchOutcome:
    """--dry-run path: deterministic fake text, no network, no client required."""
    texts = {spec.qid: stub_response_text(spec, seed) for spec in specs}
    return BatchOutcome(texts=texts)


def create_batch_requests(
    specs: list[CallSpec], model: ModelSpec, build_params=build_request_params
):
    """Returns (requests, custom_id_to_qid). `custom_id` is always the synthetic `q00000`
    form -- never the raw question id (see module docstring)."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    id_map = build_custom_id_map(specs)
    spec_by_qid = {s.qid: s for s in specs}
    reqs = []
    for custom_id, qid in id_map.items():
        spec = spec_by_qid[qid]
        params = build_params(spec, model)
        reqs.append(Request(custom_id=custom_id, params=MessageCreateParamsNonStreaming(**params)))
    return reqs, id_map


def _persist_batch_metadata(run_dir: Path | None, batch_id: str, id_map: dict[str, str]) -> None:
    if run_dir is None:
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "batch_id.txt").write_text(batch_id)
    (run_dir / "batch_id_map.json").write_text(json.dumps(id_map, indent=2))


def run_batch(
    client,
    specs: list[CallSpec],
    model: ModelSpec,
    poll_interval_s: float = 15.0,
    max_wait_s: float = 24 * 3600,
    run_dir: Path | None = None,
    build_params=build_request_params,
    server_tools: bool = False,
) -> BatchOutcome:
    reqs, id_map = create_batch_requests(specs, model, build_params)
    batch = client.messages.batches.create(requests=reqs)
    # Persist the batch id BEFORE polling -- a crash/kill mid-poll must never lose the only
    # record of a batch that's already been billed and is running on Anthropic's servers.
    _persist_batch_metadata(run_dir, batch.id, id_map)
    print(f"[batch] created {batch.id} ({len(reqs)} requests) -- id persisted to {run_dir}")
    waited = 0.0
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        if batch.processing_status == "ended":
            break
        time.sleep(poll_interval_s)
        waited += poll_interval_s
        if waited > max_wait_s:
            raise TimeoutError(
                f"batch {batch.id} did not end within {max_wait_s}s -- resume later with "
                f"--resume-batch {batch.id}"
            )
    results = client.messages.batches.results(batch.id)
    outcome = results_to_outcome(results, {s.qid for s in specs}, id_map, server_tools)
    _report_uniform_error(outcome)
    return outcome


def run_batch_resume(
    client,
    batch_id: str,
    specs: list[CallSpec],
    poll_interval_s: float = 15.0,
    max_wait_s: float = 24 * 3600,
    run_dir: Path | None = None,
    server_tools: bool = False,
) -> BatchOutcome:
    """Resume polling/fetching an already-created batch (`--resume-batch ID`). `specs` must be
    rebuilt from the SAME question set/order as the original run -- custom_id assignment is
    purely positional (q00000, q00001, ...), so an identical rebuild reproduces the same map."""
    id_map = build_custom_id_map(specs)
    _persist_batch_metadata(run_dir, batch_id, id_map)
    waited = 0.0
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            break
        time.sleep(poll_interval_s)
        waited += poll_interval_s
        if waited > max_wait_s:
            raise TimeoutError(f"batch {batch_id} did not end within {max_wait_s}s")
    results = client.messages.batches.results(batch_id)
    outcome = results_to_outcome(results, {s.qid for s in specs}, id_map, server_tools)
    _report_uniform_error(outcome)
    return outcome


def run_sync(
    client, specs: list[CallSpec], model: ModelSpec, build_params=build_request_params,
    server_tools: bool = False,
) -> BatchOutcome:
    """Synchronous fallback -- one messages.create() per question, no batch discount."""
    outcome = BatchOutcome()
    for spec in specs:
        params = build_params(spec, model)
        try:
            resp = client.messages.create(**params)
        except Exception as e:  # noqa: BLE001 -- recorded as a per-question failure, not raised
            outcome.errors[spec.qid] = f"{type(e).__name__}: {e}"
            continue
        _record_message(outcome, spec.qid, resp, server_tools, from_batch=False)
    return outcome
