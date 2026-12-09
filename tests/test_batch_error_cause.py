from types import SimpleNamespace

from fbe.batch import create_batch_requests, ERROR_MESSAGE_MAX, results_to_outcome, run_batch, uniform_batch_error
from fbe.data import normalize_question_set
from fbe.forecast import build_call_specs
from fbe.models import get_model


def _errored(cid, etype="invalid_request_error", message="Your credit balance is too low"):
    inner = SimpleNamespace(type=etype, message=message)
    err = SimpleNamespace(type="error", error=inner)
    return SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="errored", error=err))


def _plain(cid, rtype):
    return SimpleNamespace(custom_id=cid, result=SimpleNamespace(type=rtype))


def _ok(cid):
    msg = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="hi")], stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
    )
    return SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="succeeded", message=msg))


def _outcome(results, n):
    ids = {f"q{i:05d}": f"Q{i}" for i in range(n)}
    return results_to_outcome(results, set(ids.values()), ids)


def test_cause_kept_with_type_and_message():
    o = _outcome([_errored("q00000")], 1)
    assert o.errors["Q0"] == (
        "batch result type=errored (invalid_request_error: Your credit balance is too low)")


def test_message_truncated_at_300():
    o = _outcome([_errored("q00000", message="x" * 500)], 1)
    assert o.errors["Q0"] == f"batch result type=errored (invalid_request_error: {'x' * 300})"
    assert ERROR_MESSAGE_MAX == 300


def test_newlines_collapsed():
    o = _outcome([_errored("q00000", message="a\nb\r\n  c")], 1)
    assert o.errors["Q0"].endswith("(invalid_request_error: a b c)")


def test_no_error_attribute_fallback_unchanged():
    o = _outcome([_plain("q00000", "errored")], 1)
    assert o.errors["Q0"] == "batch result type=errored"


def test_canceled_and_expired_unchanged():
    o = _outcome([_plain("q00000", "canceled"), _plain("q00001", "expired")], 2)
    assert o.errors["Q0"] == "batch result type=canceled"
    assert o.errors["Q1"] == "batch result type=expired"


def test_uniform_error_returned_when_all_identical():
    o = _outcome([_errored("q00000"), _errored("q00001")], 2)
    assert uniform_batch_error(o) == "invalid_request_error: Your credit balance is too low"


def test_uniform_error_none_for_mixed_partial_or_empty():
    mixed = _outcome([_errored("q00000"), _errored("q00001", message="other")], 2)
    assert uniform_batch_error(mixed) is None
    some_ok = _outcome([_errored("q00000"), _ok("q00001")], 2)
    assert uniform_batch_error(some_ok) is None
    missing = _outcome([_errored("q00000")], 2)  # Q1 has "no batch result returned"
    assert uniform_batch_error(missing) is None
    assert uniform_batch_error(_outcome([], 0)) is None
    causeless = _outcome([_plain("q00000", "errored")], 1)
    assert uniform_batch_error(causeless) is None


def test_run_batch_prints_one_line_summary(question_set, capsys):
    rows, _ = normalize_question_set(question_set)
    specs = build_call_specs(rows)
    model = get_model("claude-haiku-4-5")
    reqs, id_map = create_batch_requests(specs, model)
    batches = SimpleNamespace(
        create=lambda requests: SimpleNamespace(id="b1"),
        retrieve=lambda bid: SimpleNamespace(id=bid, processing_status="ended"),
        results=lambda bid: [_errored(cid) for cid in id_map],
    )
    client = SimpleNamespace(messages=SimpleNamespace(batches=batches))
    out = run_batch(client, specs, model, poll_interval_s=0)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "errored" in ln]
    assert lines == [f"[batch] all {len(specs)} requests errored: "
                     "invalid_request_error: Your credit balance is too low"]
    assert len(out.errors) == len(specs)


def test_one_request_summary_is_singular(capsys):
    from fbe.batch import _report_uniform_error

    _report_uniform_error(_outcome([_errored("q00000")], 1))
    assert capsys.readouterr().out.splitlines() == [
        "[batch] all 1 request errored: invalid_request_error: Your credit balance is too low"]
