import json

import pytest

from agent_fakes import ScriptedBackend, reply_text
from kernelforge.agent.client import ReplayBackend, TransientApiError
from kernelforge.agent.pricing import cost_usd
from kernelforge.agent.spend import SpendLedger
from kernelforge.search.agent_search import AgentProposer, ExperimentRequiresLiveModel
from kernelforge.search.runner import RunSpec, read_log, run_search
from search_fakes import FakeEvaluator, trial_lines

MODEL = "kimi-k3.1-pro"
RUN_ID = "agent-gemm-kimi-k3.1-pro-r1"


def spec(budget: int) -> RunSpec:
    return RunSpec(RUN_ID, "agent", "gemm", None, MODEL, budget)


def proposer(backend, tmp_path, **kw) -> AgentProposer:
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    return AgentProposer(backend, MODEL, ledger, RUN_ID, experiment=True, **kw)


def transcript(tmp_path) -> list[dict]:
    path = tmp_path / f"{RUN_ID}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_reask_then_valid(tmp_path):
    backend = ScriptedBackend(["not json at all", reply_text(1)])
    method = proposer(backend, tmp_path)
    path = run_search(spec(1), method, FakeEvaluator(), tmp_path / "logs")
    (trial,) = trial_lines(path)
    assert trial["status"] == "ok"
    assert trial["meta"]["attempts"] == 2
    assert len(backend.calls) == 2
    # The second request carries the first reply and the error text.
    retry = backend.calls[1]
    assert retry[-2] == {"role": "assistant", "content": "not json at all"}
    assert retry[-1]["role"] == "user" and "JSON" in retry[-1]["content"]
    assert method.ledger.total() == pytest.approx(2 * cost_usd(MODEL, 1000, 500))


def test_reask_then_invalid_consumes_one_trial(tmp_path):
    bad_schedule = json.loads(reply_text(1))
    bad_schedule["schedule"].update(mr=16, nr=16)  # over the register budget
    backend = ScriptedBackend(["nope", json.dumps({"schedule": {}}), json.dumps(bad_schedule)])
    method = proposer(backend, tmp_path)
    path = run_search(spec(1), method, FakeEvaluator(), tmp_path / "logs")
    (trial,) = trial_lines(path)
    assert trial["status"] == "invalid"
    assert "register budget" in trial["meta"]["error"]  # the agent's last error, not the marker's
    assert "__invalid__" not in trial["meta"]["error"]
    assert len(backend.calls) == 3  # max_reasks=2: the first ask and two re-asks
    assert method.ledger.total() == pytest.approx(3 * cost_usd(MODEL, 1000, 500))
    assert len(transcript(tmp_path)) == 3


def test_transcript_records_each_exchange(tmp_path):
    backend = ScriptedBackend([reply_text(1)])
    run_search(spec(1), proposer(backend, tmp_path), FakeEvaluator(), tmp_path / "logs")
    (line,) = transcript(tmp_path)
    assert line["messages"] == backend.calls[0]
    assert line["reply_text"] == reply_text(1)
    assert line["response_id"] == "resp-0"
    assert line["usage"] == {"prompt_tokens": 1000, "completion_tokens": 500}
    assert line["cost_usd"] == pytest.approx(cost_usd(MODEL, 1000, 500))
    assert line["created_at"] and line["trial"] == 0 and line["attempt"] == 0


def test_the_runner_header_carries_the_prompt_hash(tmp_path):
    from kernelforge.agent.prompt import prompt_hash

    path = run_search(
        spec(1),
        proposer(ScriptedBackend([reply_text(1)]), tmp_path),
        FakeEvaluator(),
        tmp_path / "logs",
    )
    assert read_log(path).header["prompt_hash"] == prompt_hash()


def test_experiment_mode_refuses_replay(tmp_path):
    cassette = tmp_path / "cassette.jsonl"
    cassette.write_text("")
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    with pytest.raises(ExperimentRequiresLiveModel):
        AgentProposer(ReplayBackend(cassette), MODEL, ledger, RUN_ID, experiment=True)
    AgentProposer(ReplayBackend(cassette), MODEL, ledger, RUN_ID, experiment=False)


def test_smoke_calls_are_charged_with_the_smoke_purpose(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    method = AgentProposer(
        ScriptedBackend([reply_text(1)]), MODEL, ledger, RUN_ID, experiment=False
    )
    run_search(spec(1), method, FakeEvaluator(), tmp_path / "logs")
    (record,) = [json.loads(x) for x in (tmp_path / "spend.jsonl").read_text().splitlines()]
    assert record["purpose"] == "smoke" and record["run_id"] == RUN_ID


def test_resume_does_not_double_charge(tmp_path):
    backend = ScriptedBackend([reply_text(i) for i in range(30)])
    killed = FakeEvaluator(fail_on_call=7)
    with pytest.raises(RuntimeError, match="killed"):
        run_search(spec(12), proposer(backend, tmp_path), killed, tmp_path / "logs")
    assert len(backend.calls) == 8  # the 8th proposal was made before the evaluator died
    # A new process: a new proposer and a new ledger object over the same files.
    resumed = proposer(backend, tmp_path)
    path = run_search(spec(12), resumed, killed, tmp_path / "logs")
    assert len(read_log(path).trials) == 12
    assert len(backend.calls) == 12  # trials 0-7 came from the transcript, 8-11 are new
    distinct = {r.response_id: cost_usd(MODEL, 1000, 500) for r in backend.replies}
    assert len(distinct) == 12
    assert resumed.ledger.total() == pytest.approx(sum(distinct.values()))
    ids = [line["response_id"] for line in transcript(tmp_path)]
    assert ids == sorted(set(ids), key=ids.index)  # no exchange is recorded twice


def test_resume_matches_an_uninterrupted_run(tmp_path):
    script = [reply_text(i) for i in range(20)]
    run_search(
        spec(6), proposer(ScriptedBackend(script), tmp_path / "a"), FakeEvaluator(), tmp_path / "la"
    )
    killed = FakeEvaluator(fail_on_call=3)
    backend = ScriptedBackend(script)
    with pytest.raises(RuntimeError):
        run_search(spec(6), proposer(backend, tmp_path / "b"), killed, tmp_path / "lb")
    run_search(spec(6), proposer(backend, tmp_path / "b"), killed, tmp_path / "lb")
    assert trial_lines(tmp_path / "la" / f"{RUN_ID}.jsonl") == trial_lines(
        tmp_path / "lb" / f"{RUN_ID}.jsonl"
    )


def test_a_killed_reask_is_served_from_the_transcript(tmp_path):
    """The first reply of a trial is recorded; the process dies; the resume re-asks nobody twice."""
    backend = ScriptedBackend([reply_text(1)], prefix="second")
    method = proposer(backend, tmp_path)
    crash = ScriptedBackend(["garbage", TransientApiError("overloaded")], prefix="first")
    with pytest.raises(TransientApiError):
        proposer(crash, tmp_path).propose(*_fresh_state())
    again = proposer(backend, tmp_path)
    raw = again.propose(*_fresh_state())
    assert raw["mr"] and len(backend.calls) == 1  # only the second attempt hit the backend
    assert method.ledger.total() == pytest.approx(2 * cost_usd(MODEL, 1000, 500))


def _fresh_state():
    import numpy as np

    from kernelforge.problems import PRIMARY
    from kernelforge.search.state import SearchState

    return SearchState(PRIMARY["gemm"]), np.random.default_rng(0)


def test_a_transcript_that_does_not_match_the_prompt_is_refused(tmp_path):
    proposer(ScriptedBackend([reply_text(1)]), tmp_path).propose(*_fresh_state())
    path = tmp_path / f"{RUN_ID}.jsonl"
    record = json.loads(path.read_text().splitlines()[0])
    record["messages"][0]["content"] += " changed"
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="does not match"):
        proposer(ScriptedBackend([reply_text(1)]), tmp_path).propose(*_fresh_state())


def test_spend_cap_stops_the_proposer_before_any_call(tmp_path):
    from kernelforge.agent.spend import SpendCapReached

    backend = ScriptedBackend([reply_text(1)])
    ledger = SpendLedger(tmp_path / "spend.jsonl", cap_usd=0.01)
    method = AgentProposer(backend, MODEL, ledger, RUN_ID, experiment=True)
    with pytest.raises(SpendCapReached):
        method.propose(*_fresh_state())
    assert backend.calls == []
