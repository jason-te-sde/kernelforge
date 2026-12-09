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
    assert read_log(path).header["prompt_hash"] == prompt_hash("gemm")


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


def test_a_live_reply_with_an_id_already_charged_is_refused(tmp_path):
    from kernelforge.search.agent_search import DuplicateResponseId

    backend = ScriptedBackend([reply_text(1), reply_text(2)])  # ids resp-0, resp-1
    method = proposer(backend, tmp_path)
    method.propose(*_fresh_state())
    backend.script = [reply_text(3)]
    backend.calls.clear()  # the next reply is resp-0 again
    with pytest.raises(AssertionError) as caught:
        method.propose(*_fresh_state_at(1))
    assert isinstance(caught.value, DuplicateResponseId)
    assert method.ledger.total() == pytest.approx(cost_usd(MODEL, 1000, 500))  # never charged twice


def _fresh_state_at(n):
    state, rng = _fresh_state()
    from kernelforge.search.state import Trial

    for i in range(n):
        state.add(Trial(i, None, "invalid", None, None, None, {}))
    return state, rng


def test_a_transcript_append_after_a_cut_off_line_keeps_it_readable(tmp_path):
    first = proposer(ScriptedBackend([reply_text(1)], prefix="a"), tmp_path)
    first.propose(*_fresh_state())
    path = tmp_path / f"{RUN_ID}.jsonl"
    with open(path, "ab") as out:
        out.write(b'{"run_id": "cut')
    proposer(ScriptedBackend([reply_text(2)], prefix="b"), tmp_path).propose(*_fresh_state_at(1))
    assert [line["trial"] for line in transcript(tmp_path)] == [0, 1]


def test_the_best_profile_reports_timing_from_the_store(tmp_path):
    import dataclasses

    import numpy as np

    from kernelforge.evaluator.store import MeasurementStore
    from kernelforge.problems import PRIMARY, problem_id
    from kernelforge.schedule.space import sample_raw
    from kernelforge.schedule.validate import validate_schedule
    from kernelforge.search.state import SearchState, Trial
    from search_fakes import record

    raw = sample_raw("gemm", np.random.default_rng(3))
    vs = validate_schedule(raw, PRIMARY["gemm"])
    rec = record(problem_id(PRIMARY["gemm"]), vs.hash, 5_000_000)
    timing = {
        "median_ns": 5_000_000,
        "min_ns": 4_800_000,
        "p25_ns": 4_900_000,
        "p75_ns": 5_300_000,
        "cv": 0.0421,
        "truncated": False,
    }
    store = MeasurementStore(tmp_path / "repo")
    store.append(dataclasses.replace(rec, timing=timing))
    state = SearchState(PRIMARY["gemm"])
    state.add(Trial(0, raw, "ok", vs.hash, 5_000_000, rec.record_id, {}))
    backend = ScriptedBackend([reply_text(1)])
    method = AgentProposer(
        backend, MODEL, SpendLedger(tmp_path / "spend.jsonl"), RUN_ID, experiment=True, store=store
    )
    method.propose(state, np.random.default_rng(0))
    text = backend.calls[0][1]["content"]
    for field in ('"min_ns": 4800000', '"iqr_ns"', '"cv": 0.0421', '"gb_per_s"', '"pct_neon_peak"'):
        assert field in text


def attention_state(n=0):
    import numpy as np

    from kernelforge.problems import PRIMARY
    from kernelforge.search.state import SearchState, Trial

    state = SearchState(PRIMARY["attention"])
    for i in range(n):
        state.add(Trial(i, None, "invalid", None, None, None, {}))
    return state, np.random.default_rng(0)


def kind_proposer(backend, tmp_path, kind, **kw):
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    return AgentProposer(backend, MODEL, ledger, RUN_ID, experiment=True, kind=kind, **kw)


def test_an_attention_proposer_asks_for_a_fused_attention_schedule(tmp_path):
    backend = ScriptedBackend([reply_text(1, kind="attention")])
    method = kind_proposer(backend, tmp_path, "attention")
    raw = method.propose(*attention_state())
    assert raw["kind"] == "attention"
    assert "FlashAttention" in backend.calls[0][0]["content"]
    assert method.prompt_hash == __import__("kernelforge.agent.prompt", fromlist=["x"]).prompt_hash(
        "attention"
    )


def test_an_unfused_attention_schedule_is_refused_and_re_asked(tmp_path):
    unfused = json.dumps(
        {
            "schedule": {
                "kind": "attention_unfused",
                "gemm": json.loads(reply_text(1))["schedule"],
            },
            "rationale": "r",
            "expected_effect": "e",
        }
    )
    backend = ScriptedBackend([unfused, reply_text(2, kind="attention")])
    method = kind_proposer(backend, tmp_path, "attention")
    assert method.propose(*attention_state())["kind"] == "attention"
    assert (
        "kind" in backend.calls[1][-1]["content"] and "attention" in backend.calls[1][-1]["content"]
    )


def test_a_gemm_schedule_for_an_attention_problem_is_re_asked(tmp_path):
    backend = ScriptedBackend([reply_text(1), reply_text(2, kind="attention")])
    kind_proposer(backend, tmp_path, "attention").propose(*attention_state())
    assert len(backend.calls) == 2


def test_a_proposer_refuses_a_problem_of_another_kind(tmp_path):
    backend = ScriptedBackend([reply_text(1)])
    with pytest.raises(ValueError, match="kind"):
        kind_proposer(backend, tmp_path, "gemm").propose(*attention_state())
    assert backend.calls == []


def test_a_moe_proposer_needs_the_routing(tmp_path):
    with pytest.raises(ValueError, match="expert_counts"):
        kind_proposer(ScriptedBackend([]), tmp_path, "moe")
    method = kind_proposer(
        ScriptedBackend([reply_text(1, kind="moe")]), tmp_path, "moe", expert_counts=[256] * 8
    )
    import numpy as np

    from kernelforge.problems import PRIMARY
    from kernelforge.search.state import SearchState

    raw = method.propose(SearchState(PRIMARY["moe"]), np.random.default_rng(0))
    assert raw["kind"] == "moe"


def test_the_header_records_the_experiment_flag(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    for flag in (True, False):
        run_id = f"{RUN_ID}-{flag}"
        method = AgentProposer(
            ScriptedBackend([reply_text(1)], prefix=str(flag)),
            MODEL,
            ledger,
            run_id,
            experiment=flag,
        )
        path = run_search(
            RunSpec(run_id, "agent", "gemm", None, MODEL, 1),
            method,
            FakeEvaluator(),
            tmp_path / "l",
        )
        assert read_log(path).header["experiment"] is flag


def test_a_log_is_not_resumed_with_the_other_experiment_flag(tmp_path):
    spec_ = RunSpec(RUN_ID, "agent", "gemm", None, MODEL, 2)
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    smoke = AgentProposer(
        ScriptedBackend([reply_text(1), reply_text(3)]), MODEL, ledger, RUN_ID, experiment=False
    )
    killed = FakeEvaluator(fail_on_call=1)
    with pytest.raises(RuntimeError):
        run_search(spec_, smoke, killed, tmp_path / "l")
    real = AgentProposer(ScriptedBackend([reply_text(2)]), MODEL, ledger, RUN_ID, experiment=True)
    with pytest.raises(ValueError, match="experiment"):
        run_search(spec_, real, killed, tmp_path / "l")


def test_analysis_leaves_smoke_logs_out(tmp_path):
    from kernelforge.problems import PRIMARY, problem_id
    from kernelforge.search import analysis

    directory = tmp_path / "results" / "search" / problem_id(PRIMARY["gemm"])
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    for flag, run_id in ((True, "agent-gemm-m-r1"), (False, "agent-gemm-m-smoke")):
        method = AgentProposer(
            ScriptedBackend([reply_text(1)], prefix=run_id), MODEL, ledger, run_id, experiment=flag
        )
        run_search(
            RunSpec(run_id, "agent", "gemm", None, MODEL, 1), method, FakeEvaluator(), directory
        )
    names = [log.header["run_id"] for log in analysis.load_logs(tmp_path, directory.name)]
    assert names == ["agent-gemm-m-r1"]
