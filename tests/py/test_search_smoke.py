"""Search smoke: the pieces of Task 7 that CI can run end to end.

`test_replay_reproduces_smoke_trajectory` replays the transcripts recorded by the live smoke
(real replies of the three models, each with its provider response id) through the agent search.
The random and cost searches run for real on a small shape when KF_SEARCH_SMOKE is set (the
`search-smoke` CI job sets it, after building kf-bench).
"""

import json
import os
from pathlib import Path

import pytest

from kernelforge import cli
from kernelforge.agent.client import ReplayBackend
from kernelforge.agent.spend import SpendLedger
from kernelforge.evaluator.store import MeasurementStore
from kernelforge.problems import PRIMARY, GemmProblem
from kernelforge.search.agent_search import AgentProposer
from kernelforge.search.cost_search import CostModelSearch
from kernelforge.search.random_search import RandomSearch
from kernelforge.search.runner import RunSpec, read_log, run_search
from search_fakes import FakeEvaluator

CASSETTE = Path(__file__).parent / "cassettes" / "agent_smoke.jsonl"
SMALL = GemmProblem(129, 67, 300, "none")


def cassette_lines() -> list[dict]:
    return [json.loads(line) for line in CASSETTE.read_text(encoding="utf-8").splitlines()]


def test_every_cassette_line_keeps_its_response_id():
    lines = cassette_lines()
    assert lines
    assert all(isinstance(r["response_id"], str) and r["response_id"] for r in lines)
    assert len({r["response_id"] for r in lines}) == len(lines)  # each reply is its own call
    assert {r["model"] for r in lines} == {"kimi-k3.1-pro", "deepseek-v4-pro-0813", "qwen3.8-max"}
    assert all(r["messages"] and r["reply_text"] is not None for r in lines)


def test_replay_reproduces_smoke_trajectory(tmp_path):
    """Replaying the recorded replies gives the recorded proposals, run by run, with no network."""
    from kernelforge.search.runner import make_run_id

    lines = cassette_lines()
    backend = ReplayBackend(CASSETTE)
    ledger = SpendLedger(tmp_path / "agent" / "spend.jsonl")
    for model in dict.fromkeys(r["model"] for r in lines):
        run_id = make_run_id("agent", "gemm", model=model, smoke=True)
        mine = [r for r in lines if r["run_id"] == run_id]
        trials = max(r["trial"] for r in mine) + 1
        method = AgentProposer(backend, model, ledger, run_id, experiment=False)
        path = run_search(
            RunSpec(run_id, "agent", "gemm", None, model, trials),
            method,
            FakeEvaluator(),
            tmp_path / "logs",
        )
        log = read_log(path)
        for trial in log.trials:
            # The last ask of the trial is its proposal; earlier ones were rejected.
            recorded = [r for r in mine if r["trial"] == trial.index][-1]
            if trial.status == "invalid":
                assert "__invalid__" in trial.raw
            else:
                assert (
                    trial.raw
                    == json.loads(
                        recorded["reply_text"][
                            recorded["reply_text"].index("{") : recorded["reply_text"].rindex("}")
                            + 1
                        ]
                    )["schedule"]
                )
    assert ledger.total() > 0


needs_machine = pytest.mark.skipif(
    not os.environ.get("KF_SEARCH_SMOKE"), reason="set KF_SEARCH_SMOKE=1 (the search-smoke CI job)"
)


@needs_machine
@pytest.mark.parametrize("method_name", ["random", "cost"])
def test_search_smoke_10_trials(tmp_path, monkeypatch, method_name):
    monkeypatch.setitem(PRIMARY, "gemm_smoke", SMALL)
    store = MeasurementStore(tmp_path)
    evaluator, sampler = cli._make_evaluator(store, quiet_gate=False)
    try:
        if method_name == "cost":
            hw, eff = cli._model_inputs(cli.paths.repo_root())
            method = CostModelSearch(hw, eff, "gemm")
        else:
            method = RandomSearch("gemm")
        spec = RunSpec(f"{method_name}-gemm_smoke-s0", method_name, "gemm_smoke", 0, None, 10)
        log = read_log(run_search(spec, method, evaluator, tmp_path / "logs"))
    finally:
        sampler.stop()
    assert len(log.trials) == 10
    assert [t.status for t in log.trials].count("ok") >= 1
