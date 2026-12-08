import json

import pytest

from kernelforge.evaluator.evaluator import PausedOutsideWindow
from kernelforge.problems import PRIMARY
from kernelforge.schedule.space import sample_raw, space_hash
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.cost_search import CostModelSearch
from kernelforge.search.random_search import RandomSearch
from kernelforge.search.runner import RunSpec, make_run_id, read_log, run_search
from search_fakes import HW, FakeEvaluator, efficiency, trial_lines


def spec(run_id="random-gemm-s0", budget=100, seed=0, method="random", **kw) -> RunSpec:
    return RunSpec(run_id, method, "gemm", seed, None, budget, **kw)


class Scripted:
    name = "scripted"

    def __init__(self, raws):
        self.raws = list(raws)
        self.last_meta = {}

    def propose(self, state, rng):
        return self.raws[len(state.trials)]


def raw_of(seed: int) -> dict:
    import numpy as np

    return sample_raw("gemm", np.random.default_rng(seed))


def test_run_id_naming():
    assert make_run_id("random", "gemm", seed=3) == "random-gemm-s3"
    assert (
        make_run_id("cost", "gemm_mlp", seed=0, fixed={"fuse_epilogue": True})
        == "cost-gemm_mlp-s0-fix-fuse_epilogue-true"
    )
    assert make_run_id("agent", "gemm", model="kimi", round_=2) == "agent-gemm-kimi-r2"


def test_header_and_trials_are_written(tmp_path):
    path = run_search(spec(budget=5), RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    assert path == tmp_path / "random-gemm-s0.jsonl"
    log = read_log(path)
    assert set(log.header) == {
        "run_id",
        "method",
        "problem_id",
        "kind",
        "seed",
        "model",
        "budget",
        "fixed",
        "space_hash",
        "prompt_hash",
        "repo_commit",
        "started_at",
    }
    assert log.header["space_hash"] == space_hash("gemm")
    assert log.header["problem_id"] == "gemm-2048x2048x2048-none"
    assert log.header["kind"] == "gemm"
    assert [t.index for t in log.trials] == [0, 1, 2, 3, 4]
    assert all(t.status == "ok" and t.median_ns for t in log.trials)


def test_runner_marks_duplicates(tmp_path):
    a, b = raw_of(1), raw_of(2)
    assert validate_schedule(a, PRIMARY["gemm"]).hash != validate_schedule(b, PRIMARY["gemm"]).hash
    evaluator = FakeEvaluator()
    path = run_search(spec("s", budget=4), Scripted([a, b, a, b]), evaluator, tmp_path)
    statuses = [t["status"] for t in trial_lines(path)]
    assert statuses == ["ok", "ok", "duplicate", "duplicate"]
    assert len(evaluator.calls) == 2  # the repeats were consumed without a measurement


def test_runner_marks_invalid_proposals(tmp_path):
    bad = {**raw_of(1), "mr": 16, "nr": 16}
    path = run_search(spec("s", budget=1), Scripted([bad]), FakeEvaluator(), tmp_path)
    (line,) = trial_lines(path)
    assert line["status"] == "invalid" and line["schedule_hash"] is None
    assert "register budget" in line["meta"]["error"]


def test_resume_continues_from_log(tmp_path):
    killed = FakeEvaluator(fail_on_call=40)
    with pytest.raises(RuntimeError, match="killed"):
        run_search(spec(), RandomSearch("gemm"), killed, tmp_path / "a")
    log_path = tmp_path / "a" / "random-gemm-s0.jsonl"
    assert len(read_log(log_path).trials) == 40
    run_search(spec(), RandomSearch("gemm"), killed, tmp_path / "a")
    resumed = trial_lines(log_path)
    assert [t["index"] for t in resumed] == list(range(100))
    # The resumed run is the run that was never interrupted.
    run_search(spec(), RandomSearch("gemm"), FakeEvaluator(), tmp_path / "b")
    assert resumed == trial_lines(tmp_path / "b" / "random-gemm-s0.jsonl")


def test_resume_of_a_complete_log_does_nothing(tmp_path):
    run_search(spec(budget=6), RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    again = FakeEvaluator()
    run_search(spec(budget=6), RandomSearch("gemm"), again, tmp_path)
    assert again.calls == []


def test_resume_drops_a_half_written_last_line(tmp_path):
    path = run_search(spec(budget=6), RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    full = path.read_text()
    path.write_text(full[: full.rindex("\n", 0, len(full) - 1) + 1] + '{"index":5,"ra')
    run_search(spec(budget=6), RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    assert path.read_text() == full


def test_resume_refuses_a_different_experiment(tmp_path):
    run_search(spec(budget=6), RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    with pytest.raises(ValueError, match="budget"):
        run_search(spec(budget=7), RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    with pytest.raises(ValueError, match="seed"):
        run_search(spec(budget=6, seed=1), RandomSearch("gemm"), FakeEvaluator(), tmp_path)


def test_resume_refuses_a_log_the_method_does_not_reproduce(tmp_path):
    run_search(spec(budget=6), RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    with pytest.raises(ValueError, match="not reproduced"):
        run_search(
            spec(budget=6),
            RandomSearch("gemm", fixed={"threads": 4}),
            FakeEvaluator(),
            tmp_path,
        )


def test_paused_outside_window_leaves_a_resumable_log(tmp_path):
    class Pausing(FakeEvaluator):
        def evaluate(self, vs, **kw):
            if len(self.calls) == 3:
                raise PausedOutsideWindow("busy")
            return super().evaluate(vs, **kw)

    with pytest.raises(PausedOutsideWindow):
        run_search(spec(budget=8), RandomSearch("gemm"), Pausing(), tmp_path)
    assert len(read_log(tmp_path / "random-gemm-s0.jsonl").trials) == 3
    run_search(spec(budget=8), RandomSearch("gemm"), FakeEvaluator(), tmp_path)
    assert len(read_log(tmp_path / "random-gemm-s0.jsonl").trials) == 8


def test_cost_runs_are_reproducible(tmp_path):
    def one(where):
        method = CostModelSearch(HW, efficiency(), "gemm", pool_size=50)
        s = spec("cost-gemm-s0", budget=25, method="cost")
        return trial_lines(run_search(s, method, FakeEvaluator(), where))

    first = one(tmp_path / "a")
    assert first == one(tmp_path / "b")
    metas = [t["meta"]["source"] for t in first]
    assert "model" in metas
    json.dumps(first)


def test_runner_refuses_a_method_of_another_kind(tmp_path):
    method = RandomSearch("gemm")
    method.kind = "attention"
    with pytest.raises(ValueError, match="kind"):
        run_search(spec(budget=2), method, FakeEvaluator(), tmp_path)


class Flaky:
    """Raises TransientApiError the given number of times at each trial index."""

    name = "flaky"

    def __init__(self, raws, failures):
        self.raws = list(raws)
        self.failures = dict(failures)
        self.last_meta = {}
        self.calls = 0

    def propose(self, state, rng):
        from kernelforge.agent.client import TransientApiError

        self.calls += 1
        index = len(state.trials)
        if self.failures.get(index, 0) > 0:
            self.failures[index] -= 1
            raise TransientApiError("the provider is overloaded")
        return self.raws[index]


def test_a_transient_api_error_does_not_consume_a_trial(tmp_path):
    raws = [raw_of(i) for i in range(1, 5)]
    path = run_search(spec("s", budget=4), Flaky(raws, {1: 2}), FakeEvaluator(), tmp_path)
    lines = trial_lines(path)
    assert [t["index"] for t in lines] == [0, 1, 2, 3]
    assert [t["raw"] for t in lines] == raws
    assert [t["meta"].get("api_failures") for t in lines] == [None, 2, None, None]
    assert "incomplete" not in read_log(path).header


def test_more_than_five_api_failures_mark_the_run_incomplete(tmp_path):
    raws = [raw_of(i) for i in range(1, 9)]
    method = Flaky(raws, {0: 3, 2: 3})  # the sixth failure still keeps the run going: 6 > 5 stops
    path = run_search(spec("s", budget=8), method, FakeEvaluator(), tmp_path)
    log = read_log(path)
    assert [t.index for t in log.trials] == [0, 1]
    assert log.header["incomplete"] is True
    assert log.header["api_failures"] == 6
    calls = method.calls
    assert run_search(spec("s", budget=8), Flaky(raws, {}), FakeEvaluator(), tmp_path) == path
    assert len(read_log(path).trials) == 2 and calls == method.calls  # stays incomplete


def test_five_api_failures_are_tolerated(tmp_path):
    raws = [raw_of(i) for i in range(1, 4)]
    path = run_search(spec("s", budget=3), Flaky(raws, {0: 5}), FakeEvaluator(), tmp_path)
    log = read_log(path)
    assert len(log.trials) == 3 and "incomplete" not in log.header
    assert log.trials[0].meta["api_failures"] == 5


def test_an_agent_invalid_marker_logs_the_agents_error(tmp_path):
    marker = {"__invalid__": "reply is not JSON: expecting value"}
    path = run_search(spec("s", budget=1), Scripted([marker]), FakeEvaluator(), tmp_path)
    (line,) = trial_lines(path)
    assert line["status"] == "invalid"
    assert line["meta"]["error"] == "reply is not JSON: expecting value"


def test_agent_run_ids_refuse_unsafe_model_ids():
    for bad in ("a/b", "a b", "../x", "m:1", ""):
        with pytest.raises(ValueError, match="model id"):
            make_run_id("agent", "gemm", model=bad, round_=1)
    assert make_run_id("agent", "gemm", model="a.b_c-1", round_=1) == "agent-gemm-a.b_c-1-r1"
