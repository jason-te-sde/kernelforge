import json

import pytest

from kernelforge.evaluator.store import MeasurementStore
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.schedule.space import freeze, space_hash
from kernelforge.search import analysis
from kernelforge.search.cost_search import CostModelSearch
from kernelforge.search.random_search import RandomSearch
from kernelforge.search.runner import RunLog, RunSpec, read_log, run_search
from kernelforge.search.state import Trial
from search_fakes import HW, FakeEvaluator, efficiency, record

PID = problem_id(PRIMARY["gemm"])


def make_log(tmp_path, times, space=None, run_id="random-gemm-s0") -> RunLog:
    """A log whose trial i has schedule hash h<i> and, when times[i] is not None, an ok status."""
    header = {
        "run_id": run_id,
        "method": "random",
        "problem_id": PID,
        "seed": 0,
        "model": None,
        "budget": 100,
        "fixed": {},
        "space_hash": space or space_hash("gemm"),
        "prompt_hash": None,
        "repo_commit": "abc",
        "started_at": "2026-12-08T00:00:00Z",
    }
    trials = [
        Trial(i, None, "ok" if t else "crash", f"h{i}", None, None) for i, t in enumerate(times)
    ]
    return RunLog(tmp_path / f"{run_id}.jsonl", header, trials)


@pytest.fixture
def store(tmp_path):
    freeze("gemm", tmp_path)
    return MeasurementStore(tmp_path)


def fill(store, times, quiet=True):
    for i, t in enumerate(times):
        if t:
            store.append(record(PID, f"h{i}", t, quiet))


def test_effective_ns_is_the_quiet_ok_median(store):
    store.append(record(PID, "a", 100, quiet=False))
    assert analysis.effective_ns(store, PID, "a") is None  # noisy only: not usable
    store.append(record(PID, "a", 120, quiet=True))
    assert analysis.effective_ns(store, PID, "a") == 120
    store.append(record(PID, "b", 50, quiet=True, status="incorrect"))
    assert analysis.effective_ns(store, PID, "b") is None
    assert analysis.effective_ns(store, PID, "missing") is None


def test_best_known_and_curve(tmp_path, store):
    times = [300, None, 200, 250, 100, 150]
    fill(store, times)
    log = make_log(tmp_path, times)
    assert analysis.best_known(store, PID, [log]) == ("h4", 100)
    assert analysis.curve(log, store) == [300, 300, 200, 200, 100, 100]


def test_curve_is_none_until_a_usable_trial(tmp_path, store):
    fill(store, [None, 500], quiet=True)
    store.append(record(PID, "h0", 10, quiet=False))  # noisy: ignored
    log = make_log(tmp_path, [10, 500])
    assert analysis.curve(log, store) == [None, 500]


def test_best_known_ties_go_to_the_lowest_hash(tmp_path, store):
    fill(store, [100, 100])
    assert analysis.best_known(store, PID, [make_log(tmp_path, [100, 100])]) == ("h0", 100)


def test_best_known_without_data_is_an_error(tmp_path, store):
    with pytest.raises(ValueError, match="no quiet ok"):
        analysis.best_known(store, PID, [make_log(tmp_path, [100])])


def test_trials_to_within_sentinel(tmp_path, store):
    times = [None] * 6 + [900, 400, 106, 104] + [None] * 5
    fill(store, times)
    log = make_log(tmp_path, times)
    assert analysis.trials_to_within(log, store, best_ns=100) == 10  # 104 <= 105 at trial 10
    assert analysis.trials_to_within(log, store, best_ns=100, tol=0.06) == 9
    assert analysis.trials_to_within(log, store, best_ns=50) == 101  # never within 5% of 50
    assert analysis.NOT_REACHED == 101


def test_tiers_are_prefixes_of_the_curve(tmp_path, store):
    times = [900] * 24 + [500] + [None] * 24 + [300] + [None] * 50
    assert len(times) == 100
    fill(store, times)
    log = make_log(tmp_path, times)
    assert analysis.tiers(log, store) == {25: 500, 50: 300, 100: 300}
    short = make_log(tmp_path, times[:30])
    assert analysis.tiers(short, store) == {25: 500, 50: 500, 100: 500}


def test_analysis_rejects_mismatched_space_hash(tmp_path, store):
    fill(store, [100, 200])
    bad = make_log(tmp_path, [100, 200], space="0" * 64)
    for call in (
        lambda: analysis.curve(bad, store),
        lambda: analysis.best_known(store, PID, [bad]),
        lambda: analysis.trials_to_within(bad, store, 100),
        lambda: analysis.tiers(bad, store),
    ):
        with pytest.raises(ValueError, match="space_hash"):
            call()


def test_analysis_rejects_a_missing_frozen_space(tmp_path):
    unfrozen = MeasurementStore(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="freeze"):
        analysis.curve(make_log(tmp_path, [100]), unfrozen)


def run_pair(store, budget=12):
    log_dir = store.root / "results" / "search" / PID
    evaluator = FakeEvaluator(store)
    run_search(
        RunSpec("random-gemm-s0", "random", "gemm", 0, None, budget),
        RandomSearch("gemm"),
        evaluator,
        log_dir,
    )
    run_search(
        RunSpec("cost-gemm-s0", "cost", "gemm", 0, None, budget),
        CostModelSearch(HW, efficiency(), "gemm", pool_size=30),
        evaluator,
        log_dir,
    )


def test_summarize_end_to_end(store):
    run_pair(store)
    summary = analysis.summarize(store, "gemm", HW, efficiency())
    assert summary["problem_id"] == PID
    assert summary["space_hash"] == space_hash("gemm")
    assert set(summary["runs"]) == {"random-gemm-s0", "cost-gemm-s0"}
    run = summary["runs"]["cost-gemm-s0"]
    assert 1 <= run["ttw"] <= 101
    assert set(run["tiers"]) == {"25", "50", "100"}
    assert len(run["curve"]) == 12
    assert run["top10_overlap_frozen"] <= 10 and run["top10_overlap_refit"] <= 10
    assert -1.0 <= run["spearman_frozen"] <= 1.0
    assert set(summary["by_method"]) == {"random", "cost"}
    assert "verdict" not in summary  # no agent runs yet
    path = analysis.write_summary(store, "gemm", summary)
    assert json.loads(path.read_text()) == json.loads(json.dumps(summary))
    assert path.relative_to(store.root).as_posix() == f"results/search/{PID}/summary.json"


def test_summarize_rejects_a_log_from_another_space(store):
    run_pair(store, budget=4)
    path = store.root / "results" / "search" / PID / "cost-gemm-s0.jsonl"
    lines = path.read_text().splitlines()
    header = json.loads(lines[0])
    header["space_hash"] = "f" * 64
    path.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")
    with pytest.raises(ValueError, match="space_hash"):
        analysis.summarize(store, "gemm", HW, efficiency())
    assert read_log(path).header["space_hash"] == "f" * 64


def test_remeasure_measures_noisy_records_within_twice_the_best(store):
    import numpy as np

    from kernelforge.schedule.space import sample_raw
    from kernelforge.schedule.validate import validate_schedule

    run_pair(store, budget=4)
    best = analysis.best_known(store, PID, analysis.load_logs(store.root, PID))[1]
    near, far = (
        validate_schedule(sample_raw("gemm", np.random.default_rng(seed)), PRIMARY["gemm"])
        for seed in (101, 102)
    )
    store.append(record(PID, near.hash, best + 5, False, schedule=near.schedule.model_dump()))
    store.append(record(PID, far.hash, best * 3, False, schedule=far.schedule.model_dump()))
    measured = []

    def measure(vs):
        measured.append(vs.hash)
        store.append(record(PID, vs.hash, best + 7, True))

    report = analysis.remeasure(store, "gemm", measure)
    assert measured == [near.hash]
    assert report == {"queued": 1, "remaining": 0}
    assert analysis.effective_ns(store, PID, near.hash) == best + 7
    assert analysis.effective_ns(store, PID, far.hash) is None
