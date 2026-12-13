import json

import pytest

from kernelforge.evaluator.store import MeasurementStore
from kernelforge.model.hardware import MicroEfficiency
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.schedule.space import freeze, space_hash
from kernelforge.search import analysis
from kernelforge.search.cost_search import CostModelSearch
from kernelforge.search.random_search import RandomSearch
from kernelforge.search.runner import RunLog, RunSpec, read_log, run_search
from kernelforge.search.state import Trial
from kernelforge.search.verdict import agent_helped
from search_fakes import HW, FakeEvaluator, efficiency, micro_table, record

PID = problem_id(PRIMARY["gemm"])


def make_log(tmp_path, times, space=None, run_id="random-gemm-s0") -> RunLog:
    """A log whose trial i has schedule hash h<i> and, when times[i] is not None, an ok status."""
    header = {
        "run_id": run_id,
        "method": "random",
        "problem_id": PID,
        "kind": "gemm",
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
    assert "verdicts" not in summary  # no agent runs yet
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
    assert report == {"queued": 1, "remaining": 0, "passes": 1}
    assert analysis.effective_ns(store, PID, near.hash) == best + 7
    assert analysis.effective_ns(store, PID, far.hash) is None


def test_noisy_beyond_twice_the_best_is_used_and_flagged(tmp_path, store):
    times = [100, 250, 150, 400]
    store.append(record(PID, "h0", 100, True))
    store.append(record(PID, "h1", 250, False))  # more than 2x the best: usable as it is
    store.append(record(PID, "h2", 150, False))  # within 2x: must be measured again first
    store.append(record(PID, "h3", 90, False))  # within 2x of the best: not usable
    log = make_log(tmp_path, times)
    assert analysis.trial_value(store, PID, "h1", 100) == (250, True)
    assert analysis.trial_value(store, PID, "h2", 100) is None
    assert analysis.trial_value(store, PID, "h0", 100) == (100, False)
    assert analysis.curve(log, store, 100) == [100, 100, 100, 100]
    # With no quiet best the noisy timings cannot be judged and none is used.
    empty = MeasurementStore(store.root / "other")
    assert analysis.trial_value(empty, PID, "h1", None) is None


def test_a_noisy_point_beyond_twice_the_best_enters_the_curve_before_the_best(tmp_path, store):
    store.append(record(PID, "h0", 900, False))  # beyond 2x of 300: counts
    store.append(record(PID, "h1", 300, True))
    log = make_log(tmp_path, [900, 300])
    assert analysis.curve(log, store, 300) == [900, 300]
    assert analysis.curve(log, store) == [900, 300]  # default best: the store's quiet best


def test_summary_counts_noisy_points_and_marks_incompleteness(store):
    import numpy as np

    from kernelforge.schedule.space import sample_raw
    from kernelforge.schedule.validate import validate_schedule

    run_pair(store, budget=4)
    best = analysis.best_known(store, PID, analysis.load_logs(store.root, PID))[1]
    clean = analysis.summarize(store, "gemm", HW, efficiency())
    assert clean["complete"] is True and clean["unresolved_noisy_within_2x"] == 0
    near = validate_schedule(sample_raw("gemm", np.random.default_rng(7)), PRIMARY["gemm"])
    store.append(record(PID, near.hash, best + 5, False, schedule=near.schedule.model_dump()))
    summary = analysis.summarize(store, "gemm", HW, efficiency())
    assert summary["complete"] is False
    assert summary["unresolved_noisy_within_2x"] == 1


def test_remeasure_loops_until_the_queue_is_empty(store):
    import numpy as np

    from kernelforge.schedule.space import sample_raw
    from kernelforge.schedule.validate import validate_schedule

    run_pair(store, budget=4)
    best = analysis.best_known(store, PID, analysis.load_logs(store.root, PID))[1]
    vs = validate_schedule(sample_raw("gemm", np.random.default_rng(8)), PRIMARY["gemm"])
    store.append(record(PID, vs.hash, best + 5, False, schedule=vs.schedule.model_dump()))
    attempts = []

    def measure(v):  # noisy twice, then quiet
        attempts.append(v.hash)
        store.append(
            record(PID, v.hash, best + 6, len(attempts) >= 3, schedule=v.schedule.model_dump())
        )

    report = analysis.remeasure(store, "gemm", measure)
    assert len(attempts) == 3
    assert report == {"queued": 3, "remaining": 0, "passes": 3}


def test_remeasure_stops_when_the_window_closes(store):
    import numpy as np

    from kernelforge.schedule.space import sample_raw
    from kernelforge.schedule.validate import validate_schedule

    run_pair(store, budget=4)
    best = analysis.best_known(store, PID, analysis.load_logs(store.root, PID))[1]
    vs = validate_schedule(sample_raw("gemm", np.random.default_rng(9)), PRIMARY["gemm"])
    store.append(record(PID, vs.hash, best + 5, False, schedule=vs.schedule.model_dump()))
    passes = []

    def measure(v):
        passes.append(1)
        store.append(record(PID, v.hash, best + 6, False, schedule=v.schedule.model_dump()))

    report = analysis.remeasure(store, "gemm", measure, keep_going=lambda: len(passes) < 2)
    assert len(passes) == 2
    assert report["remaining"] == 1


def test_kind_comes_from_the_header_not_the_problem_id_prefix(tmp_path, store):
    # An unfused-attention log has a problem id that starts with "attention" and kind
    # "attention_unfused", whose frozen file is a different one.
    frozen = store.root / "results" / "space" / "attention_unfused.json"
    frozen.write_text(json.dumps({"space_hash": "abc"}))
    log = make_log(tmp_path, [100], space="abc")
    header = {
        **log.header,
        "kind": "attention_unfused",
        "problem_id": "attention-h8-l2048-d64-noncausal",
    }
    unfused = RunLog(log.path, header, log.trials)
    analysis.check_space(unfused, store)  # reads attention_unfused.json
    with pytest.raises(ValueError, match="attention.json"):
        analysis.check_space(RunLog(log.path, {**header, "kind": "attention"}, log.trials), store)


def test_a_header_without_kind_falls_back_to_the_problems_kind(tmp_path, store):
    log = make_log(tmp_path, [100])
    header = {k: v for k, v in log.header.items() if k != "kind"}
    analysis.check_space(RunLog(log.path, header, log.trials), store)


def add_agent_run(store):
    """An agent run made from a copy of the random run, so that a verdict exists."""
    directory = store.root / "results" / "search" / PID
    lines = (directory / "random-gemm-s0.jsonl").read_text().splitlines()
    header = {**json.loads(lines[0]), "run_id": "agent-gemm-m-r1", "method": "agent", "model": "m"}
    (directory / "agent-gemm-m-r1.jsonl").write_text(
        "\n".join([json.dumps(header), *lines[1:]]) + "\n"
    )


def test_a_verdict_on_an_incomplete_summary_is_marked_provisional(store):
    import numpy as np

    from kernelforge.schedule.space import sample_raw
    from kernelforge.schedule.validate import validate_schedule

    run_pair(store, budget=4)
    add_agent_run(store)
    complete = analysis.summarize(store, "gemm", HW, efficiency())
    assert complete["complete"] is True
    assert complete["verdicts"]["m"]["provisional"] is False
    best = complete["best_known"]["median_ns"]
    near = validate_schedule(sample_raw("gemm", np.random.default_rng(7)), PRIMARY["gemm"])
    store.append(record(PID, near.hash, best + 5, False, schedule=near.schedule.model_dump()))
    incomplete = analysis.summarize(store, "gemm", HW, efficiency())
    assert incomplete["complete"] is False
    assert incomplete["verdicts"]["m"]["provisional"] is True


def test_the_unfused_baseline_is_its_own_entry_and_never_enters_the_fused_lists(tmp_path):
    """P41: runs are grouped by (method, kind); the baseline is not a fused random run."""
    for kind in ("attention", "attention_unfused"):
        freeze(kind, tmp_path)
    store = MeasurementStore(tmp_path)
    pid = problem_id(PRIMARY["attention"])
    log_dir = tmp_path / "results" / "search" / pid
    for run_id, kind in (
        ("random-attention-s0", None),
        ("random-attention-s1", None),
        ("random-attention-s0-kind-attention_unfused", "attention_unfused"),
    ):
        seed = 1 if run_id.endswith("s1") else 0
        run_search(
            RunSpec(run_id, "random", "attention", seed, None, 6, None, kind),
            RandomSearch(kind or "attention"),
            FakeEvaluator(store),
            log_dir,
        )
    with_exp = MicroEfficiency.from_dict(
        {**micro_table(), "exp": {"ns_per_element": {"exp_libm": 4.5, "exp_neon_poly": 0.75}}}, HW
    )
    summary = analysis.summarize(store, "attention", HW, with_exp)
    assert summary["by_method"]["random"]["runs"] == 2
    assert len(summary["by_method"]["random"]["ttw"]) == 2
    baseline = summary["baselines"]["random:attention_unfused"]
    assert baseline["runs"] == 1 and len(baseline["ttw"]) == 1
    assert summary["runs"]["random-attention-s0-kind-attention_unfused"]["kind"] == (
        "attention_unfused"
    )
    assert "kind" not in summary["runs"]["random-attention-s0"]


def write_agent_run(
    store, run_id, model, statuses, *, header_extra=None, started="2026-12-12T00:00:00Z"
):
    """An agent log over the schedules of the random run, one trial per entry of `statuses`
    (`ok` trials reuse that run's schedules in order; other statuses carry no schedule)."""
    directory = store.root / "results" / "search" / PID
    lines = (directory / "random-gemm-s0.jsonl").read_text().splitlines()
    header = {
        **json.loads(lines[0]),
        "run_id": run_id,
        "method": "agent",
        "model": model,
        "experiment": True,
        "started_at": started,
        **(header_extra or {}),
    }
    source = [json.loads(line) for line in lines[1:]]
    out = [json.dumps(header)]
    next_ok = 0
    for i, status in enumerate(statuses):
        if status == "ok":
            trial = {**source[next_ok], "index": i}
            next_ok += 1
        else:
            trial = {
                "index": i,
                "raw": None,
                "status": status,
                "schedule_hash": None,
                "median_ns": None,
                "record_id": None,
                "meta": {},
            }
        out.append(json.dumps(trial))
    (directory / f"{run_id}.jsonl").write_text("\n".join(out) + "\n")


def write_ledger(store, rows):
    path = store.root / "results" / "agent" / "spend.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def charge(run_id, purpose, cost, at, model="m1"):
    return {
        "response_id": f"id-{run_id}-{at}",
        "run_id": run_id,
        "purpose": purpose,
        "model": model,
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "cost_usd": cost,
        "charged_at": at,
    }


def test_agent_runs_are_grouped_per_model_with_a_verdict_each(store):
    run_pair(store, budget=6)
    write_agent_run(store, "agent-gemm-m1-r1", "m1", ["ok"] * 6)
    write_agent_run(store, "agent-gemm-m1-r2", "m1", ["ok"] * 6)
    write_agent_run(store, "agent-gemm-m2-r1", "m2", ["ok"] * 6)
    summary = analysis.summarize(store, "gemm", HW, efficiency())
    assert "agent" not in summary["by_method"]
    assert summary["by_method"]["agent:m1"]["runs"] == 2
    assert summary["by_method"]["agent:m2"]["runs"] == 1
    assert set(summary["verdicts"]) == {"m1", "m2"}
    group = summary["by_method"]["agent:m1"]
    random_ttw = summary["by_method"]["random"]["ttw"]
    cost_ttw = summary["by_method"]["cost"]["ttw"]
    expected = agent_helped(group["ttw"], random_ttw, cost_ttw)
    assert summary["verdicts"]["m1"]["helped"] == expected.helped
    assert summary["verdicts"]["m1"]["reasons"] == expected.reasons


def test_discarded_and_incomplete_agent_runs_stay_out_of_everything(store):
    run_pair(store, budget=4)
    write_agent_run(store, "agent-gemm-m1-r1", "m1", ["ok"] * 4)
    write_agent_run(store, "agent-gemm-m1-r2", "m1", ["ok"] * 4, header_extra={"discarded": True})
    write_agent_run(store, "agent-gemm-m1-r3", "m1", ["ok"] * 4, header_extra={"incomplete": True})
    summary = analysis.summarize(store, "gemm", HW, efficiency())
    assert set(summary["runs"]) == {"random-gemm-s0", "cost-gemm-s0", "agent-gemm-m1-r1"}
    assert summary["by_method"]["agent:m1"]["runs"] == 1
    assert summary["excluded_runs"] == {
        "agent-gemm-m1-r2": "discarded",
        "agent-gemm-m1-r3": "incomplete",
    }


def test_a_run_reports_its_wasted_trials_by_status(store):
    run_pair(store, budget=6)
    write_agent_run(
        store,
        "agent-gemm-m1-r1",
        "m1",
        ["ok", "duplicate", "invalid", "ok", "duplicate", "compile_error", "incorrect", "crash"],
    )
    run = analysis.summarize(store, "gemm", HW, efficiency())["runs"]["agent-gemm-m1-r1"]
    assert run["wasted"] == {
        "duplicate": 2,
        "invalid": 1,
        "incorrect": 1,
        "compile_error": 1,
        "crash": 1,
    }
    assert (
        analysis.summarize(store, "gemm", HW, efficiency())["runs"]["random-gemm-s0"]["wasted"]
        == {}
    )


def test_an_agent_run_reports_spend_and_wall_time_from_the_ledger(store):
    run_pair(store, budget=3)
    write_agent_run(store, "agent-gemm-m1-r1", "m1", ["ok"] * 3, started="2026-12-12T00:00:00Z")
    write_ledger(
        store,
        [
            charge("discovery", "discovery", 0.5, "2026-12-09T00:00:00Z"),
            charge("agent-gemm-m1-r1", "proposal", 0.25, "2026-12-12T00:01:00Z"),
            charge("agent-gemm-m1-r1", "reask", 0.125, "2026-12-12T00:02:00Z"),
            charge("agent-gemm-m1-r1", "proposal", 0.5, "2026-12-12T00:10:00Z"),
            charge("agent-gemm-other-r1", "proposal", 9.0, "2026-12-12T00:11:00Z"),
        ],
    )
    summary = analysis.summarize(store, "gemm", HW, efficiency())
    run = summary["runs"]["agent-gemm-m1-r1"]
    assert run["spend_usd"] == pytest.approx(0.75)
    assert run["reask_usd"] == pytest.approx(0.125)
    assert run["calls"] == 3
    assert run["wall_s_charges"] == 9 * 60
    assert run["wall_s_log"] == 10 * 60
    group = summary["by_method"]["agent:m1"]
    assert group["spend_usd"] == pytest.approx(0.75)
    assert "spend_usd" not in summary["runs"]["random-gemm-s0"]


def test_the_summary_counts_trials_whose_effective_record_has_no_window(store):
    from dataclasses import replace

    run_pair(store, budget=5)
    log = read_log(store.root / "results" / "search" / PID / "random-gemm-s0.jsonl")
    inside = log.trials[0].schedule_hash
    old = store.effective_records(PID)
    rec = next(r for r in old if r.key.schedule_hash == inside)
    store.append(
        replace(rec, record_id="in-window", window_id="w1", measured_at="2026-12-09T00:00:00Z")
    )
    summary = analysis.summarize(store, "gemm", HW, efficiency())
    random_run = summary["runs"]["random-gemm-s0"]
    assert random_run["null_window_trials"] == 4  # five ok trials, one now has a window


def test_the_agent_group_has_a_median_and_quartile_curve(store):
    run_pair(store, budget=6)
    for r in (1, 2, 3):
        write_agent_run(store, f"agent-gemm-m1-r{r}", "m1", ["ok"] * 6)
    group = analysis.summarize(store, "gemm", HW, efficiency())["by_method"]["agent:m1"]
    assert len(group["curve_median"]) == len(group["curve_q1"]) == len(group["curve_q3"]) == 6
    for lo, mid, hi in zip(
        group["curve_q1"], group["curve_median"], group["curve_q3"], strict=True
    ):
        assert lo <= mid <= hi
    assert set(group["tiers_median"]) == {"25", "50", "100"}
