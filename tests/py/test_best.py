"""The best-known schedules and the list the headline windows re-measure."""

import pytest

from kernelforge.evaluator.store import MeasurementStore
from kernelforge.problems import PRIMARY, SUPPLEMENTARY, problem_id
from kernelforge.schedule.space import freeze
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search import analysis, best
from kernelforge.search.random_search import RandomSearch
from kernelforge.search.runner import RunSpec, run_search
from search_fakes import FakeEvaluator, record

GEMM_PID = problem_id(PRIMARY["gemm"])


@pytest.fixture
def store(tmp_path):
    for kind in ("gemm", "attention", "attention_unfused"):
        freeze(kind, tmp_path)
    return MeasurementStore(tmp_path)


def search(store, key, run_id, seed, budget=12, *, kind=None, fixed=None, method="random"):
    problem = PRIMARY[key]
    log_dir = store.root / "results" / "search" / problem_id(problem)
    run_kind = kind or ("gemm" if key.startswith("gemm") else "attention")
    run_search(
        RunSpec(run_id, method, key, seed, None, budget, fixed, kind),
        RandomSearch(run_kind, fixed=fixed),
        FakeEvaluator(store),
        log_dir,
    )


def test_best_known_is_the_analysis_best_with_its_schedule(store):
    search(store, "gemm", "random-gemm-s0", 0)
    search(store, "gemm", "random-gemm-s1", 1)
    found, skipped = best.find_best(store, store.root)
    logs = analysis.load_logs(store.root, GEMM_PID)
    schedule_hash, ns = analysis.best_known(store, GEMM_PID, logs)
    assert found["gemm"].schedule_hash == schedule_hash
    assert found["gemm"].median_ns == ns
    assert validate_schedule(found["gemm"].raw, PRIMARY["gemm"]).hash == schedule_hash
    assert found["gemm"].source == "search"
    assert found["gemm"].kind == "gemm"


def test_problems_without_results_are_skipped_with_a_reason_never_invented(store):
    search(store, "gemm", "random-gemm-s0", 0, budget=4)
    found, skipped = best.find_best(store, store.root)
    assert set(found) == {"gemm"}
    assert set(skipped) == {"gemm_mlp", "attention", "moe", *SUPPLEMENTARY}
    assert "no search logs" in skipped["attention"]
    assert "no search logs" in skipped["moe"]
    assert "parent" in skipped["attention_causal"]


def test_a_supplementary_problem_needs_a_quiet_measurement_of_the_parents_best(store):
    search(store, "attention", "random-attention-s0", 0, budget=6)
    found, skipped = best.find_best(store, store.root)
    assert "attention" in found
    assert "headline" in skipped["attention_causal"]
    supp = SUPPLEMENTARY["attention_causal"]
    vs = validate_schedule(found["attention"].raw, supp)
    store.append(record(problem_id(supp), vs.hash, 1234, quiet=False))
    assert "attention_causal" not in best.find_best(store, store.root)[0]  # noisy does not count
    store.append(record(problem_id(supp), vs.hash, 1200, quiet=True))
    found, _ = best.find_best(store, store.root)
    assert found["attention_causal"].schedule_hash == vs.hash
    assert found["attention_causal"].source == "parent"
    assert found["attention_causal"].raw == found["attention"].raw


def test_plan_lists_the_best_and_the_top_five_of_each_method_once(store):
    search(store, "gemm", "random-gemm-s0", 0, budget=14)
    search(store, "gemm", "random-gemm-s1", 1, budget=14)
    entries, skipped = best.plan_entries(store, store.root)
    gemm = [e for e in entries if e.problem_key == "gemm"]
    assert len({e.schedule_hash for e in gemm}) == len(gemm)  # no schedule twice
    top = [e for e in gemm if "top5:random" in e.roles]
    assert len(top) == 5
    ranked = sorted(
        {t.schedule_hash for log in analysis.load_logs(store.root, GEMM_PID) for t in log.trials}
        & {e.schedule_hash for e in gemm},
        key=lambda h: (analysis.effective_ns(store, GEMM_PID, h) or 0, h),
    )
    assert gemm[0].roles[0] == "best" and gemm[0].schedule_hash == ranked[0]
    assert "attention" in skipped


def test_plan_splits_the_fusion_pair_and_the_attention_kinds(store):
    freeze("gemm", store.root)
    mlp = PRIMARY["gemm_mlp"]
    log_dir = store.root / "results" / "search" / problem_id(mlp)
    for fused in (True, False):
        run_search(
            RunSpec(
                f"random-gemm_mlp-s0-fix-fuse_epilogue-{fused}".lower(),
                "random",
                "gemm_mlp",
                0,
                None,
                6,
                {"fuse_epilogue": fused},
            ),
            RandomSearch("gemm", fixed={"fuse_epilogue": fused}),
            FakeEvaluator(store),
            log_dir,
        )
    search(store, "attention", "random-attention-s0", 0, budget=6)
    search(
        store,
        "attention",
        "random-attention-s0-kind-attention_unfused",
        0,
        budget=6,
        kind="attention_unfused",
    )
    entries, _ = best.plan_entries(store, store.root)
    roles = {r for e in entries for r in e.roles}
    assert {"fused_best", "unfused_best"} <= roles
    mlp_entries = [e for e in entries if e.problem_key == "gemm_mlp"]
    assert {e.raw["fuse_epilogue"] for e in mlp_entries if "fused_best" in e.roles} == {True}
    assert {e.raw["fuse_epilogue"] for e in mlp_entries if "unfused_best" in e.roles} == {False}
    unfused = [e for e in entries if "unfused_best" in e.roles and e.problem_key == "attention"]
    assert len(unfused) == 1 and unfused[0].kind == "attention_unfused"
    # The headline measures the supplementary problems with the parent's best, once measured or not.
    supp = [e for e in entries if e.problem_key in SUPPLEMENTARY]
    assert {e.problem_key for e in supp} == {"attention_causal", "attention_long"}
    assert all("parent_best" in e.roles for e in supp)
