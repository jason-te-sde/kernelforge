import json

import pytest

from kernelforge import paths
from kernelforge.model.hardware import Hardware
from kernelforge.report import tables
from kernelforge.search.analysis import NOT_REACHED
from kernelforge.search.runner import RunLog

HW = Hardware(
    peak_gflops={1: 100.0, 8: 550.0},
    bw_gbps={"dram": {1: 59.0, 8: 64.0}, "l2": {1: 90.0, 8: 410.0}},
)


def run(method, seed, ttw, *, fixed=None, model=None, spearman=0.5):
    return {
        "method": method,
        "seed": seed,
        "model": model,
        "fixed": fixed or {},
        "trials": 100,
        "ok_trials": 100,
        "ttw": ttw,
        "tiers": {"25": 3_000_000, "50": 2_000_000 + (seed or 0), "100": 1_000_000},
        "curve": [],
        "measured_trials": 100,
        "noisy_beyond_2x_trials": 0,
        "spearman_frozen": spearman,
        "spearman_refit": spearman,
        "top10_overlap_frozen": 2,
        "top10_overlap_refit": 3,
        "refit_coeffs": [0.5, 1.0],
    }


def summary(complete=True, with_agent=True):
    runs = {
        "random-gemm-s0": run("random", 0, 10, spearman=0.2),
        "random-gemm-s1": run("random", 1, NOT_REACHED, spearman=0.4),
        "cost-gemm-s0": run("cost", 0, 5, spearman=-0.1),
    }
    if with_agent:
        runs["agent-gemm-m-r1"] = run("agent", None, 4, model="m")
    data = {
        "problem_id": "gemm-2048x2048x2048-none",
        "complete": complete,
        "unresolved_noisy_within_2x": 0 if complete else 2,
        "runs": runs,
    }
    if with_agent:
        data["verdicts"] = {"m": {"helped": True, "reasons": ["median(agent) < median(random)"]}}
    return data


def test_method_table_lists_raw_values_medians_and_quartiles():
    text = tables.method_table(summary())
    random_row = next(line for line in text.splitlines() if line.startswith("| random"))
    assert "10, >100" in random_row  # raw per-run values, the sentinel shown as ">100"
    assert "wasted trials" in text
    assert "| cost | 1 | 5 |" in text


def test_method_table_counts_wasted_trials_by_status(tmp_path):
    from kernelforge.search.state import Trial

    header = {"method": "random", "model": None, "fixed": {}}
    trials = [
        Trial(0, None, "ok", "h", 1, "r"),
        Trial(1, None, "invalid", None, None, None),
        Trial(2, None, "invalid", None, None, None),
        Trial(3, None, "crash", None, None, None),
    ]
    log = RunLog(tmp_path / "x.jsonl", header, trials)
    assert tables.wasted_by_status([log]) == {"random": {"invalid": 2, "crash": 1}}
    assert "crash 1, invalid 2" in tables.method_table(summary(), [log])


def test_method_table_leaves_excluded_runs_out_of_the_wasted_column(tmp_path):
    from kernelforge.search.state import Trial

    def log(run_id, status):
        header = {"run_id": run_id, "method": "random", "model": None, "fixed": {}}
        return RunLog(
            tmp_path / f"{run_id}.jsonl", header, [Trial(0, None, status, None, None, None)]
        )

    logs = [log("random-gemm-s0", "invalid"), log("random-gemm-s9", "crash")]
    data = summary()
    data["excluded_runs"] = {"random-gemm-s9": "discarded"}
    text = tables.method_table(data, logs)
    assert "invalid 1" in text
    assert "crash" not in text


def test_rank_table_carries_the_recorded_notes():
    text = tables.rank_table(summary())
    assert "range restriction" in text
    assert "not identifiable" in text
    assert "median 0.30" in text  # the quality figure is the Spearman over the random runs
    other = summary()
    other["problem_id"] = "gemm-512x4096x1024-bias_gelu"
    assert "not identifiable" not in tables.rank_table(other)


def test_verdict_is_provisional_while_the_summary_is_incomplete():
    assert "Verdict for m: the agent helped" in tables.verdict_section(summary())
    text = tables.verdict_section(summary(complete=False))
    assert "Verdict for m (provisional)" in text
    assert "settles the best-known value" in text


def test_verdict_section_gives_one_verdict_per_model():
    data = summary()
    data["runs"]["agent-gemm-n-r1"] = run("agent", None, 90, model="n")
    data["verdicts"]["n"] = {"helped": False, "reasons": ["fail: median(agent)=90"]}
    text = tables.verdict_section(data)
    assert "Verdict for m: the agent helped" in text
    assert "Verdict for n: the agent did not help" in text


def test_verdict_section_without_agent_runs():
    assert "No agent runs" in tables.verdict_section(summary(with_agent=False))


def entry(key, roles, median, threads=8, schedule_extra=None):
    return {
        "id": f"{key}-x",
        "problem_key": key,
        "roles": roles,
        "median_ns": median,
        "cv": 0.02,
        "gflops": 300.0,
        "workspace_bytes": 0,
        "schedule_hash": "a" * 64,
        "quiet": True,
        "schedule": {"threads": threads, **(schedule_extra or {})},
    }


def test_baseline_table_notes_accelerate_and_the_moe_baseline():
    window = {
        "entries": [entry("gemm", ["best"], 55_000_000)],
        "baselines": [
            {
                "problem_id": "gemm-2048x2048x2048-none",
                "threads": 8,
                "quiet": True,
                "torch_config": "Build settings: BLAS_INFO=accelerate, X=1",
                "labels": {"mm": "torch.mm"},
                "variants": {"mm": {"median_ns": 11_000_000, "cv": 0.03}},
            }
        ],
    }
    text = tables.baseline_table(window)
    assert "torch.mm, 8 threads" in text and "0.20" in text
    assert "Accelerate" in text and "hand-written" in text
    window["baselines"][0]["torch_config"] = "BLAS_INFO=openblas"
    assert "Accelerate" not in tables.baseline_table(window)


def test_best_table_reports_the_share_of_the_neon_peak():
    window = {"entries": [entry("gemm", ["best"], 55_000_000)], "baselines": []}
    text = tables.best_table(window, HW)
    assert "54.5%" in text  # 300 / 550


def test_reproducibility_table():
    text = tables.reproducibility_table(
        {
            "k": {
                "windows": 3,
                "medians_ns": [100_000_000, 102_000_000, 101_000_000],
                "within_window_cv": [0.01, 0.02, 0.03],
                "between_window_spread": 0.0198,
            },
            "j": {
                "windows": 1,
                "medians_ns": [1_000_000],
                "within_window_cv": [0.01],
                "between_window_spread": None,
            },
        }
    )
    assert "1.98%" in text and "100.00, 102.00, 101.00" in text
    assert "| j | 1 | 1.00 | 1.0% | - |" in text


def test_fusion_table_rows_come_from_the_window():
    from kernelforge.problems import PRIMARY

    raw = json.loads(
        (paths.repo_root() / "results" / "search" / "gemm-512x4096x1024-bias_gelu")
        .joinpath("cost-gemm_mlp-s0-fix-fuse_epilogue-true.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[1]
    )["raw"]
    window = {
        "entries": [
            {**entry("gemm_mlp", ["best", "fused_best"], 18_000_000), "schedule": raw},
            {
                **entry("gemm_mlp", ["unfused_best"], 23_000_000),
                "schedule": {**raw, "fuse_epilogue": False},
            },
        ]
    }
    assert PRIMARY["gemm_mlp"]
    text = tables.fusion_table(window, HW)
    fused, unfused = [line for line in text.splitlines() if line.startswith("| gemm_mlp")]
    assert "fused" in fused and "unfused" in unfused
    modeled_fused, modeled_unfused = (float(line.split("|")[-3]) for line in (fused, unfused))
    assert modeled_unfused > modeled_fused  # the unfused epilogue reads and writes C again


@pytest.mark.parametrize("name", ["gemm-2048x2048x2048-none", "gemm-512x4096x1024-bias_gelu"])
def test_committed_summaries_render(name):
    path = paths.repo_root() / "results" / "search" / name / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert tables.method_table(data).count("\n") >= 3
    assert tables.rank_table(data)


def test_a_non_quiet_entry_is_shown_as_excluded_never_as_a_number():
    noisy = {**entry("gemm", ["best"], 55_000_000), "quiet": False}
    window = {
        "entries": [noisy],
        "baselines": [
            {
                "problem_id": "gemm-2048x2048x2048-none",
                "threads": 8,
                "quiet": False,
                "torch_config": "",
                "labels": {"mm": "torch.mm"},
                "variants": {"mm": {"median_ns": 11_000_000, "cv": 0.03}},
            }
        ],
    }
    for text in (tables.best_table(window, HW), tables.baseline_table(window)):
        assert "excluded" in text
        assert "55.00" not in text and "11.00" not in text and "300.0" not in text


def test_a_non_quiet_baseline_is_excluded_beside_a_quiet_kernel():
    window = {
        "entries": [entry("gemm", ["best"], 55_000_000)],
        "baselines": [
            {
                "problem_id": "gemm-2048x2048x2048-none",
                "threads": 8,
                "quiet": False,
                "torch_config": "",
                "labels": {"mm": "torch.mm"},
                "variants": {"mm": {"median_ns": 11_000_000, "cv": 0.03}},
            }
        ],
    }
    text = tables.baseline_table(window)
    assert "excluded" in text and "11.00" not in text and "55.00" in text


def test_the_roofline_leaves_out_non_quiet_entries():
    from kernelforge.report import build

    trial = json.loads(
        (
            paths.repo_root()
            / "results"
            / "search"
            / "gemm-2048x2048x2048-none"
            / "random-gemm-s0.jsonl"
        )
        .read_text()
        .splitlines()[1]
    )
    noisy = {**entry("gemm", ["best"], 55_000_000), "schedule": trial["raw"], "quiet": False}
    assert build.roofline_points({"entries": [noisy]}, HW) == []


def test_the_unfused_run_is_a_baseline_row_apart_from_the_fused_random_row():
    data = summary(with_agent=False)
    data["runs"]["random-attention-s0-kind-attention_unfused"] = {
        **run("random", 0, 30),
        "kind": "attention_unfused",
    }
    text = tables.method_table(data)
    rows = [line for line in text.splitlines() if line.startswith("| random")]
    assert len(rows) == 2
    fused = next(r for r in rows if "baseline" not in r)
    baseline = next(r for r in rows if "baseline" in r)
    assert "| 2 | 10, >100 |" in fused  # the baseline's 30 is not in the fused list
    assert "attention_unfused" in baseline and "| 1 | 30 |" in baseline
    assert "baseline" in tables.rank_table(data) or "attention_unfused" in tables.rank_table(data)


def test_settled_fusion_takes_the_attention_unfused_entry_not_the_first_by_id():
    from kernelforge.headline import load_plan

    root = paths.repo_root()
    settled = json.loads((root / "results" / "headline" / "settled.json").read_text())
    plan = {e.id: e for e in load_plan(root)[0]}
    # an unfused_best entry of another problem that sorts before every attention entry
    donor = "gemm_mlp-cc46925bbcba"
    assert "unfused_best" in settled["entries"][donor]["roles"]
    settled["entries"] = {**settled["entries"], "a-other": settled["entries"][donor]}
    plan["a-other"] = plan[donor]
    text = tables.settled_fusion_table(settled, plan, HW)
    assert "attention-593d326accc5" in text
    assert "a-other" not in text
