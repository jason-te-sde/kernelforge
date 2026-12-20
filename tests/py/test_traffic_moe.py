"""Traffic, work and imbalance of the MoE schedules, and the cost model over them."""

import math

import pytest

from kernelforge.model.cost import Coeffs, predict, refit, terms
from kernelforge.model.hardware import Hardware, MicroEfficiency
from kernelforge.model.traffic_gemm import FLOAT_BYTES, GELU_FLOPS, gemm_traffic
from kernelforge.model.traffic_moe import traffic_moe
from kernelforge.problems import PRIMARY, GemmProblem, MoeProblem
from kernelforge.schedule.types import GemmSchedule
from kernelforge.schedule.validate import validate_schedule

HW = Hardware(
    peak_gflops={1: 100.0, 8: 600.0},
    bw_gbps={"dram": {1: 60.0, 8: 64.0}, "l2": {1: 90.0, 8: 400.0}},
)
MOE = {
    "kind": "moe",
    "mr": 8,
    "nr": 8,
    "kc": 256,
    "mc": 64,
    "nc": 512,
    "k_unroll": 2,
    "threads": 1,
    "partition": "by_expert",
    "fuse_gating": True,
    "fuse_gelu": True,
    "fuse_combine": True,
}
P = PRIMARY["moe"]
assert isinstance(P, MoeProblem)
BALANCED = [P.tokens * P.top_k // P.experts] * P.experts  # 256 each


def eff() -> MicroEfficiency:
    rows = [
        {"mr": mr, "nr": nr, "k_unroll": ku, "pack_a": pa, "pack_b": pb, "gflops": 80.0}
        for mr, nr in ((8, 8), (4, 4), (12, 4))
        for ku in (1, 2, 4)
        for pa in (True, False)
        for pb in (True, False)
    ]
    return MicroEfficiency.from_dict({"results": rows}, HW)


def schedule(problem: MoeProblem = P, **overrides):
    return validate_schedule({**MOE, **overrides}, problem).schedule


def traffic(problem: MoeProblem = P, counts=BALANCED, **overrides):
    return traffic_moe(schedule(problem, **overrides), problem, HW, counts)


def test_the_flops_are_the_two_ffn_products_gating_and_gelu():
    t = traffic()
    tk = P.tokens * P.top_k
    expected = tk * 2 * P.d_model * P.d_ff * 2  # two products of 2 d d_ff per (token, slot)
    expected += 2 * P.tokens * P.d_model * P.experts  # gating
    expected += tk * P.d_ff * GELU_FLOPS
    assert t.flops == pytest.approx(expected)


def test_per_expert_gemm_traffic_comes_from_gemm_traffic_with_m_equal_to_the_count():
    counts = [400, 0, 500, 200, 300, 250, 148, 250]
    t = traffic(counts=counts)
    g = GemmSchedule(
        kind="gemm", mr=8, nr=8, kc=256, mc=64, nc=512, outer_order="ic_jc_pc",
        inner_order="jr_ir", pack_a=True, pack_b=True, k_unroll=2, prefetch="off",
        prefetch_distance=1, threads=1, partition="rows", fuse_epilogue=False,
    )  # fmt: skip
    gemm_dram = 0.0
    for c in counts:
        if c == 0:
            continue
        gemm_dram += gemm_traffic(g, GemmProblem(c, P.d_ff, P.d_model, "none"), HW).dram_bytes
        gemm_dram += gemm_traffic(g, GemmProblem(c, P.d_model, P.d_ff, "none"), HW).dram_bytes
    tk = P.tokens * P.top_k
    extra = P.tokens * P.d_model * FLOAT_BYTES + 2 * tk * P.d_model * FLOAT_BYTES
    assert t.dram_bytes == pytest.approx(gemm_dram + extra)


def test_an_empty_expert_loads_no_weights():
    full = traffic(counts=BALANCED)
    # The same 2048 slots on four experts: half the weights are never read.
    half = traffic(counts=[512] * 4 + [0] * 4)
    assert half.compulsory_bytes < full.compulsory_bytes
    weights = 2 * P.d_model * P.d_ff * FLOAT_BYTES
    assert full.compulsory_bytes - half.compulsory_bytes == pytest.approx(4 * weights)


def test_the_unfused_gelu_pass_adds_a_round_trip_of_h():
    tk = P.tokens * P.top_k
    fused = traffic()
    unfused = traffic(fuse_gelu=False)
    assert unfused.dram_bytes - fused.dram_bytes == 2 * tk * P.d_ff * FLOAT_BYTES
    assert unfused.flops == fused.flops


def test_the_unfused_combine_adds_a_round_trip_of_the_expert_outputs():
    tk = P.tokens * P.top_k
    fused = traffic()
    unfused = traffic(fuse_combine=False)
    assert unfused.dram_bytes - fused.dram_bytes == 2 * tk * P.d_model * FLOAT_BYTES


def test_gating_reads_x_once_and_fusing_it_changes_no_traffic():
    assert traffic(fuse_gating=False).dram_bytes == traffic().dram_bytes
    assert traffic(fuse_gating=False).flops == traffic().flops


def test_balanced_routing_has_imbalance_one_for_both_partitions():
    for partition in ("by_expert", "by_tiles"):
        for threads in (2, 4, 8):
            t = traffic(threads=threads, partition=partition)
            assert t.imbalance == pytest.approx(1.0, abs=0.05), (partition, threads)


def test_a_skewed_routing_is_imbalanced_by_expert_and_not_by_tiles():
    counts = [1024, 146, 146, 146, 146, 146, 147, 147]
    by_expert = traffic(counts=counts, threads=8, partition="by_expert", mc=32, nc=256)
    by_tiles = traffic(counts=counts, threads=8, partition="by_tiles", mc=32, nc=256)
    # One task holds half of all the work: 1024 / 2048 of it against a fair share of 1/8.
    assert by_expert.imbalance == pytest.approx(0.5 / (1 / 8), rel=0.02)
    assert by_tiles.imbalance < 1.1
    assert by_tiles.imbalance < by_expert.imbalance


def test_by_expert_maps_expert_e_to_task_e_mod_t():
    # Experts 0 and 4 share task 0 on four threads.
    counts = [500, 100, 100, 100, 500, 100, 100, 548]
    t = traffic(counts=counts, threads=4, partition="by_expert")
    work = [
        counts[0] + counts[4],
        counts[1] + counts[5],
        counts[2] + counts[6],
        counts[3] + counts[7],
    ]
    assert t.imbalance == pytest.approx(max(work) / (sum(work) / 4), rel=0.01)


def test_one_thread_is_never_imbalanced():
    assert traffic(counts=[2048, 0, 0, 0, 0, 0, 0, 0]).imbalance == pytest.approx(1.0)


def test_threads_beyond_the_work_leave_tasks_idle():
    counts = [2048, 0, 0, 0, 0, 0, 0, 0]
    t = traffic(counts=counts, threads=8, partition="by_expert")
    assert t.imbalance == pytest.approx(8.0)


def test_the_counts_must_describe_the_problem():
    s = schedule()
    with pytest.raises(ValueError, match="expert_counts"):
        traffic_moe(s, P, HW, [256] * 7)
    with pytest.raises(ValueError, match="2048"):
        traffic_moe(s, P, HW, [256] * 7 + [255])
    with pytest.raises(ValueError, match="negative"):
        traffic_moe(s, P, HW, [-1, 257] + [256] * 6)
    with pytest.raises(TypeError, match="MoeProblem"):
        traffic_moe(s, GemmProblem(8, 8, 8, "none"), HW, BALANCED)  # type: ignore[arg-type]


def test_the_cost_model_needs_the_expert_counts_for_moe():
    vs = validate_schedule(MOE, P)
    with pytest.raises(ValueError, match="expert_counts"):
        predict(vs, HW, eff())
    prediction = predict(vs, HW, eff(), expert_counts=BALANCED)
    assert prediction.seconds > 0 and prediction.bound in ("compute", "dram", "l2")
    t_compute, t_dram, t_l2, tr = terms(vs, HW, eff(), BALANCED)
    assert t_compute == pytest.approx(tr.flops / (HW.peak_at(1) * 1e9 * 0.8))
    assert t_dram == pytest.approx(tr.dram_bytes / (HW.bw_at("dram", 1) * 1e9))


def test_a_skew_makes_the_by_expert_prediction_slower_than_the_by_tiles_one():
    counts = [1024, 146, 146, 146, 146, 146, 147, 147]
    a = validate_schedule({**MOE, "threads": 8, "partition": "by_expert"}, P)
    b = validate_schedule({**MOE, "threads": 8, "partition": "by_tiles"}, P)
    assert (
        predict(a, HW, eff(), expert_counts=counts).seconds
        > predict(b, HW, eff(), expert_counts=counts).seconds
    )


def test_the_model_ignores_what_changes_neither_bytes_nor_flops():
    # Rule R15: the fused gating and the k unroll are not in the model's inputs.
    a = predict(validate_schedule(MOE, P), HW, eff(), expert_counts=BALANCED).seconds
    b = predict(
        validate_schedule({**MOE, "fuse_gating": False}, P), HW, eff(), expert_counts=BALANCED
    ).seconds
    assert a == b


def test_refit_works_on_moe_observations():
    observations = []
    for i, kc in enumerate((64, 128, 192, 256, 384)):
        observations.append((validate_schedule({**MOE, "kc": kc}, P), 1e-2 * (i + 1)))
    coeffs = refit(observations, HW, eff(), expert_counts=BALANCED)
    assert isinstance(coeffs, Coeffs)
    assert all(math.isfinite(c) and c > 0 for c in (coeffs.compute, coeffs.bandwidth))
