"""Traffic, work and imbalance of the attention schedules, and the cost model over them."""

import math

import pytest

from kernelforge.model.cost import Coeffs, predict, refit, terms
from kernelforge.model.hardware import Hardware, MicroEfficiency
from kernelforge.model.traffic_attention import traffic_attention
from kernelforge.problems import AttentionProblem
from kernelforge.schedule.types import AttentionSchedule
from kernelforge.schedule.validate import validate_schedule

MIB = 2**20
HW = Hardware(
    peak_gflops={1: 100.0, 8: 600.0},
    bw_gbps={"dram": {1: 60.0, 8: 64.0}, "l2": {1: 90.0, 8: 400.0}},
)
FUSED = {
    "kind": "attention",
    "br": 64,
    "bc": 64,
    "mr": 8,
    "nr": 8,
    "exp_impl": "libm",
    "k_unroll": 2,
    "kv_prefetch": False,
    "threads": 1,
    "partition": "heads",
}
GEMM = {
    "kind": "gemm",
    "mr": 8,
    "nr": 8,
    "kc": 64,
    "mc": 64,
    "nc": 512,
    "outer_order": "jc_pc_ic",
    "inner_order": "jr_ir",
    "pack_a": True,
    "pack_b": True,
    "k_unroll": 2,
    "prefetch": "off",
    "prefetch_distance": 1,
    "threads": 1,
    "partition": "rows",
    "fuse_epilogue": True,
}
UNFUSED = {"kind": "attention_unfused", "gemm": GEMM}
EXP_NS = {"exp_libm": 5.0, "exp_neon_poly": 1.0}


def eff(exp: bool = True) -> MicroEfficiency:
    rows = [
        {
            "mr": mr,
            "nr": nr,
            "k_unroll": ku,
            "pack_a": pa,
            "pack_b": pb,
            "gflops": 80.0,
        }
        for mr, nr in ((8, 8), (4, 4), (12, 4))
        for ku in (1, 2, 4)
        for pa in (True, False)
        for pb in (True, False)
    ]
    data = {"results": rows}
    if exp:
        data["exp"] = {"ns_per_element": EXP_NS}
    return MicroEfficiency.from_dict(data, HW)


def fused(problem: AttentionProblem, **overrides) -> AttentionSchedule:
    return validate_schedule({**FUSED, **overrides}, problem).schedule


def test_traffic_attention_kv_fits_once():
    # K and V of one head are 2 * 2048 * 64 * 4 bytes = 1 MiB, far below the L2 share of a task.
    p = AttentionProblem(1, 2048, 64, False)
    t = traffic_attention(fused(p), p, HW)
    kv = 2 * 2048 * 64 * 4
    assert t.dram_bytes == 2 * 2048 * 64 * 4 + kv  # Q and O, then K and V once
    assert t.compulsory_bytes == 4 * 2048 * 64 * 4


def test_each_head_reads_its_own_k_and_v():
    p = AttentionProblem(8, 2048, 64, False)
    t = traffic_attention(fused(p), p, HW)
    assert t.dram_bytes == 8 * 4 * 2048 * 64 * 4


def test_kv_is_read_once_per_q_block_when_it_does_not_fit():
    # 2 * 8192 * 64 * 4 = 4 MiB exceeds 0.75 * 16 MiB / 4 sharers = 3 MiB, so every q block of 64
    # rows streams K and V again: 128 times.
    p = AttentionProblem(1, 8192, 64, False)
    t = traffic_attention(fused(p, threads=8, partition="q_blocks"), p, HW)
    qo = 2 * 8192 * 64 * 4
    kv = 2 * 8192 * 64 * 4
    assert t.dram_bytes == qo + 128 * kv


def test_flops_and_exp_count_halve_under_a_causal_mask():
    full = AttentionProblem(8, 2048, 64, False)
    causal = AttentionProblem(8, 2048, 64, True)
    a = traffic_attention(fused(full), full, HW)
    b = traffic_attention(fused(causal), causal, HW)
    assert a.flops == 4 * 8 * 2048**2 * 64
    assert a.exp_count == 8 * 2048**2
    assert b.flops == a.flops / 2
    assert b.exp_count == a.exp_count / 2


def test_balanced_partitions_have_imbalance_one():
    p = AttentionProblem(8, 2048, 64, False)
    for partition in ("heads", "q_blocks", "heads_x_q_blocks"):
        t = traffic_attention(fused(p, threads=8, partition=partition), p, HW)
        assert t.imbalance == pytest.approx(1.0), partition


def test_threads_beyond_the_heads_leave_tasks_idle():
    p = AttentionProblem(3, 256, 64, False)
    t = traffic_attention(fused(p, threads=8, partition="heads"), p, HW)
    assert t.imbalance == pytest.approx(8 / 3)
    # Splitting the q blocks too keeps more of them busy: 3 heads * 4 q blocks = 12 units go in
    # runs of two, so six tasks get two units and two get none.
    split = traffic_attention(fused(p, threads=8, partition="heads_x_q_blocks"), p, HW)
    assert split.imbalance == pytest.approx(2 / (12 / 8))


def test_causal_q_block_runs_are_unbalanced_and_interleaved_heads_are_not():
    p = AttentionProblem(8, 2048, 64, True)
    runs = traffic_attention(fused(p, threads=4, partition="q_blocks"), p, HW)
    heads = traffic_attention(fused(p, threads=4, partition="heads"), p, HW)
    assert runs.imbalance > 1.4  # the last run holds the long rows
    assert heads.imbalance == pytest.approx(1.0)


def test_a_problem_inside_one_block_has_the_formula_flops():
    p = AttentionProblem(1, 8, 64, True)
    t = traffic_attention(fused(p, br=8, bc=16), p, HW)
    assert t.imbalance == pytest.approx(1.0)
    assert t.flops == 4 * 8 * 8 * 64 / 2


def test_unfused_counts_the_score_matrix_write_and_read():
    p = AttentionProblem(8, 2048, 64, False)
    s = validate_schedule(UNFUSED, p).schedule
    t = traffic_attention(s, p, HW)
    assert t.dram_bytes == 8 * (4 * 2048 * 64 * 4 + 2 * 2048 * 2048 * 4)
    assert t.flops == 4 * 8 * 2048**2 * 64
    assert t.exp_count == 8 * 2048**2


def test_unfused_gemms_do_not_skip_masked_work():
    p = AttentionProblem(8, 2048, 64, True)
    s = validate_schedule(UNFUSED, p).schedule
    t = traffic_attention(s, p, HW)
    assert t.flops == 4 * 8 * 2048**2 * 64  # the products are computed in full
    assert t.exp_count == 8 * 2048**2 / 2  # but only the unmasked scores are exponentiated


def test_a_gemm_problem_is_refused():
    from kernelforge.problems import GemmProblem

    p = AttentionProblem(1, 64, 64, False)
    with pytest.raises(TypeError, match="AttentionProblem"):
        traffic_attention(fused(p), GemmProblem(8, 8, 8, "none"), HW)


def test_compute_time_adds_the_exp_time_divided_by_the_threads():
    p = AttentionProblem(8, 512, 64, False)
    vs = validate_schedule({**FUSED, "threads": 4, "partition": "heads"}, p)
    t_compute, _t_dram, _t_l2, traffic = terms(vs, HW, eff())
    matmul = traffic.flops / (HW.peak_at(4) * 1e9 * 0.8)
    exp = traffic.exp_count * EXP_NS["exp_libm"] * 1e-9 / 4
    assert t_compute == pytest.approx(matmul + exp)


def test_neon_poly_is_predicted_faster_than_libm_when_exp_dominates():
    p = AttentionProblem(8, 512, 64, False)
    libm = validate_schedule({**FUSED, "exp_impl": "libm"}, p)
    poly = validate_schedule({**FUSED, "exp_impl": "neon_poly"}, p)
    assert predict(poly, HW, eff()).seconds < predict(libm, HW, eff()).seconds


def test_the_unfused_kind_always_uses_the_libm_time():
    p = AttentionProblem(8, 512, 64, False)
    vs = validate_schedule(UNFUSED, p)
    t_compute, *_ = terms(vs, HW, eff())
    traffic = traffic_attention(vs.schedule, p, HW)
    assert t_compute == pytest.approx(
        traffic.flops / (HW.peak_at(1) * 1e9 * 0.8) + traffic.exp_count * 5.0 * 1e-9
    )


def test_prediction_without_the_exp_measurement_fails_loudly():
    p = AttentionProblem(2, 128, 64, False)
    with pytest.raises(ValueError, match="exp"):
        predict(validate_schedule(FUSED, p), HW, eff(exp=False))


def test_predict_dispatches_on_the_kind_and_names_the_bound():
    p = AttentionProblem(8, 2048, 64, False)
    for raw in (FUSED, UNFUSED):
        prediction = predict(validate_schedule(raw, p), HW, eff())
        assert prediction.seconds > 0 and prediction.bound in ("compute", "dram", "l2")
    # 2 * L^2 * 4 bytes of scores per head make the unfused kind move more bytes.
    fused_dram = terms(validate_schedule(FUSED, p), HW, eff())[1]
    unfused_dram = terms(validate_schedule(UNFUSED, p), HW, eff())[1]
    assert unfused_dram > fused_dram


def test_the_model_ignores_what_changes_neither_bytes_nor_flops():
    # Rule R15: kv_prefetch and the k unroll are not in the model's inputs.
    p = AttentionProblem(8, 512, 64, False)
    a = predict(validate_schedule({**FUSED, "kv_prefetch": False}, p), HW, eff()).seconds
    b = predict(validate_schedule({**FUSED, "kv_prefetch": True}, p), HW, eff()).seconds
    assert a == b


def test_refit_works_on_attention_observations():
    p = AttentionProblem(8, 512, 64, False)
    observations = []
    for i, br in enumerate((8, 16, 32, 64, 128)):
        vs = validate_schedule({**FUSED, "br": br}, p)
        observations.append((vs, 1e-3 * (i + 1)))
    coeffs = refit(observations, HW, eff())
    assert isinstance(coeffs, Coeffs)
    assert all(math.isfinite(c) and c > 0 for c in (coeffs.compute, coeffs.bandwidth))
