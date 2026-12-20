import pytest

from kernelforge.model.cost import Coeffs, Prediction, predict, refit, terms
from kernelforge.model.hardware import Hardware, MicroEfficiency
from kernelforge.problems import GemmProblem
from kernelforge.schedule.validate import validate_schedule

RAW = {
    "kind": "gemm",
    "mr": 8,
    "nr": 8,
    "kc": 256,
    "mc": 128,
    "nc": 512,
    "outer_order": "jc_pc_ic",
    "inner_order": "jr_ir",
    "pack_a": True,
    "pack_b": True,
    "k_unroll": 4,
    "prefetch": "off",
    "prefetch_distance": 1,
    "threads": 1,
    "partition": "rows",
    "fuse_epilogue": False,
}
HW = Hardware(
    peak_gflops={1: 100.0, 8: 600.0},
    bw_gbps={"dram": {1: 2.0, 8: 3.0}, "l2": {1: 90.0, 8: 400.0}},
)


def eff(value: float = 0.8) -> MicroEfficiency:
    return MicroEfficiency.from_dict(
        {
            "results": [
                {
                    "mr": mr,
                    "nr": nr,
                    "k_unroll": ku,
                    "pack_a": pa,
                    "pack_b": pb,
                    "gflops": 100.0 * value,
                }
                for mr, nr in ((4, 4), (8, 8), (12, 4), (4, 12), (8, 4), (4, 8), (16, 4))
                for ku in (1, 2, 4, 8)
                for pa in (True, False)
                for pb in (True, False)
            ]
        },
        HW,
    )


def vs(problem: GemmProblem, **overrides):
    return validate_schedule({**RAW, **overrides}, problem)


def test_micro_efficiency_is_gflops_over_the_single_thread_peak():
    assert eff(0.8).lookup(8, 8, 4, True, True) == pytest.approx(0.8)
    with pytest.raises(ValueError, match="no micro-kernel timing"):
        eff().lookup(12, 8, 4, True, True)


def test_predict_bound_labels():
    cache_resident = vs(GemmProblem(1024, 1024, 1024, "none"))
    assert predict(cache_resident, HW, eff()).bound == "compute"
    # K = 8 does a few FLOPs per byte of C, so DRAM decides.
    tiny_ai = vs(GemmProblem(2048, 2048, 8, "none"), pack_a=False, pack_b=False)
    pred = predict(tiny_ai, HW, eff())
    assert isinstance(pred, Prediction)
    assert pred.bound == "dram"


def test_predict_is_imbalance_times_the_largest_term():
    v = vs(GemmProblem(7, 64, 32, "none"), mr=4, nr=4, threads=8, partition="rows")
    t_compute, t_dram, t_l2, traffic = terms(v, HW, eff())
    assert predict(v, HW, eff()).seconds == pytest.approx(
        traffic.imbalance * max(t_compute, t_dram, t_l2)
    )


def test_coefficients_scale_the_terms():
    v = vs(GemmProblem(1024, 1024, 1024, "none"))
    base = predict(v, HW, eff()).seconds
    assert predict(v, HW, eff(), Coeffs(compute=2.0)).seconds == pytest.approx(base / 2)


def test_predict_ignores_prefetch_and_inner_order():
    p = GemmProblem(512, 512, 512, "none")
    a = predict(vs(p), HW, eff()).seconds
    b = predict(vs(p, prefetch="ab", prefetch_distance=4, inner_order="ir_jr"), HW, eff()).seconds
    assert a == b


def test_refit_recovers_coefficients():
    truth = Coeffs(0.5, 2.0)
    shapes = [
        (1024, 1024, 1024),
        (512, 512, 2048),
        (2048, 2048, 8),
        (4096, 4096, 16),
        (1024, 1024, 64),
        (256, 256, 256),
    ]
    observations = []
    bounds = set()
    for m, n, k in shapes:
        v = vs(GemmProblem(m, n, k, "none"), pack_a=(k > 100), pack_b=(k > 100))
        pred = predict(v, HW, eff(), truth)
        bounds.add(pred.bound)
        observations.append((v, pred.seconds))
    assert {"compute", "dram"} <= bounds
    fitted = refit(observations, HW, eff())
    assert fitted.compute == pytest.approx(0.5, rel=0.01)
    assert fitted.bandwidth == pytest.approx(2.0, rel=0.01)


def test_refit_with_fewer_than_three_observations_returns_defaults():
    v = vs(GemmProblem(512, 512, 512, "none"))
    assert refit([(v, 1.0), (v, 2.0)], HW, eff()) == Coeffs()


def test_refit_is_deterministic_and_bounded():
    v = vs(GemmProblem(512, 512, 512, "none"))
    obs = [(v, 1e-9)] * 3 + [(vs(GemmProblem(1024, 1024, 1024, "none")), 1e-9)]
    first = refit(obs, HW, eff())
    assert first == refit(obs, HW, eff())
    assert 0.1 <= first.compute <= 10.0 and 0.1 <= first.bandwidth <= 10.0
