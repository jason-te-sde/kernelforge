import pytest

from kernelforge.model.hardware import Hardware
from kernelforge.model.roofline import RooflinePoint, attainable_gflops, bound_of


def make_hw() -> Hardware:
    return Hardware(
        peak_gflops={1: 100.0, 4: 100.0, 8: 100.0},
        bw_gbps={
            "l1": {1: 100.0, 4: 100.0, 8: 100.0},
            "l2": {1: 50.0, 4: 50.0, 8: 50.0},
            "dram": {1: 10.0, 4: 10.0, 8: 10.0},
        },
    )


def test_attainable_is_min_of_ceilings():
    hw = make_hw()
    assert attainable_gflops(5.0, hw, 1) == pytest.approx(50.0)
    assert attainable_gflops(20.0, hw, 1) == pytest.approx(100.0)


def test_attainable_uses_the_requested_level():
    assert attainable_gflops(1.0, make_hw(), 4, level="l2") == pytest.approx(50.0)


def test_bound_boundary():
    hw = make_hw()
    assert bound_of(10.0, hw, 1) == "compute"
    assert bound_of(9.99, hw, 1) == "bandwidth"


def test_point_percentages():
    hw = make_hw()
    point = RooflinePoint(name="gemm", ai=5.0, achieved_gflops=25.0, threads=1)
    assert point.pct_of_peak(hw) == pytest.approx(25.0)
    assert point.pct_of_attainable(hw) == pytest.approx(50.0)
