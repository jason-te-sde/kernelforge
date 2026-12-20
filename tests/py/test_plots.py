from pathlib import Path

from kernelforge.model.hardware import Hardware
from kernelforge.report.plots import plot_roofline_ceilings


def test_roofline_ceilings_plot_is_a_deterministic_svg(tmp_path: Path):
    hw = Hardware(
        peak_gflops={1: 90.0, 4: 300.0, 8: 400.0},
        bw_gbps={
            "l1": {1: 130.0, 4: 500.0, 8: 800.0},
            "l2": {1: 100.0, 4: 300.0, 8: 400.0},
            "dram": {1: 60.0, 4: 90.0, 8: 100.0},
        },
    )
    first, second = tmp_path / "a.svg", tmp_path / "b.svg"
    plot_roofline_ceilings(hw, first)
    plot_roofline_ceilings(hw, second)
    text = first.read_text(encoding="utf-8")
    assert "<svg" in text
    assert text == second.read_text(encoding="utf-8")
    assert "/Users/" not in text


HW = Hardware(
    peak_gflops={1: 90.0, 4: 300.0, 8: 400.0},
    bw_gbps={
        "l1": {1: 130.0, 4: 500.0, 8: 800.0},
        "l2": {1: 100.0, 4: 300.0, 8: 400.0},
        "dram": {1: 60.0, 4: 90.0, 8: 100.0},
    },
)


def test_roofline_svg_draws_the_points_deterministically(tmp_path: Path):
    from kernelforge.model.roofline import RooflinePoint
    from kernelforge.report.plots import roofline_svg

    points = [
        RooflinePoint("gemm", 60.0, 250.0, 8),
        RooflinePoint("attention", 20.0, 120.0, 8),
        RooflinePoint("gemm 1 thread", 60.0, 70.0, 1),
    ]
    first, second = tmp_path / "a.svg", tmp_path / "b.svg"
    roofline_svg(points, HW, first)
    roofline_svg(points, HW, second)
    text = first.read_text(encoding="utf-8")
    assert text == second.read_text(encoding="utf-8")
    assert "gemm" in text and "attention" in text
    assert "/Users/" not in text and "/Volumes/" not in text


def test_roofline_svg_needs_at_least_one_point(tmp_path: Path):
    import pytest

    from kernelforge.report.plots import roofline_svg

    with pytest.raises(ValueError, match="no points"):
        roofline_svg([], HW, tmp_path / "x.svg")


def test_search_curves_plots_the_committed_gemm_runs(tmp_path: Path):
    from kernelforge.report.plots import search_curves

    out = tmp_path / "curves.svg"
    search_curves("gemm", out)
    text = out.read_text(encoding="utf-8")
    assert "<svg" in text and "random" in text and "cost" in text
    again = tmp_path / "again.svg"
    search_curves("gemm", again)
    assert text == again.read_text(encoding="utf-8")


def test_search_curves_without_a_summary_is_an_error(tmp_path: Path):
    import pytest

    from kernelforge.report.plots import search_curves

    with pytest.raises(FileNotFoundError, match="kf analyze"):
        search_curves("moe", tmp_path / "x.svg", root=tmp_path)
