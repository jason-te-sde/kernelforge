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
