import json
from pathlib import Path

import pytest

from kernelforge.evaluator.machine import load_hardware
from kernelforge.model.hardware import Hardware, MicroEfficiency


def make_hw() -> Hardware:
    return Hardware(
        peak_gflops={1: 100.0, 4: 400.0, 8: 600.0},
        bw_gbps={"dram": {1: 60.0, 4: 100.0, 8: 110.0}},
    )


def test_interpolation():
    hw = make_hw()
    assert hw.peak_at(6) == pytest.approx(500.0)
    assert hw.peak_at(16) == pytest.approx(600.0)


def test_interpolation_is_clamped_below_and_exact_at_samples():
    hw = make_hw()
    assert hw.peak_at(1) == 100.0
    assert hw.peak_at(0) == 100.0
    assert hw.bw_at("dram", 4) == 100.0
    assert hw.bw_at("dram", 2) == pytest.approx(60.0 + 40.0 / 3.0)


def test_unknown_level_names_the_level():
    with pytest.raises(ValueError, match="'l3'"):
        make_hw().bw_at("l3", 1)


def test_empty_measurements_are_rejected():
    with pytest.raises(ValueError, match="peak_gflops"):
        Hardware(peak_gflops={}, bw_gbps={})


def test_from_dict_reads_json_string_keys():
    hw = Hardware.from_dict(
        {
            "peak_gflops": {"1": 100.0, "4": 400.0},
            "bw_gbps": {"dram": {"1": 60.0, "4": 100.0}},
            "l1d_bytes": 65536,
        }
    )
    assert hw.peak_at(4) == 400.0
    assert hw.l1d_bytes == 65536
    assert hw.l2_bytes == 16777216


def test_load_hardware_reads_the_file(tmp_path: Path):
    path = tmp_path / "m2.json"
    path.write_text(
        json.dumps({"peak_gflops": {"1": 90.0}, "bw_gbps": {"dram": {"1": 60.0}}}),
        encoding="utf-8",
    )
    assert load_hardware(path).peak_at(8) == 90.0


def exp_table(**rows):
    return {"results": [], "exp": {"ns_per_element": rows}}


def test_exp_ns_reads_the_measured_rows():
    eff = MicroEfficiency.from_dict(exp_table(exp_libm=4.5, exp_neon_poly=0.75), make_hw())
    assert eff.exp_ns("libm") == 4.5
    assert eff.exp_ns("neon_poly") == 0.75
    assert eff.exp_ns("exp_neon_poly") == 0.75


def test_exp_ns_without_the_measurement_names_the_missing_key():
    eff = MicroEfficiency.from_dict({"results": []}, make_hw())
    with pytest.raises(ValueError, match=r"exp.*kf exp-throughput"):
        eff.exp_ns("libm")


def test_exp_ns_with_one_row_missing_names_that_row():
    eff = MicroEfficiency.from_dict(exp_table(exp_libm=4.5), make_hw())
    with pytest.raises(ValueError, match="exp_neon_poly"):
        eff.exp_ns("neon_poly")


def test_exp_ns_rejects_an_unknown_implementation_and_a_bad_value():
    eff = MicroEfficiency.from_dict(exp_table(exp_libm=4.5, exp_neon_poly=0.0), make_hw())
    with pytest.raises(ValueError, match="fast"):
        eff.exp_ns("fast")
    with pytest.raises(ValueError, match="positive"):
        eff.exp_ns("neon_poly")
