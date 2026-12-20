import json
from pathlib import Path

import pytest

from kernelforge.evaluator.noise import NOISE_SCHEDULE, noise_check


def test_noise_schedule_is_the_one_in_the_protocol():
    assert NOISE_SCHEDULE["mr"] == 8 and NOISE_SCHEDULE["nr"] == 12
    assert NOISE_SCHEDULE["kc"] == 256 and NOISE_SCHEDULE["mc"] == 128
    assert NOISE_SCHEDULE["nc"] == 1024 and NOISE_SCHEDULE["outer_order"] == "jc_pc_ic"
    assert NOISE_SCHEDULE["inner_order"] == "jr_ir" and NOISE_SCHEDULE["k_unroll"] == 4
    assert NOISE_SCHEDULE["prefetch"] == "off" and NOISE_SCHEDULE["partition"] == "rows"
    assert NOISE_SCHEDULE["pack_a"] is True and NOISE_SCHEDULE["pack_b"] is True


def run(tmp_path: Path, slowdown8: float, slowdown1: float, quiet_json: bool = True):
    hardware = tmp_path / "results" / "hardware"
    hardware.mkdir(parents=True)
    quiet = hardware / "quiet.json"
    if quiet_json:
        quiet.write_text(json.dumps({"quiet_max_other_cores": 1.0, "remeasure_all_noisy": False}))
    started: list[str] = []

    def measure(threads: int, loaded: bool) -> int:
        factor = slowdown8 if threads == 8 else slowdown1
        return int(1000 * factor) if loaded else 1000

    class Busy:
        def __enter__(self):
            started.append("start")

        def __exit__(self, *exc):
            started.append("stop")

    result = noise_check(
        measure, Busy, hardware / "noise-check.json", quiet, "gemm-2048x2048x2048-none"
    )
    return result, quiet, hardware / "noise-check.json", started


def test_noise_check_writes_slowdowns_and_leaves_quiet_alone_below_two(tmp_path: Path):
    result, quiet, out, started = run(tmp_path, 1.4, 1.1)
    written = json.loads(out.read_text())
    assert [r["threads"] for r in written["results"]] == [8, 1]
    assert written["results"][0]["slowdown"] == pytest.approx(1.4)
    assert written["remeasure_all_noisy"] is False
    assert json.loads(quiet.read_text())["remeasure_all_noisy"] is False
    assert started == ["start", "stop", "start", "stop"]
    assert result == written


def test_noise_check_sets_remeasure_all_noisy_at_two(tmp_path: Path):
    _, quiet, out, _ = run(tmp_path, 1.2, 2.0)
    assert json.loads(out.read_text())["remeasure_all_noisy"] is True
    data = json.loads(quiet.read_text())
    assert data["remeasure_all_noisy"] is True and data["quiet_max_other_cores"] == 1.0


def test_noise_check_needs_calibration_first(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="calibrate"):
        run(tmp_path, 3.0, 3.0, quiet_json=False)
