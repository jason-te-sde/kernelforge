import json
from pathlib import Path

import pytest

from kernelforge import cli
from kernelforge.evaluator import hwchar
from kernelforge.evaluator.machine import load_hardware


class FakeTools:
    """Stands in for kf-peak and kf-stream, and records how they were called."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, command: list[str]) -> dict:
        self.calls.append(command)
        tool = Path(command[0]).name
        args = dict(zip(command[1::2], command[2::2], strict=True))
        threads = int(args["--threads"])
        if tool == "kf-peak":
            return {"tool": tool, "gflops": 80.0 * threads}
        kind = args["--kernel"]
        scale = {"65536": 4.0, "4194304": 2.0, "268435456": 1.0}[args["--bytes-per-array"]]
        return {"tool": tool, "gbps": scale * 10.0 * threads * (1.0 if kind == "read" else 0.5)}


def test_characterise_covers_every_cell_with_the_median_of_runs(tmp_path: Path):
    tools = FakeTools()
    values = iter([10.0, 30.0, 20.0] + [5.0] * 100)

    def runner(command: list[str]) -> dict:
        out = tools(command)
        if Path(command[0]).name == "kf-peak" and command[2] == "1":
            out["gflops"] = next(values)
        return out

    result = hwchar.characterise(tmp_path, seconds=0.1, runs=3, runner=runner)
    assert result["peak_gflops"]["1"] == 20.0
    assert set(result["peak_gflops"]) == {"1", "4", "8"}
    assert set(result["bw_gbps"]) == {"l1", "l2", "dram"}
    assert set(result["triad_gbps"]) == {"l1", "l2", "dram"}
    assert result["bw_gbps"]["l1"]["4"] == 160.0
    assert result["triad_gbps"]["dram"]["8"] == 40.0
    # 3 peak cells + 9 read cells + 9 triad cells, 3 runs each.
    assert len(tools.calls) == 21 * 3
    sizes = {c[c.index("--bytes-per-array") + 1] for c in tools.calls if "--kernel" in c}
    assert sizes == {"65536", "4194304", "268435456"}


def test_calibrate_is_max_of_floor_and_p95_plus_margin():
    class Idle:
        def __init__(self) -> None:
            self.values = iter([(100.0 + 10.0 * i, 100.0, 0) for i in range(20)])

        def sample(self) -> tuple[float, float, int]:
            return next(self.values)

    result = hwchar.calibrate(Idle(), seconds=20, period_s=1.0, sleep=lambda _s: None)
    assert result["blocked_above_other_cores"] == 2.0
    assert result["remeasure_all_noisy"] is False
    assert result["idle_p95"] == pytest.approx(1.8)
    assert result["quiet_max_other_cores"] == pytest.approx(2.05)


def test_calibrate_never_goes_below_one_core():
    class Silent:
        def sample(self) -> tuple[float, float, int]:
            return 0.0, 0.0, 0

    result = hwchar.calibrate(Silent(), seconds=3, period_s=1.0, sleep=lambda _s: None)
    assert result["idle_p95"] == 0.0
    assert result["quiet_max_other_cores"] == 1.0


def test_kf_hw_writes_a_result_that_load_hardware_reads(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(hwchar, "run_tool", FakeTools())
    out = tmp_path / "m2.json"
    code = cli.main(["hw", "--seconds", "0.1", "--runs", "1", "--out", str(out)])
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert {"machine", "load", "peak_gflops", "bw_gbps", "triad_gbps", "load_class"} <= set(data)
    assert "/Users/" not in out.read_text(encoding="utf-8")
    assert load_hardware(out).peak_at(4) == 320.0


def test_kf_load_calibrate_writes_the_four_keys(monkeypatch, tmp_path: Path):
    class Silent:
        def sample(self) -> tuple[float, float, int]:
            return 0.0, 0.0, 0

    monkeypatch.setattr(hwchar, "default_cpu_source", Silent)
    monkeypatch.setattr(hwchar, "sleep", lambda _s: None)
    out = tmp_path / "quiet.json"
    assert cli.main(["load", "calibrate", "--seconds", "3", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data) == {
        "quiet_max_other_cores",
        "blocked_above_other_cores",
        "remeasure_all_noisy",
        "idle_p95",
    }
