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


def test_calibrate_uses_the_p95_of_rolling_window_means():
    class Series:
        def __init__(self) -> None:
            # Other cores rise 1.0, 1.1, ... 2.9 over 20 one-second samples.
            self.values = iter([(100.0 + 10.0 * i, 0.0, 0) for i in range(20)])

        def sample(self) -> tuple[float, float, int]:
            return next(self.values)

    result = hwchar.calibrate(Series(), seconds=20, period_s=1.0, sleep=lambda _s: None)
    # 10-sample means run 1.45 .. 2.45 (11 of them): the p95 is the largest.
    assert result["idle_p95_10s"] == pytest.approx(2.45)
    assert result["idle_p95_1s"] == pytest.approx(2.8)
    assert result["quiet_max_other_cores"] == pytest.approx(2.70)
    assert result["blocked_above_other_cores"] == pytest.approx(3.70)
    assert result["remeasure_all_noisy"] is False


def test_calibrate_spike_is_averaged_out_by_the_window():
    class Spiky:
        def __init__(self) -> None:
            self.n = 0

        def sample(self) -> tuple[float, float, int]:
            self.n += 1
            return (300.0 if self.n % 10 == 0 else 0.0), 0.0, 0

    result = hwchar.calibrate(Spiky(), seconds=60, period_s=1.0, sleep=lambda _s: None)
    assert result["idle_p95_1s"] == 3.0
    assert result["idle_p95_10s"] == pytest.approx(0.3)
    assert result["quiet_max_other_cores"] == 1.0
    assert result["blocked_above_other_cores"] == 2.0


def test_calibrate_blocked_above_follows_quiet_max():
    class Busy:
        def sample(self) -> tuple[float, float, int]:
            return 150.0, 0.0, 0

    result = hwchar.calibrate(Busy(), seconds=12, period_s=1.0, sleep=lambda _s: None)
    assert result["quiet_max_other_cores"] == pytest.approx(1.75)
    assert result["blocked_above_other_cores"] == pytest.approx(2.75)


def test_calibrate_never_goes_below_one_core():
    class Silent:
        def sample(self) -> tuple[float, float, int]:
            return 0.0, 0.0, 0

    result = hwchar.calibrate(Silent(), seconds=3, period_s=1.0, sleep=lambda _s: None)
    assert result["idle_p95_10s"] == 0.0
    assert result["quiet_max_other_cores"] == 1.0
    assert result["blocked_above_other_cores"] == 2.0


def test_plot_creates_a_missing_parent_directory(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(hwchar, "run_tool", FakeTools())
    plot = tmp_path / "new" / "dir" / "roof.svg"
    out = tmp_path / "m2.json"
    assert (
        cli.main(["hw", "--seconds", "0.1", "--runs", "1", "--out", str(out), "--plot", str(plot)])
        == 0
    )
    assert plot.is_file()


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
        "idle_p95_1s",
        "idle_p95_10s",
    }


def test_diagnose_reports_excess_over_the_reference():
    class Source:
        def sample(self) -> tuple[float, float, int]:
            return 300.0, 100.0, 0

    rows = hwchar.diagnose(Source(), lambda: 2.5, seconds=3, sleep=lambda _s: None)
    assert len(rows) == 3
    assert rows[0] == {
        "reference_cores": 2.5,
        "total_cores": 3.0,
        "own_cores": 1.0,
        "other_cores": 2.0,
        "excess": -0.5,
    }


GEMM_TABLE = (
    '{"tool":"kf-microkernel","threads":1,"kc":256,"seconds":0.2,"repeats":3,"results":['
    '{"mr":4,"nr":4,"k_unroll":1,"pack_a":true,"pack_b":true,"gflops":20},'
    '{"mr":4,"nr":8,"k_unroll":2,"pack_a":false,"pack_b":true,"gflops":6.00862}]}\n'
)
EXP_OUTPUT = {
    "tool": "kf-microkernel",
    "mode": "exp",
    "threads": 1,
    "array_floats": 1024,
    "seconds": 0.2,
    "repeats": 5,
    "ns_per_element": {"exp_libm": 4.5, "exp_neon_poly": 0.75},
}


def test_exp_throughput_is_merged_under_its_own_key_and_the_table_keeps_its_bytes(tmp_path: Path):
    path = tmp_path / "microkernel.json"
    path.write_text(GEMM_TABLE, encoding="utf-8")
    hwchar.merge_exp_throughput(path, EXP_OUTPUT)
    merged = path.read_text(encoding="utf-8")
    # The GEMM table is untouched, byte for byte: only text is appended before the closing brace.
    assert merged.startswith(GEMM_TABLE.rstrip()[:-1])
    data = json.loads(merged)
    assert data["exp"]["ns_per_element"] == {"exp_libm": 4.5, "exp_neon_poly": 0.75}
    assert data["results"] == json.loads(GEMM_TABLE)["results"]
    assert merged.endswith("}\n")


def test_merging_again_replaces_the_exp_entry_only(tmp_path: Path):
    path = tmp_path / "microkernel.json"
    path.write_text(GEMM_TABLE, encoding="utf-8")
    hwchar.merge_exp_throughput(path, EXP_OUTPUT)
    newer = {**EXP_OUTPUT, "ns_per_element": {"exp_libm": 9.0, "exp_neon_poly": 1.5}}
    hwchar.merge_exp_throughput(path, newer)
    merged = path.read_text(encoding="utf-8")
    assert merged.count('"exp":') == 1
    assert json.loads(merged)["exp"]["ns_per_element"]["exp_libm"] == 9.0
    assert merged.startswith(GEMM_TABLE.rstrip()[:-1])


def test_merging_needs_the_gemm_table_first(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="microkernel.json"):
        hwchar.merge_exp_throughput(tmp_path / "microkernel.json", EXP_OUTPUT)


def test_merging_rejects_output_that_is_not_exp_mode(tmp_path: Path):
    path = tmp_path / "microkernel.json"
    path.write_text(GEMM_TABLE, encoding="utf-8")
    with pytest.raises(ValueError, match="exp_libm"):
        hwchar.merge_exp_throughput(path, {"tool": "kf-microkernel", "mode": "exp"})
    assert path.read_text(encoding="utf-8") == GEMM_TABLE


def test_exp_throughput_command_runs_only_the_exp_mode(tmp_path: Path):
    path = tmp_path / "microkernel.json"
    path.write_text(GEMM_TABLE, encoding="utf-8")
    calls: list[list[str]] = []

    def runner(command: list[str]) -> dict:
        calls.append(command)
        return EXP_OUTPUT

    entry = hwchar.exp_throughput_command(path, 0.3, 4, tool_dir=tmp_path, runner=runner)
    assert len(calls) == 1
    assert Path(calls[0][0]).name == "kf-microkernel"
    assert calls[0][1:] == ["--exp", "--seconds", "0.3", "--repeats", "4"]
    assert entry == EXP_OUTPUT
    assert json.loads(path.read_text(encoding="utf-8"))["exp"] == EXP_OUTPUT


def test_exp_throughput_subcommand_is_registered():
    args = cli.build_parser().parse_args(["exp-throughput", "--seconds", "0.5"])
    assert args.command == "exp-throughput" and args.seconds == 0.5 and args.repeats == 5


def test_exp_throughput_with_the_real_tool_into_a_temporary_file(tmp_path: Path):
    from kernelforge.evaluator.bench import bench_binary
    from kernelforge.model.hardware import Hardware, MicroEfficiency

    path = tmp_path / "microkernel.json"
    path.write_text(GEMM_TABLE, encoding="utf-8")
    entry = hwchar.exp_throughput_command(path, 0.01, 1, tool_dir=bench_binary().parent)
    assert entry["mode"] == "exp" and entry["threads"] == 1
    merged = path.read_text(encoding="utf-8")
    assert merged.startswith(GEMM_TABLE.rstrip()[:-1])
    hw = Hardware(peak_gflops={1: 100.0}, bw_gbps={"dram": {1: 60.0}})
    efficiency = MicroEfficiency.from_dict(json.loads(merged), hw)
    assert efficiency.exp_ns("libm") > 0.0 and efficiency.exp_ns("neon_poly") > 0.0
