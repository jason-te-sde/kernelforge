import json
from pathlib import Path

import pytest

from kernelforge import cli, paths
from kernelforge.evaluator.heat import heat_check


class FakeMachine:
    """A clock that every timing moves on by `step` seconds; sleeping moves it on too.

    A timing returns samples that grow by `per_s` of the base for every second of continuous load
    since the start, and fall back to the base after a rest: a machine that heats under load.
    """

    def __init__(self, base: int = 1000, step: float = 10.0, per_s: float = 0.001):
        self.now = 500.0
        self.base = base
        self.step = step
        self.per_s = per_s
        self.loaded_since = self.now
        self.slept: list[float] = []
        self.thermal_reads = 0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
        self.loaded_since = self.now

    def measure(self) -> list[int]:
        level = int(self.base * (1 + self.per_s * (self.now - self.loaded_since)))
        self.now += self.step
        return [level - 5, level, level + 5]

    def thermal(self) -> str:
        self.thermal_reads += 1
        return "nominal"


def run(tmp_path: Path, **kwargs):
    machine = FakeMachine()
    out = tmp_path / "results" / "hardware" / "heat-check.json"
    record = heat_check(
        machine.measure,
        machine.clock,
        machine.sleep,
        machine.thermal,
        out,
        {"problem": "gemm-2048x2048x2048-none", "entry": "gemm-e0ac2b47be16"},
        **{"hot_s": 120.0, "rest_s": 300.0, "rested_runs": 3, "tail_s": 60.0, **kwargs},
    )
    return machine, out, record


def test_times_continuously_for_the_hot_phase_then_rests_once(tmp_path: Path):
    machine, _, record = run(tmp_path)
    assert len(record["hot"]) == 12  # 10 s per timing, 120 s of load
    assert [row["t_s"] for row in record["hot"]][:3] == [10.0, 20.0, 30.0]
    assert machine.slept == [300.0]
    assert len(record["rested"]) == 3
    assert record["rested"][0]["t_s"] == 430.0


def test_rows_hold_the_summary_of_each_timing(tmp_path: Path):
    _, _, record = run(tmp_path)
    first = record["hot"][0]
    assert first["median_ns"] == 1000 and first["min_ns"] == 995 and first["repeats"] == 3
    assert "samples_ns" not in first


def test_summary_compares_the_last_minute_and_the_rested_timings_with_the_first(tmp_path: Path):
    _, _, record = run(tmp_path)
    summary = record["summary"]
    # The timings that end in the last 60 s start at 50 s ... 110 s of load: 1050 ... 1110.
    assert summary["first_median_ns"] == 1000
    assert summary["hot_tail_median_ns"] == 1080
    assert summary["hot_tail_timings"] == 7
    assert summary["hot_slowdown"] == pytest.approx(1.08)
    # After the rest the timings start cold again: 1000, 1010, 1020.
    assert summary["rested_median_ns"] == 1010
    assert summary["rested_slowdown"] == pytest.approx(1.01)


def test_reads_the_thermal_state_at_the_start_after_the_load_and_at_the_end(tmp_path: Path):
    machine, _, record = run(tmp_path)
    assert machine.thermal_reads == 3
    assert record["thermal"] == {"start": "nominal", "after_hot": "nominal", "end": "nominal"}


def test_writes_the_record_with_its_settings_and_metadata(tmp_path: Path):
    _, out, record = run(tmp_path)
    written = json.loads(out.read_text())
    assert written == record
    assert written["problem"] == "gemm-2048x2048x2048-none"
    assert written["entry"] == "gemm-e0ac2b47be16"
    assert written["settings"] == {
        "hot_s": 120.0,
        "rest_s": 300.0,
        "rested_runs": 3,
        "tail_s": 60.0,
    }


@pytest.mark.parametrize(
    "bad",
    [{"hot_s": 0.0}, {"rest_s": -1.0}, {"rested_runs": 0}, {"tail_s": 0.0}, {"tail_s": 121.0}],
)
def test_refuses_settings_that_cannot_give_a_comparison(tmp_path: Path, bad: dict):
    with pytest.raises(ValueError):
        run(tmp_path, **bad)
    assert not (tmp_path / "results").exists()


def test_the_command_defaults_to_four_hot_minutes_then_five_rested_minutes():
    args = cli.build_parser().parse_args(["heat-check"])
    assert args.problem == "gemm"
    assert args.hot_seconds == 240.0 and args.rest_seconds == 300.0 and args.rested_runs == 5
    assert args.out is None


def test_the_command_needs_the_headline_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    with pytest.raises(SystemExit, match="no headline plan"):
        cli.main(["heat-check"])


def test_the_command_times_the_planned_best_of_the_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    plan = tmp_path / "results" / "headline" / "plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text(json.dumps({"entries": [], "skipped": {}}))
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    with pytest.raises(SystemExit, match="no best entry for gemm"):
        cli.main(["heat-check"])
