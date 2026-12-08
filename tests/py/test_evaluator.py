import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

from conftest import GOOD_RAW
from kernelforge.codegen.compile import CompileError, KernelCache, default_flags
from kernelforge.evaluator import evaluator as evaluator_module
from kernelforge.evaluator.bench import BenchCrash, BenchResult
from kernelforge.evaluator.evaluator import (
    Evaluator,
    PausedOutsideWindow,
    best_quiet_ns,
)
from kernelforge.evaluator.load import LoadSnapshot, QuietThresholds
from kernelforge.evaluator.lock import MachineLock
from kernelforge.evaluator.store import DirtyTreeError, MeasurementStore
from kernelforge.evaluator.window import open_window
from kernelforge.paths import repo_root
from kernelforge.problems import GemmProblem, problem_id
from kernelforge.schedule.validate import validate_schedule

PROBLEM = GemmProblem(64, 64, 64, "none")
PID = problem_id(PROBLEM)


def snap(other: float) -> LoadSnapshot:
    return LoadSnapshot(other, 0.0, 0, "normal", True, False, "nominal")


class FakeSampler:
    """Returns the given other-core loads in turn (the last one repeats) and logs the probe."""

    def __init__(self, loads: list[float]) -> None:
        self.loads = loads
        self.snapshots = 0
        self.log: list[str] = []

    def snapshot(self, window_s: float = 10.0) -> LoadSnapshot:
        value = self.loads[min(self.snapshots, len(self.loads) - 1)]
        self.snapshots += 1
        self.log.append("snapshot")
        return snap(value)

    @contextmanager
    def env_probe_suspended(self):
        self.log.append("suspend")
        try:
            yield
        finally:
            self.log.append("resume")


class FakeCache:
    def __init__(self, tmp_path: Path, error: Exception | None = None) -> None:
        self.include_root = repo_root() / "include"
        self.lib = tmp_path / "kernel.so"
        self.error = error
        self.builds = 0

    def build(self, source, flags) -> Path:
        self.builds += 1
        if self.error is not None:
            raise self.error
        return self.lib


def ok_result(median: int = 1000, workers: int = 2) -> BenchResult:
    return BenchResult(
        status="ok",
        verdict={"ok": True, "max_ratio": 0.25},
        timing={"median_ns": median, "p25_ns": median, "repeats": 5, "truncated": False},
        gflops=12.5,
        workspace_bytes=64,
        counters=None,
        kernel_info={"generator_version": "1"},
        threads=workers,
        workers=workers,
    )


class FakeBench:
    def __init__(self, *outcomes) -> None:
        self.outcomes = list(outcomes) or [ok_result()]
        self.calls: list[dict] = []

    def __call__(self, exe, lib, problem, **kwargs):
        self.calls.append(kwargs)
        index = min(len(self.calls) - 1, len(self.outcomes) - 1)
        return self.outcomes[index]


@pytest.fixture(autouse=True)
def isolated_cache_dir(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("KF_CACHE_DIR", str(tmp_path / "kf-cache"))
    monkeypatch.delenv("KF_WINDOW_NOTE_DIR", raising=False)


@pytest.fixture
def vs():
    return validate_schedule(GOOD_RAW, PROBLEM)


def clean_repo(path: Path) -> Path:
    path.mkdir()
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    (path / "f.txt").write_text("x")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], check=True)
    return path


def make(
    tmp_path, monkeypatch, bench, loads=(0.1,), *, cache=None, gate=True, poll=30.0, repo=None
):
    monkeypatch.setattr(evaluator_module, "run_bench", bench)
    sampler = FakeSampler(list(loads))
    sleeps: list[float] = []
    ev = Evaluator(
        MeasurementStore(tmp_path / "root"),
        sampler,
        cache or FakeCache(tmp_path),
        default_flags(repo_root()),
        Path("kf-bench"),
        repo or repo_root(),
        quiet_gate=gate,
        thresholds=QuietThresholds(),
        blocked_poll_s=poll,
        sleep=sleeps.append,
    )
    return ev, sampler, sleeps


def lock_is_free() -> bool:
    lock = MachineLock()
    got = lock.acquire(blocking=False)
    if got:
        lock.release()
    return got


def test_evaluator_cache_hit_skips_bench(tmp_path, monkeypatch, vs):
    bench = FakeBench()
    cache = FakeCache(tmp_path)
    ev, _, _ = make(tmp_path, monkeypatch, bench, cache=cache)
    first = ev.evaluate(vs)
    second = ev.evaluate(vs)
    assert len(bench.calls) == 1 and cache.builds == 1
    assert first.status == "ok" and first.median_ns == 1000 and first.quiet is True
    assert second == first
    assert first.max_ratio == 0.25 and first.truncated is False
    ev.evaluate(vs, force_remeasure=True)
    assert len(bench.calls) == 2


def test_evaluator_passes_workers_and_timing_options(tmp_path, monkeypatch, vs):
    bench = FakeBench()
    ev, _, _ = make(tmp_path, monkeypatch, bench)
    ev.evaluate(vs)
    call = bench.calls[0]
    assert call["workers"] == vs.schedule.threads
    assert call["mode"] == "validate-time"
    assert "truncate_above_ns" not in call["timing"]


def test_evaluator_truncates_at_twice_the_best_quiet(tmp_path, monkeypatch, vs):
    other = validate_schedule({**GOOD_RAW, "threads": 4}, PROBLEM)
    third = validate_schedule({**GOOD_RAW, "threads": 1}, PROBLEM)
    bench = FakeBench(ok_result(500), ok_result(900), ok_result(900))
    ev, _, _ = make(tmp_path, monkeypatch, bench)
    ev.evaluate(other)
    assert best_quiet_ns(ev.store, PID) == 500
    ev.evaluate(vs)
    assert bench.calls[1]["timing"]["truncate_above_ns"] == 1000
    ev.evaluate(third, truncate=False)
    assert "truncate_above_ns" not in bench.calls[2]["timing"]


def test_best_quiet_ignores_noisy_and_failed(tmp_path, monkeypatch, vs):
    bench = FakeBench(ok_result(100))
    ev, _, _ = make(tmp_path, monkeypatch, bench, loads=(1.5,))
    ev.evaluate(vs)
    assert best_quiet_ns(ev.store, PID) is None


def test_evaluator_records_crash_and_releases_lock(tmp_path, monkeypatch, vs):
    bench = FakeBench(BenchCrash(-11, "segfault in kernel"))
    ev, sampler, _ = make(tmp_path, monkeypatch, bench)
    result = ev.evaluate(vs)
    assert result.status == "crash" and result.median_ns is None
    assert lock_is_free()
    stored = ev.store.lookup(ev.key_of(vs))
    assert stored is not None and stored.status == "crash"
    assert stored.verdict["signal_or_code"] == -11


def test_evaluator_records_compile_error(tmp_path, monkeypatch, vs):
    bench = FakeBench()
    cache = FakeCache(tmp_path, error=CompileError("error: <repo>/x.cc: no"))
    ev, _, _ = make(tmp_path, monkeypatch, bench, cache=cache)
    result = ev.evaluate(vs)
    assert result.status == "compile_error"
    assert bench.calls == []
    stored = ev.store.lookup(ev.key_of(vs))
    assert stored is not None and "no" in stored.verdict["stderr_tail"]
    assert lock_is_free()


def test_evaluator_records_incorrect(tmp_path, monkeypatch, vs):
    bad = BenchResult("incorrect", {"ok": False, "max_ratio": 3.0}, None, None, 0, None, {}, 2, 2)
    ev, _, _ = make(tmp_path, monkeypatch, FakeBench(bad))
    result = ev.evaluate(vs)
    assert result.status == "incorrect" and result.median_ns is None and result.max_ratio == 3.0


def test_evaluator_blocked_outside_window_raises(tmp_path, monkeypatch, vs):
    bench = FakeBench()
    ev, _, sleeps = make(tmp_path, monkeypatch, bench, loads=(5.0,))
    with pytest.raises(PausedOutsideWindow):
        ev.evaluate(vs)
    assert bench.calls == [] and sleeps == []
    assert lock_is_free()


def test_evaluator_blocked_inside_window_waits_then_runs(tmp_path, monkeypatch, vs):
    open_window(1.0)
    bench = FakeBench()
    ev, sampler, sleeps = make(tmp_path, monkeypatch, bench, loads=(5.0, 5.0, 0.1), poll=7.0)
    result = ev.evaluate(vs)
    assert sleeps == [7.0, 7.0]
    assert sampler.snapshots == 3 and len(bench.calls) == 1
    assert result.quiet is True
    stored = ev.store.lookup(ev.key_of(vs))
    assert stored is not None and stored.window_id is not None


def test_evaluator_headline_treats_noisy_as_blocked(tmp_path, monkeypatch, vs):
    open_window(1.0)
    repo = clean_repo(tmp_path / "repo")
    ev, _, sleeps = make(tmp_path, monkeypatch, FakeBench(), loads=(1.5, 0.1), poll=3.0, repo=repo)
    result = ev.evaluate(vs, headline=True)
    assert sleeps == [3.0] and result.quiet is True
    stored = ev.store.lookup(ev.key_of(vs))
    assert stored is not None and stored.headline is True


def test_evaluator_noisy_non_headline_is_recorded_not_quiet(tmp_path, monkeypatch, vs):
    ev, _, sleeps = make(tmp_path, monkeypatch, FakeBench(), loads=(1.5,))
    result = ev.evaluate(vs)
    assert result.quiet is False and sleeps == []


def test_evaluator_without_the_gate_records_quiet_none(tmp_path, monkeypatch, vs):
    ev, _, sleeps = make(tmp_path, monkeypatch, FakeBench(), loads=(9.0,), gate=False)
    result = ev.evaluate(vs)
    assert result.quiet is None and sleeps == []


def test_evaluator_suspends_the_env_probe_around_compile_and_bench(tmp_path, monkeypatch, vs):
    ev, sampler, _ = make(tmp_path, monkeypatch, FakeBench())
    ev.evaluate(vs)
    # the snapshot used for the record is taken right before timing, inside the suspension
    assert sampler.log == ["suspend", "resume", "snapshot", "suspend", "resume"]


def test_evaluator_real_run_on_a_tiny_problem(tmp_path, monkeypatch, vs, bench_exe):
    monkeypatch.setenv("KF_CACHE_DIR", str(tmp_path / "kf-cache"))
    sampler = FakeSampler([0.0])
    ev = Evaluator(
        MeasurementStore(tmp_path / "root"),
        sampler,
        KernelCache(tmp_path / "kernels"),
        default_flags(repo_root()),
        bench_exe,
        repo_root(),
        quiet_gate=False,
        thresholds=QuietThresholds(),
        timing={"min_repeats": 3, "min_seconds": 0.01, "max_repeats": 10},
    )
    result = ev.evaluate(vs)
    assert result.status == "ok" and result.median_ns and result.median_ns > 0
    assert result.quiet is None
    assert ev.evaluate(vs) == result


def test_evaluator_headline_refuses_a_dirty_tree_before_measuring(tmp_path, monkeypatch, vs):
    repo = clean_repo(tmp_path / "repo")
    (repo / "f.txt").write_text("changed")
    bench = FakeBench()
    cache = FakeCache(tmp_path)
    ev, _, _ = make(tmp_path, monkeypatch, bench, cache=cache, repo=repo)
    with pytest.raises(DirtyTreeError):
        ev.evaluate(vs, headline=True)
    assert cache.builds == 0 and bench.calls == []
    # a dirty tree is fine for a search trial, and results/ never counts against the tree
    (repo / "results").mkdir()
    (repo / "results" / "x.jsonl").write_text("{}")
    (repo / "f.txt").write_text("x")
    assert ev.evaluate(vs, headline=True).status == "ok"
