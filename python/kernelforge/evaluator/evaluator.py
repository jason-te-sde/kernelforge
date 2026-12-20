"""Evaluates a schedule: look it up, else compile, gate on the machine load, time and record it."""

from __future__ import annotations

import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from kernelforge.codegen import GENERATOR_VERSIONS, generate
from kernelforge.codegen.compile import (
    CompileError,
    CompileFlags,
    KernelCache,
    compiler_id,
    flags_hash,
    kernels_hash,
    scrub_paths,
)
from kernelforge.evaluator.bench import STDERR_TAIL_CHARS, BenchCrash, BenchResult, run_bench
from kernelforge.evaluator.load import LoadSnapshot, QuietThresholds, classify
from kernelforge.evaluator.lock import MachineLock
from kernelforge.evaluator.store import (
    DirtyTreeError,
    MeasurementKey,
    MeasurementRecord,
    MeasurementStore,
)
from kernelforge.evaluator.window import current_window
from kernelforge.paths import cache_dir
from kernelforge.problems import problem_id
from kernelforge.schedule.validate import ValidatedSchedule

DEFAULT_TIMING: dict[str, Any] = {"min_repeats": 10, "min_seconds": 0.2, "max_repeats": 200}
# The load is judged over this many seconds before the timing.
LOAD_WINDOW_S = 10.0
# Kernels slower than this multiple of the best quiet time are cut short: they cannot win.
TRUNCATE_FACTOR = 2
# The seed of the inputs every search validates and times with.
INPUT_SEED = 1
TOLERANCES_FILE = Path("results") / "tolerances.json"
# Inputs to the protocol: a headline run with these uncommitted is not reproducible.
PROTOCOL_FILES = (
    "results/tolerances.json",
    "results/hardware/quiet.json",
    "results/headline/plan.json",
)


class PausedOutsideWindow(RuntimeError):
    """The machine is too busy to measure and no measurement window is open: try again in one."""


class SamplerLike(Protocol):
    def snapshot(self, window_s: float = ...) -> LoadSnapshot: ...

    def env_probe_suspended(self) -> Any: ...


@dataclass(frozen=True)
class Evaluation:
    status: Literal["ok", "incorrect", "compile_error", "crash"]
    schedule_hash: str
    median_ns: int | None
    quiet: bool | None
    record_id: str
    max_ratio: float | None
    truncated: bool


def best_quiet_ns(store: MeasurementStore, problem_id: str) -> int | None:
    """The smallest median time among the problem's effective quiet `ok` records."""
    times = [
        rec.median_ns
        for rec in store.effective_records(problem_id)
        if rec.quiet is True and rec.status == "ok" and rec.median_ns is not None
    ]
    return min(times) if times else None


def _evaluation(rec: MeasurementRecord) -> Evaluation:
    ratio = rec.verdict.get("max_ratio")
    return Evaluation(
        status=rec.status,
        schedule_hash=rec.key.schedule_hash,
        median_ns=rec.median_ns,
        quiet=rec.quiet,
        record_id=rec.record_id,
        max_ratio=None if ratio is None else float(ratio),
        truncated=bool(rec.timing and rec.timing.get("truncated")),
    )


def _git(repo: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout


def tree_state(repo_root: Path) -> tuple[str, bool]:
    """The HEAD commit and whether the tree has changes outside results/ (where measurements
    are written, so they cannot count). Without git there is no proof of a clean tree."""
    commit = _git(repo_root, "rev-parse", "HEAD")
    changes = _git(repo_root, "status", "--porcelain", "--", ".", ":(exclude)results")
    protocol = _git(repo_root, "status", "--porcelain", "--", *PROTOCOL_FILES)
    if changes is not None and protocol:
        changes += protocol
    return (
        commit.strip() if commit else "unknown",
        True if changes is None else bool(changes.strip()),
    )


def require_clean_tree(repo_root: Path) -> None:
    """Raises DirtyTreeError unless the tree is provably clean (see `tree_state`)."""
    commit, dirty = tree_state(repo_root)
    if not dirty:
        return
    if commit == "unknown":
        raise DirtyTreeError("no git repository: a clean tree cannot be shown")
    raise DirtyTreeError("a headline measurement needs a clean working tree: commit first")


class Evaluator:
    """`evaluate` is the only way kernels get timed.

    `sleep` and `timing` exist for tests and for headline runs. The seed fixes the inputs, so the
    reference of a problem is computed once and cached.
    """

    def __init__(
        self,
        store: MeasurementStore,
        sampler: SamplerLike,
        cache: KernelCache,
        flags: CompileFlags,
        bench_exe: Path,
        repo_root: Path,
        *,
        quiet_gate: bool = True,
        thresholds: QuietThresholds,
        blocked_poll_s: float = 30.0,
        timing: dict[str, Any] | None = None,
        seed: int = INPUT_SEED,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.store = store
        self.sampler = sampler
        self.cache = cache
        self.flags = flags
        self.bench_exe = Path(bench_exe)
        self.repo_root = Path(repo_root)
        self.quiet_gate = quiet_gate
        self.thresholds = thresholds
        self.blocked_poll_s = blocked_poll_s
        self.timing = dict(timing if timing is not None else DEFAULT_TIMING)
        self.seed = seed
        self._sleep = sleep
        self._compiler_id = compiler_id(flags.cxx)
        self._flags_hash = flags_hash(flags)

    def _key(self, vs: ValidatedSchedule, source: str) -> MeasurementKey:
        return MeasurementKey(
            problem_id=problem_id(vs.problem),
            schedule_hash=vs.hash,
            generator_version=GENERATOR_VERSIONS[vs.schedule.kind],
            kernels_hash=kernels_hash(source, self.cache.include_root),
            compiler_id=self._compiler_id,
            flags_hash=self._flags_hash,
        )

    def key_of(self, vs: ValidatedSchedule) -> MeasurementKey:
        return self._key(vs, generate(vs))

    def evaluate(
        self,
        vs: ValidatedSchedule,
        *,
        truncate: bool = True,
        headline: bool = False,
        force_remeasure: bool = False,
    ) -> Evaluation:
        """The measurement of `vs`: the stored one when there is one, else a new one.

        With `headline`, a stored noisy record is not good enough and the load must be quiet, not
        merely not blocked. Raises PausedOutsideWindow when the load is blocked and no window is
        open.
        """
        if headline:
            require_clean_tree(self.repo_root)
        source = generate(vs)
        key = self._key(vs, source)
        if not force_remeasure:
            hit = self.store.lookup(key)
            if hit is not None and not (headline and hit.quiet is False):
                return _evaluation(hit)
        pid = key.problem_id
        with MachineLock():
            # Another process may have measured this key while we waited for the lock.
            self.store.refresh(pid)
            if not force_remeasure:
                hit = self.store.lookup(key)
                if hit is not None and not (headline and hit.quiet is False):
                    return _evaluation(hit)
            with self.sampler.env_probe_suspended():
                try:
                    lib = self.cache.build(source, self.flags)
                except CompileError as error:
                    return self._record(
                        vs,
                        key,
                        headline,
                        "compile_error",
                        {"stderr_tail": self._scrubbed(str(error))[-STDERR_TAIL_CHARS:]},
                        None,
                        None,
                        0,
                        self.sampler.snapshot(LOAD_WINDOW_S),
                        timed=False,
                    )
            snapshot = self._wait_for_load(headline)
            timing = dict(self.timing)
            self.store.refresh(pid)  # the truncation threshold uses what others measured meanwhile
            best = best_quiet_ns(self.store, pid)
            if truncate and best is not None:
                timing["truncate_above_ns"] = TRUNCATE_FACTOR * best
            with self.sampler.env_probe_suspended():
                outcome = run_bench(
                    self.bench_exe,
                    lib,
                    vs.problem,
                    seed=self.seed,
                    mode="validate-time",
                    timing=timing,
                    workers=vs.schedule.threads,
                    reference_cache=cache_dir() / "reference",
                    tolerances=self.repo_root / TOLERANCES_FILE,
                )
            if isinstance(outcome, BenchCrash):
                return self._record(
                    vs,
                    key,
                    headline,
                    "crash",
                    {
                        "signal_or_code": outcome.signal_or_code,
                        "stderr_tail": self._scrubbed(outcome.stderr_tail),
                    },
                    None,
                    None,
                    0,
                    snapshot,
                )
            assert isinstance(outcome, BenchResult)
            return self._record(
                vs,
                key,
                headline,
                "ok" if outcome.status == "ok" else "incorrect",
                self._scrubbed_json(outcome.verdict),
                outcome.timing,
                outcome.gflops,
                outcome.workspace_bytes,
                snapshot,
            )

    def _wait_for_load(self, headline: bool) -> LoadSnapshot:
        """The load snapshot to measure under, taken right before timing.

        Blocked loads wait, polling, while a window is open; outside one they raise. The wait
        deliberately holds the machine lock: a busy machine should not compile either.
        """
        while True:
            snapshot = self.sampler.snapshot(LOAD_WINDOW_S)
            if not self.quiet_gate:
                return snapshot
            band = classify(snapshot, self.thresholds)
            if headline and band == "noisy":
                band = "blocked"
            if band != "blocked":
                return snapshot
            if current_window() is None:
                raise PausedOutsideWindow(
                    f"the machine is busy ({snapshot.other_cpu_cores:.2f} other cores, "
                    f"swap growth {snapshot.swap_growth_bytes} bytes) and no measurement window "
                    "is open: run `kf window open`"
                )
            self._sleep(self.blocked_poll_s)

    def quiet_snapshot(self) -> LoadSnapshot:
        """The load to measure a headline figure under: waits, inside a window, for quiet."""
        return self._wait_for_load(headline=True)

    def _tree_state(self) -> tuple[str, bool]:
        return tree_state(self.repo_root)

    def _scrubbed(self, text: str) -> str:
        return scrub_paths(text, repo=self.repo_root, home=Path.home())

    def _scrubbed_json(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: self._scrubbed_json(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._scrubbed_json(v) for v in value]
        return self._scrubbed(value) if isinstance(value, str) else value

    def _record(
        self,
        vs: ValidatedSchedule,
        key: MeasurementKey,
        headline: bool,
        status: Literal["ok", "incorrect", "compile_error", "crash"],
        verdict: dict[str, Any],
        timing: dict[str, Any] | None,
        gflops: float | None,
        workspace_bytes: int,
        snapshot: LoadSnapshot,
        timed: bool = True,
    ) -> Evaluation:
        # An outcome that was never timed (a compile error) has no quiet mark.
        quiet = (
            classify(snapshot, self.thresholds) == "quiet" if self.quiet_gate and timed else None
        )
        commit, dirty = self._tree_state()
        window = current_window()
        rec = MeasurementRecord(
            record_id=uuid.uuid4().hex,
            key=key,
            schedule=vs.schedule.model_dump(),
            status=status,
            verdict=verdict,
            timing=timing,
            gflops=gflops,
            workspace_bytes=workspace_bytes,
            load=snapshot,
            quiet=quiet,
            window_id=window.id if window else None,
            headline=headline,
            repo_commit=commit,
            tree_dirty=dirty,
            measured_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        self.store.append(rec)
        return _evaluation(rec)
