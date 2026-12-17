"""The headline run: the final numbers, measured quietly and interleaved inside a window.

A window re-measures the best-known kernels, the top five of every method, the fusion pairs and
the supplementary problems in three rounds of a fixed order (rule R14), times the PyTorch
baselines on one and eight threads, and checks that every best kernel gives bit-identical outputs
on three runs. The result is `results/headline/window-<i>.json`. It needs an open measurement
window and a clean tree, and it reads only quiet figures: a kernel that cannot be measured quietly
waits for the load to drop, inside the window.

The list comes from `results/headline/plan.json`, made once from the search records and committed
before the first window. A window writes its records into the store the list is ranked from, so a
list ranked again after a window would set re-measured kernels against single search values and
change from window to window; the plan keeps all three windows on the same kernels.
"""

from __future__ import annotations

import json
import statistics
import tempfile
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kernelforge import paths
from kernelforge.codegen import generate
from kernelforge.codegen.compile import compiler_id, stored_flags
from kernelforge.evaluator.bench import BenchCrash, BenchResult, run_bench
from kernelforge.evaluator.evaluator import TOLERANCES_FILE, tree_state
from kernelforge.evaluator.load import classify
from kernelforge.evaluator.lock import MachineLock
from kernelforge.evaluator.machine import machine_record
from kernelforge.evaluator.store import DirtyTreeError, MeasurementStore
from kernelforge.evaluator.window import current_window
from kernelforge.problems import PRIMARY, SUPPLEMENTARY, Problem, problem_id
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.best import Entry, all_problems, plan_entries
from kernelforge.stats import summarize_samples

HEADLINE_TIMING = {"min_repeats": 30, "min_seconds": 0.5, "max_repeats": 200}
ROUNDS = 3
WINDOWS = (1, 2, 3)
BASELINE_THREADS = (1, 8)
DETERMINISM_RUNS = 3
RESULT_DIR = Path("results") / "headline"
PLAN_FILE = RESULT_DIR / "plan.json"
# The entries whose outputs are checked for bit-identity: every best kernel.
BEST_ROLES = {"best", "fused_best", "unfused_best", "parent_best"}
COUNTERS_NOTE = (
    "not collected: the counter probe was not run "
    "(docs/design/0007-hardware-counters.md, Probe outcome)"
)


class WindowRequired(RuntimeError):
    """A headline run outside a measurement window."""


class HeadlineFailure(AssertionError):
    """A kernel of the list did not give a good measurement: a bug, not noise."""


class DeterminismError(AssertionError):
    """A best kernel's outputs differ between runs of the same schedule."""


def reproducibility(windows: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Per kernel, the within-window cv of each window and the between-window spread.

    The spread is `(max - min) / median` of the kernel's window medians. A non-quiet entry is
    ignored. A kernel seen in one window has no spread (`None`).
    """
    seen: dict[str, dict[str, list[Any]]] = {}
    for window in windows:
        data = json.loads(Path(window).read_text(encoding="utf-8"))
        for entry in data["entries"]:
            if not entry.get("quiet") or entry.get("median_ns") is None:
                continue
            slot = seen.setdefault(entry["id"], {"medians": [], "cvs": []})
            slot["medians"].append(int(entry["median_ns"]))
            slot["cvs"].append(float(entry["cv"]))
    result: dict[str, dict[str, Any]] = {}
    for kernel, slot in seen.items():
        medians = slot["medians"]
        spread = (
            (max(medians) - min(medians)) / statistics.median(medians) if len(medians) > 1 else None
        )
        result[kernel] = {
            "windows": len(medians),
            "medians_ns": medians,
            "within_window_cv": slot["cvs"],
            "between_window_spread": spread,
        }
    return result


def outputs_identical(directories: Sequence[Path]) -> bool:
    """True when every directory holds the same file names with the same bytes."""
    first = Path(directories[0])
    names = sorted(p.name for p in first.iterdir())
    for other in directories[1:]:
        if sorted(p.name for p in Path(other).iterdir()) != names:
            return False
        if any((first / n).read_bytes() != (Path(other) / n).read_bytes() for n in names):
            return False
    return True


def check_determinism(evaluator: Any, entry: Entry, runs: int = DETERMINISM_RUNS) -> dict[str, Any]:
    """Validates the kernel `runs` times and compares the dumped outputs byte by byte."""
    vs = validate_schedule(entry.raw, entry.problem)
    with MachineLock():
        lib = evaluator.cache.build(generate(vs), evaluator.flags)
        with tempfile.TemporaryDirectory(prefix="kf-determinism-") as scratch:
            dumps = []
            for index in range(runs):
                dump = Path(scratch) / f"run{index}"
                dump.mkdir()
                outcome = run_bench(
                    evaluator.bench_exe,
                    lib,
                    entry.problem,
                    seed=evaluator.seed,
                    mode="validate",
                    timing={},
                    workers=vs.schedule.threads,
                    reference_cache=paths.cache_dir() / "reference",
                    tolerances=evaluator.repo_root / TOLERANCES_FILE,
                    dump_outputs=dump,
                )
                if isinstance(outcome, BenchCrash) or outcome.status != "ok":
                    detail = (
                        outcome.stderr_tail
                        if isinstance(outcome, BenchCrash)
                        else str(outcome.verdict)
                    )
                    raise HeadlineFailure(f"{entry.id}: validation failed in run {index}: {detail}")
                dumps.append(dump)
            assert isinstance(outcome, BenchResult)
            if not outputs_identical(dumps):
                raise DeterminismError(
                    f"{entry.id}: the outputs of {runs} runs of one schedule differ; "
                    "the schedule space has no split-K, so this is a bug"
                )
            files = len(list(dumps[0].iterdir()))
    return {"id": entry.id, "runs": runs, "identical": True, "files": files}


def write_plan(root: Path | None = None, store: MeasurementStore | None = None) -> Path:
    """Fixes the list every headline window times, ranked from the search records, and writes it
    to `results/headline/plan.json`. Run it once, before the first window, and commit the file.

    Refuses when the plan exists (it is never remade) and when the store already holds a headline
    record, whose value would enter the ranking.
    """
    root = Path(root) if root is not None else paths.repo_root()
    out = root / PLAN_FILE
    if out.exists():
        raise ValueError(f"{PLAN_FILE} already exists: the headline plan is never remade")
    store = store if store is not None else MeasurementStore(root)
    for problem in all_problems().values():
        pid = problem_id(problem)
        if any(rec.headline for rec in store.effective_records(pid)):
            raise ValueError(
                f"{pid} already has a headline record: the plan is made from the search records, "
                "before the first headline window"
            )
    entries, skipped = plan_entries(store, root)
    if not entries:
        raise ValueError("nothing to measure: no problem has search results yet")
    record = {
        "repo_commit": tree_state(root)[0],
        "written_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "entries": [
            {
                "id": e.id,
                "problem_key": e.problem_key,
                "kind": e.kind,
                "schedule_hash": e.schedule_hash,
                "roles": list(e.roles),
                "schedule": e.raw,
            }
            for e in entries
        ],
        "skipped": skipped,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def load_plan(root: Path) -> tuple[list[Entry], dict[str, str]]:
    """The planned list and the problems it leaves out. Each schedule must still hash to the
    planned hash."""
    path = Path(root) / PLAN_FILE
    if not path.is_file():
        raise ValueError(
            f"no headline plan at {PLAN_FILE}: run `kf headline --plan` and commit it before "
            "the first window"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = []
    for item in data["entries"]:
        entry = Entry(
            item["id"],
            item["problem_key"],
            item["kind"],
            item["schedule_hash"],
            dict(item["schedule"]),
            tuple(item["roles"]),
        )
        actual = validate_schedule(entry.raw, entry.problem).hash
        if actual != entry.schedule_hash:
            raise ValueError(
                f"{entry.id}: the planned schedule does not hash to {entry.schedule_hash} "
                f"(it hashes to {actual})"
            )
        entries.append(entry)
    return entries, dict(data["skipped"])


def _entry_record(entry: Entry, rounds: list[dict[str, Any]]) -> dict[str, Any]:
    """The pooled figures of an entry over the samples of its quiet rounds."""
    quiet_rounds = [r for r in rounds if r["quiet"]]
    record: dict[str, Any] = {
        "id": entry.id,
        "problem_key": entry.problem_key,
        "problem_id": problem_id(entry.problem),
        "kind": entry.kind,
        "schedule_hash": entry.schedule_hash,
        "roles": list(entry.roles),
        "schedule": entry.raw,
        "quiet": len(quiet_rounds) == len(rounds),
        "rounds": rounds,
    }
    if not quiet_rounds:
        record.update(median_ns=None, gflops=None, workspace_bytes=rounds[0]["workspace_bytes"])
        return record
    samples = [s for r in quiet_rounds for s in r["samples_ns"]]
    figures = summarize_samples(samples)
    flops = next((r["flops"] for r in quiet_rounds if r["flops"] is not None), None)
    record.update(
        {k: v for k, v in figures.items() if k != "samples_ns"},
        gflops=None if flops is None else flops / figures["median_ns"],
        workspace_bytes=quiet_rounds[0]["workspace_bytes"],
    )
    return record


def _measure_round(
    evaluator: Any, store: MeasurementStore, entry: Entry, index: int
) -> dict[str, Any]:
    vs = validate_schedule(entry.raw, entry.problem)
    result = evaluator.evaluate(vs, truncate=False, headline=True, force_remeasure=True)
    if result.status != "ok":
        raise HeadlineFailure(
            f"{entry.id}: round {index} gave status {result.status!r}: a kernel that validated "
            "in the search must still validate"
        )
    rec = store.by_record_id(problem_id(entry.problem), result.record_id)
    if rec is None or rec.timing is None:
        raise HeadlineFailure(f"{entry.id}: record {result.record_id} is not in the store")
    samples = rec.timing.get("samples_ns") or [rec.median_ns]
    return {
        "round": index,
        "record_id": rec.record_id,
        "median_ns": rec.median_ns,
        "cv": rec.timing.get("cv"),
        "samples_ns": [int(s) for s in samples],
        "flops": None if rec.gflops is None else rec.gflops * rec.median_ns,
        "workspace_bytes": rec.workspace_bytes,
        "quiet": rec.quiet is True,
        "load": asdict(rec.load),
        "measured_at": rec.measured_at,
    }


def _timed_baseline(
    evaluator: Any,
    baseline: Callable[[Problem, int], dict[str, Any]],
    problem: Problem,
    threads: int,
) -> dict[str, Any]:
    """One baseline timing under a quiet snapshot, holding the machine lock."""
    snapshot = evaluator.quiet_snapshot()
    suspended = getattr(evaluator.sampler, "env_probe_suspended", nullcontext)
    with MachineLock(), suspended():
        result = baseline(problem, threads)
    return {
        **result,
        "load": asdict(snapshot),
        "quiet": classify(snapshot, evaluator.thresholds) == "quiet",
    }


def _default_evaluator(store: MeasurementStore) -> tuple[Any, Callable[[], None]]:
    from kernelforge.cli import _make_evaluator

    evaluator, sampler = _make_evaluator(store, quiet_gate=True)
    return evaluator, sampler.stop


def run_headline(
    window_index: int,
    *,
    root: Path | None = None,
    store: MeasurementStore | None = None,
    evaluator: Any = None,
    baseline: Callable[[Problem, int], dict[str, Any]] | None = None,
    determinism: Callable[[Entry], dict[str, Any]] | None = None,
    machine: Callable[[], dict[str, Any]] = machine_record,
) -> Path:
    """Runs one headline window over the committed plan and returns the file it wrote.

    Raises WindowRequired without an open window, DirtyTreeError on a tree with uncommitted
    changes (the plan counts) and ValueError without a plan, before anything is measured. The
    determinism check runs first, because a kernel whose outputs differ stops the window and no
    timing should be spent before that is known.
    """
    if window_index not in WINDOWS:
        raise ValueError(f"window index must be one of {WINDOWS}, got {window_index}")
    window = current_window()
    if window is None:
        raise WindowRequired(
            "a headline run needs an open measurement window: run `kf window open`"
        )
    root = Path(root) if root is not None else paths.repo_root()
    if tree_state(root)[1]:
        raise DirtyTreeError("a headline measurement needs a clean working tree: commit first")
    out = root / RESULT_DIR / f"window-{window_index}.json"
    if out.exists():
        raise ValueError(f"{out.name} already exists: a headline result is never overwritten")
    planned = load_plan(root)
    store = store if store is not None else MeasurementStore(root)
    stop: Callable[[], None] = lambda: None  # noqa: E731
    if evaluator is None:
        evaluator, stop = _default_evaluator(store)
    try:
        return _run(
            window_index,
            window.id,
            root,
            store,
            evaluator,
            out,
            planned,
            baseline,
            determinism,
            machine,
        )
    finally:
        stop()


def _run(
    window_index: int,
    window_id: str,
    root: Path,
    store: MeasurementStore,
    evaluator: Any,
    out: Path,
    planned: tuple[list[Entry], dict[str, str]],
    baseline: Callable[[Problem, int], dict[str, Any]] | None,
    determinism: Callable[[Entry], dict[str, Any]] | None,
    machine: Callable[[], dict[str, Any]],
) -> Path:
    if baseline is None:
        from kernelforge.baseline.torch_bench import bench_torch as baseline
    if determinism is None:

        def determinism(entry: Entry) -> dict[str, Any]:
            return check_determinism(evaluator, entry)

    entries, skipped = planned
    evaluator.timing = dict(HEADLINE_TIMING)
    determinism_results = [determinism(e) for e in entries if BEST_ROLES & set(e.roles)]
    rounds: dict[str, list[dict[str, Any]]] = {e.id: [] for e in entries}
    for index in range(1, ROUNDS + 1):
        for entry in entries:
            rounds[entry.id].append(_measure_round(evaluator, store, entry, index))
    baselines = []
    for problem in (*PRIMARY.values(), *SUPPLEMENTARY.values()):
        for threads in BASELINE_THREADS:
            baselines.append(_timed_baseline(evaluator, baseline, problem, threads))
    record = {
        "window_index": window_index,
        "window_id": window_id,
        "repo_commit": tree_state(root)[0],
        "written_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": machine(),
        "compile": {
            "compiler": compiler_id(evaluator.flags.cxx),
            "flags": list(stored_flags(evaluator.flags)),
        },
        "protocol": {"rounds": ROUNDS, "timing": HEADLINE_TIMING, "truncation": False},
        "plan": PLAN_FILE.as_posix(),
        "entries": [_entry_record(e, rounds[e.id]) for e in entries],
        "skipped": skipped,
        "baselines": baselines,
        "determinism": determinism_results,
        "counters": COUNTERS_NOTE,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def run_baselines(
    problems: dict[str, Problem],
    threads: Sequence[int],
    out_dir: Path,
    *,
    evaluator: Any,
    baseline: Callable[[Problem, int], dict[str, Any]] | None = None,
    machine: Callable[[], dict[str, Any]] = machine_record,
) -> list[Path]:
    """Times the PyTorch baselines of `problems` on each thread count, one file per pair:
    `<out_dir>/<problem id>-t<threads>.json`, with the load and the machine. Waits for a quiet
    load inside a window, and raises PausedOutsideWindow outside one when the machine is busy."""
    if baseline is None:
        from kernelforge.baseline.torch_bench import bench_torch as baseline
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for problem in problems.values():
        for count in threads:
            entry = _timed_baseline(evaluator, baseline, problem, count)
            path = out_dir / f"{problem_id(problem)}-t{count}.json"
            entry["machine"] = machine()
            entry["measured_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            path.write_text(json.dumps(entry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            written.append(path)
    return written
