"""The noise check (spec section 3.3, item 4): how much do two busy processes slow a kernel?

A fixed GEMM schedule is timed quiet and then beside two busy-loop processes, at 8 threads and at
1. A slowdown of 2.0 or more means that a noisy timing cannot be trusted to rank kernels, and the
re-measurement queue then takes every noisy record (`remeasure_all_noisy` in quiet.json).
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

NOISE_SCHEDULE: dict[str, Any] = {
    "kind": "gemm",
    "mr": 8,
    "nr": 12,
    "kc": 256,
    "mc": 128,
    "nc": 1024,
    "outer_order": "jc_pc_ic",
    "inner_order": "jr_ir",
    "pack_a": True,
    "pack_b": True,
    "k_unroll": 4,
    "prefetch": "off",
    "prefetch_distance": 1,
    "threads": 8,
    "partition": "rows",
    "fuse_epilogue": False,
}
THREAD_COUNTS = (8, 1)
BUSY_PROCESSES = 2
SLOWDOWN_LIMIT = 2.0


@contextmanager
def busy_loops(count: int = BUSY_PROCESSES):
    """`count` Python processes that spin until the block ends."""
    procs = [
        subprocess.Popen([sys.executable, "-c", "while True: pass"], stdout=subprocess.DEVNULL)
        for _ in range(count)
    ]
    try:
        yield
    finally:
        for proc in procs:
            proc.kill()
        for proc in procs:
            proc.wait()


def noise_check(
    measure: Callable[[int, bool], int],
    busy: Callable[[], AbstractContextManager[Any]],
    out: Path,
    quiet_json: Path,
    problem: str,
) -> dict[str, Any]:
    """Runs the check and writes `out`.

    `measure(threads, loaded)` returns the median time in ns of the noise schedule at that thread
    count, timed with `busy()` running when `loaded`. When any slowdown reaches 2.0,
    `remeasure_all_noisy` is set in `quiet_json`, which must exist already (`kf load calibrate`).
    """
    if not quiet_json.is_file():
        raise FileNotFoundError(f"{quiet_json.name} not found: run `kf load calibrate` first")
    results = []
    for threads in THREAD_COUNTS:
        quiet_ns = measure(threads, False)
        with busy():
            busy_ns = measure(threads, True)
        results.append(
            {
                "threads": threads,
                "quiet_ns": quiet_ns,
                "busy_ns": busy_ns,
                "slowdown": busy_ns / quiet_ns,
            }
        )
    remeasure = any(r["slowdown"] >= SLOWDOWN_LIMIT for r in results)
    record = {
        "problem": problem,
        "schedule": NOISE_SCHEDULE,
        "busy_processes": BUSY_PROCESSES,
        "results": results,
        "slowdown_limit": SLOWDOWN_LIMIT,
        "remeasure_all_noisy": remeasure,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    quiet = json.loads(quiet_json.read_text(encoding="utf-8"))
    if remeasure:
        quiet["remeasure_all_noisy"] = True
        quiet_json.write_text(json.dumps(quiet, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record
