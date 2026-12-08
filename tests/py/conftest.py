"""Fixtures shared by the codegen, compile and bench tests."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from kernelforge.codegen import generate
from kernelforge.codegen.compile import KernelCache, default_flags
from kernelforge.evaluator.bench import bench_binary
from kernelforge.paths import repo_root
from kernelforge.problems import Problem
from kernelforge.schedule.validate import validate_schedule

# A schedule that exercises packing, unrolling, prefetch and threads at once.
GOOD_RAW: dict[str, object] = {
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
    "prefetch": "ab",
    "prefetch_distance": 2,
    "threads": 2,
    "partition": "rows",
    "fuse_epilogue": True,
}


@pytest.fixture(scope="session")
def bench_exe() -> Path:
    return bench_binary()


@pytest.fixture(scope="session")
def kernel_cache(tmp_path_factory: pytest.TempPathFactory) -> KernelCache:
    return KernelCache(tmp_path_factory.mktemp("kernel-cache"))


@pytest.fixture(scope="session")
def build_kernel(kernel_cache: KernelCache) -> Callable[..., Path]:
    """build_kernel(raw, problem, flaw=None) -> the compiled library of that schedule."""

    def build(raw: dict[str, object], problem: Problem, flaw: str | None = None) -> Path:
        vs = validate_schedule(raw, problem)
        return kernel_cache.build(generate(vs, flaw=flaw), default_flags(repo_root(), flaw=flaw))

    return build


def tsan_bench_or_skip() -> Path:
    """The ThreadSanitizer kf-bench: $KF_TSAN_BENCH, else build/tsan/src/kf-bench.

    A missing binary skips the test, unless $KF_REQUIRE_TSAN is set (CI sets it): a job that
    exists to run under ThreadSanitizer must fail, not pass with nothing run.
    """
    override = os.environ.get("KF_TSAN_BENCH")
    path = Path(override) if override else repo_root() / "build" / "tsan" / "src" / "kf-bench"
    if path.is_file():
        return path
    message = f"no ThreadSanitizer kf-bench at {path} (set KF_TSAN_BENCH)"
    if os.environ.get("KF_REQUIRE_TSAN"):
        pytest.fail(message)
    pytest.skip(message)
