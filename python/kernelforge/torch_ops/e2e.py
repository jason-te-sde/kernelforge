"""`kf e2e`: the latency of one Transformer block with the kernelforge kernels and with PyTorch.

Before anything is timed, the loaded kernels are checked against `generated/` (a stale build is
refused) and the two variants of each block are run once on the input and compared. For the dense
and the MoE block the two variants are then timed alternately, native then kernelforge, one call
each, `repeats` times after three warm-up rounds, with `time.perf_counter_ns` under
`torch.inference_mode`, a quiet load snapshot and the machine lock. The record carries the largest
absolute difference of the outputs, so a speed-up is never quoted for a block that disagrees.

Known differences between the variants, also listed in docs/torch-ops.md: the kernelforge ops
allocate their workspace on every call; the kernelforge pool raises its threads to user-interactive
QoS and PyTorch's does not; PyTorch's OpenMP workers may spin after a parallel region while the
kernelforge pool runs.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from kernelforge import _native, paths
from kernelforge.codegen.compile import scrub_paths
from kernelforge.evaluator.load import classify
from kernelforge.evaluator.lock import MachineLock
from kernelforge.evaluator.machine import machine_record
from kernelforge.problems import problem_id
from kernelforge.report.export import read_exported
from kernelforge.stats import summarize_samples
from kernelforge.torch_ops import ops
from kernelforge.torch_ops.block import TransformerBlock

DIMS = {"d_model": 512, "heads": 8, "d_ff": 2048, "seq_len": 2048, "experts": 8, "top_k": 2}
THREADS = 8
REPEATS = 30
SEED = 1
RESULT = Path("results") / "e2e" / "block.json"
# A block whose two variants differ by more than this is a bug, not a result (spec Task 12).
MAX_DIFF = 1e-3


class StaleBuildError(AssertionError):
    """The loaded kernels are not the ones `generated/` holds: the extension needs a rebuild."""


def block_input(seq_len: int, d_model: int) -> torch.Tensor:
    """The input every block is run and timed on."""
    generator = torch.Generator().manual_seed(SEED)
    return torch.randn(seq_len, d_model, generator=generator)


def check_build(generated_dir: Path, loaded: Sequence[Mapping[str, Any]]) -> None:
    """Raises StaleBuildError unless the loaded libraries are exactly the kernels exported to
    `generated_dir`, schedule hash for schedule hash."""
    exported = {}
    for path in sorted(Path(generated_dir).glob("*.cc")):
        kernel = read_exported(path)
        exported[problem_id(kernel.problem)] = kernel.schedule_hash
    stale = []
    for entry in loaded:
        wanted = exported.get(entry["problem_id"])
        if wanted is None:
            stale.append(f"{entry['file']} has no generated/{entry['problem_id']}.cc")
        elif wanted != entry["schedule_hash"]:
            stale.append(
                f"{entry['file']} runs schedule {entry['schedule_hash'][:12]}, generated/ holds "
                f"{wanted[:12]}"
            )
    for missing in sorted(exported.keys() - {entry["problem_id"] for entry in loaded}):
        stale.append(f"generated/{missing}.cc is not built")
    if stale:
        raise StaleBuildError(
            "the extension is stale: "
            + "; ".join(stale)
            + ". Run `cmake --build build/torch-ext` and try again."
        )


def time_interleaved(
    fns: Mapping[str, Callable[[], object]], *, repeats: int, warmup: int = 3
) -> dict[str, dict[str, Any]]:
    """Times each callable `repeats` times, one call of each in turn (A B A B ...), after
    `warmup` rounds of the same order. A drift in the machine then lands on both."""
    for _ in range(warmup):
        for fn in fns.values():
            fn()
    samples: dict[str, list[int]] = {name: [] for name in fns}
    for _ in range(repeats):
        for name, fn in fns.items():
            start = time.perf_counter_ns()
            fn()
            samples[name].append(time.perf_counter_ns() - start)
    return {name: summarize_samples(values) for name, values in samples.items()}


def _timed(
    evaluator: Any, fns: Mapping[str, Callable[[], object]], repeats: int
) -> dict[str, dict[str, Any]]:
    snapshot = evaluator.quiet_snapshot()
    suspended = getattr(evaluator.sampler, "env_probe_suspended", nullcontext)
    with MachineLock(), suspended():
        timings = time_interleaved(fns, repeats=repeats)
    quiet = classify(snapshot, evaluator.thresholds) == "quiet"
    return {
        name: {**timing, "load": asdict(snapshot), "quiet": quiet}
        for name, timing in timings.items()
    }


# The ops each block calls, as (op, epilogue): what `_native.kernel_for` is asked.
RUNS = {
    "dense": (("gemm", "bias"), ("gemm", "bias_gelu"), ("attention", "none")),
    "moe": (("gemm", "bias"), ("attention", "none"), ("moe", "none")),
}


def _kernels_run_by(name: str) -> list[dict[str, str]]:
    """The libraries `name`'s block runs: problem id, schedule hash and file, each once."""
    served = {}
    for op, epilogue in RUNS[name]:
        entry = _native.kernel_for(op, epilogue)
        served[entry["problem_id"]] = {
            "problem_id": entry["problem_id"],
            "schedule_hash": entry["schedule_hash"],
            "file": entry["file"],
        }
    return list(served.values())


def run_e2e(
    out: Path,
    *,
    evaluator: Any,
    threads: int = THREADS,
    repeats: int = REPEATS,
    dims: dict[str, int] | None = None,
    machine: Callable[[], dict[str, Any]] = machine_record,
    generated_dir: Path | None = None,
) -> Path:
    """Times the dense and the MoE block both ways and writes the record to `out`."""
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    ops.set_threads(threads)  # validates the count before anything is touched
    dims = {**DIMS, **(dims or {})}
    check_build(
        generated_dir if generated_dir is not None else paths.repo_root() / "generated",
        _native.kernels(),
    )
    shape = {k: dims[k] for k in ("d_model", "heads", "d_ff", "experts", "top_k")}
    x = block_input(dims["seq_len"], dims["d_model"])
    previous_torch_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    blocks: dict[str, Any] = {}
    try:
        torch_threads = torch.get_num_threads()
        with torch.inference_mode():
            for name, moe in (("dense", False), ("moe", True)):
                native = TransformerBlock(**shape, moe=moe, use_kernelforge=False)
                kernelforge = TransformerBlock(**shape, moe=moe, use_kernelforge=True)
                diff = float((native(x) - kernelforge(x)).abs().max())
                if not diff < MAX_DIFF:
                    raise AssertionError(
                        f"the {name} block's two variants differ by {diff}, above {MAX_DIFF}"
                    )
                timings = _timed(
                    evaluator,
                    {
                        "native": lambda block=native: block(x),
                        "kernelforge": lambda block=kernelforge: block(x),
                    },
                    repeats,
                )
                blocks[name] = {
                    **timings,
                    "max_abs_diff": diff,
                    "speedup": timings["native"]["median_ns"] / timings["kernelforge"]["median_ns"],
                    "kernels": _kernels_run_by(name),
                }
    finally:
        torch.set_num_threads(previous_torch_threads)
    scrub = lambda text: scrub_paths(text, repo=paths.repo_root(), home=Path.home())  # noqa: E731
    record = {
        "written_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "threads": threads,
        "repeats": repeats,
        "dims": dims,
        "torch_version": torch.__version__,
        "torch_intra_op_threads": torch_threads,
        "torch_config": scrub(torch.__config__.show()),
        "torch_parallel_info": scrub(torch.__config__.parallel_info()),
        "protocol": {
            "warmup_rounds": 3,
            "order": "interleaved: native, kernelforge, native, ...",
            "clock": "time.perf_counter_ns",
            "inference_mode": True,
            "native": "torch.addmm, scaled_dot_product_attention, hand-written PyTorch MoE",
            "kernelforge": "kernelforge::gemm_bias, gemm_bias_gelu, attention, moe",
        },
        "machine": machine(),
        "blocks": blocks,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
