"""`kf e2e`: the latency of one Transformer block with the kernelforge kernels and with PyTorch.

For the dense and the MoE block, each variant is timed with the PyTorch baselines' protocol (three
warm-up calls, then exactly `repeats` timed calls, `time.perf_counter_ns`, `torch.inference_mode`)
under a quiet load snapshot and the machine lock. The record also holds the largest absolute
difference between the two outputs, so a speed-up is never quoted for a block that disagrees.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from kernelforge import _native
from kernelforge.baseline.torch_bench import time_callable
from kernelforge.evaluator.load import classify
from kernelforge.evaluator.lock import MachineLock
from kernelforge.evaluator.machine import machine_record
from kernelforge.torch_ops import ops
from kernelforge.torch_ops.block import TransformerBlock

DIMS = {"d_model": 512, "heads": 8, "d_ff": 2048, "seq_len": 2048, "experts": 8, "top_k": 2}
THREADS = 8
REPEATS = 30
SEED = 1
RESULT = Path("results") / "e2e" / "block.json"
# A block whose two variants differ by more than this is a bug, not a result (spec Task 12).
MAX_DIFF = 1e-3


def _timed(evaluator: Any, run: Callable[[], object], repeats: int) -> dict[str, Any]:
    snapshot = evaluator.quiet_snapshot()
    suspended = getattr(evaluator.sampler, "env_probe_suspended", nullcontext)
    with MachineLock(), suspended():
        timing = time_callable(run, min_repeats=repeats, min_seconds=0.0, max_repeats=repeats)
    return {
        **timing,
        "load": asdict(snapshot),
        "quiet": classify(snapshot, evaluator.thresholds) == "quiet",
    }


def run_e2e(
    out: Path,
    *,
    evaluator: Any,
    threads: int = THREADS,
    repeats: int = REPEATS,
    dims: dict[str, int] | None = None,
    machine: Callable[[], dict[str, Any]] = machine_record,
) -> Path:
    """Times the dense and the MoE block both ways and writes the record to `out`."""
    if threads < 1 or repeats < 1:
        raise ValueError(f"threads and repeats must be at least 1, got {threads} and {repeats}")
    dims = {**DIMS, **(dims or {})}
    shape = {k: dims[k] for k in ("d_model", "heads", "d_ff", "experts", "top_k")}
    x = torch.randn(dims["seq_len"], dims["d_model"], generator=torch.Generator().manual_seed(SEED))
    previous_torch_threads = torch.get_num_threads()
    previous_threads = ops.get_threads()
    torch.set_num_threads(threads)
    ops.set_threads(threads)
    blocks: dict[str, Any] = {}
    try:
        with torch.inference_mode():
            for name, moe in (("dense", False), ("moe", True)):
                native = TransformerBlock(**shape, moe=moe, use_kernelforge=False)
                kernelforge = TransformerBlock(**shape, moe=moe, use_kernelforge=True)
                diff = float((native(x) - kernelforge(x)).abs().max())
                if not diff < MAX_DIFF:
                    raise AssertionError(
                        f"the {name} block's two variants differ by {diff}, above {MAX_DIFF}"
                    )
                timings = {
                    "native": _timed(evaluator, lambda b=native: b(x), repeats),
                    "kernelforge": _timed(evaluator, lambda b=kernelforge: b(x), repeats),
                }
                blocks[name] = {
                    **timings,
                    "max_abs_diff": diff,
                    "speedup": timings["native"]["median_ns"] / timings["kernelforge"]["median_ns"],
                }
    finally:
        torch.set_num_threads(previous_torch_threads)
        ops.set_threads(previous_threads)
    record = {
        "written_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "threads": threads,
        "repeats": repeats,
        "dims": dims,
        "torch_version": torch.__version__,
        "protocol": {
            "warmup": 3,
            "clock": "time.perf_counter_ns",
            "inference_mode": True,
            "native": "torch.addmm, scaled_dot_product_attention, hand-written PyTorch MoE",
            "kernelforge": "kernelforge::gemm_bias, gemm_bias_gelu, attention, moe",
        },
        "kernels": [
            {k: v for k, v in entry.items() if k != "file"} | {"file": _public(entry["file"])}
            for entry in _native.kernels()
        ],
        "machine": machine(),
        "blocks": blocks,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def _public(file: str) -> str:
    return file.removeprefix("kf_gen_").removesuffix(".so")
