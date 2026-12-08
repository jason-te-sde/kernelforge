"""The routing of a MoE problem, as the cost model needs it: how many (token, slot) entries each
expert receives. The counts come from the fp64 reference routing of the seeded inputs, which
`kf-ref-dump` writes, so the model sees the same routing the kernels are timed on."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from kernelforge.problems import MoeProblem, problem_id, to_json


def moe_expert_counts(problem: MoeProblem, seed: int, ref_dump: Path, cache: Path) -> list[int]:
    """Entries per expert for `problem` on the inputs of `seed`.

    The answer is cached in `cache` as `<problem id>-seed<seed>.counts.json`; a cache hit does not
    run `ref_dump` (the fp64 reference of the primary problem takes several seconds).
    """
    path = Path(cache) / f"{problem_id(problem)}-seed{seed}.counts.json"
    if path.is_file():
        return [int(c) for c in json.loads(path.read_text(encoding="utf-8"))]
    with tempfile.TemporaryDirectory(prefix="kf-routing-") as scratch:
        subprocess.run(
            [
                str(ref_dump),
                "--problem",
                json.dumps(to_json(problem)),
                "--seed",
                str(seed),
                "--out",
                scratch,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        idx = np.load(Path(scratch) / "topk_idx.npy")
    counts = np.bincount(idx.ravel(), minlength=problem.experts).tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(counts), encoding="utf-8")
    return counts
