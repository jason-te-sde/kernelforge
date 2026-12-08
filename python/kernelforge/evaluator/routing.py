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

# Bumped whenever make_moe_inputs changes what it generates (the streams, the scaling, the margin
# guard): the counts are cached per version, so a changed generator never reads stale routing.
# 1: the guard checked the k-th gap only. 2: it checks every gap among the top k + 1 logits.
INPUTS_VERSION = "2"
STDERR_TAIL_CHARS = 2000


class RoutingError(ValueError):
    """kf-ref-dump could not produce the reference routing."""


def moe_expert_counts(problem: MoeProblem, seed: int, ref_dump: Path, cache: Path) -> list[int]:
    """Entries per expert for `problem` on the inputs of `seed`.

    The answer is cached in `cache` as `<problem id>-inputs<INPUTS_VERSION>-seed<seed>.counts.json`;
    a cache hit does not run `ref_dump` (the fp64 reference of the primary problem takes several
    seconds). Raises RoutingError, with the tool's stderr, when `ref_dump` fails.
    """
    path = Path(cache) / f"{problem_id(problem)}-inputs{INPUTS_VERSION}-seed{seed}.counts.json"
    if path.is_file():
        return [int(c) for c in json.loads(path.read_text(encoding="utf-8"))]
    with tempfile.TemporaryDirectory(prefix="kf-routing-") as scratch:
        try:
            done = subprocess.run(
                [
                    str(ref_dump),
                    "--problem",
                    json.dumps(to_json(problem)),
                    "--seed",
                    str(seed),
                    "--out",
                    scratch,
                ],
                capture_output=True,
                text=True,
            )
        except OSError as error:
            raise RoutingError(f"cannot run {ref_dump}: {error}") from None
        if done.returncode != 0:
            raise RoutingError(
                f"{Path(ref_dump).name} failed with status {done.returncode} on "
                f"{problem_id(problem)}: {done.stderr[-STDERR_TAIL_CHARS:].strip()}"
            )
        idx = np.load(Path(scratch) / "topk_idx.npy")
    counts = np.bincount(idx.ravel(), minlength=problem.experts).tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(counts), encoding="utf-8")
    return counts
