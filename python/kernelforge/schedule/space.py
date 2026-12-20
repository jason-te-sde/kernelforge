"""The schedule space of each kind: value sets, sampling (rule R8) and freezing.

A kind's value sets and rules version are frozen before its first search experiment. Adding a
kind adds entries here and never touches another kind's, and a frozen kind's version is never
bumped, so a frozen space hash stays valid.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from kernelforge.schedule.validate import register_vectors

VALUE_SETS: dict[str, dict[str, tuple]] = {
    "gemm": {
        "mr": (4, 8, 12, 16),
        "nr": (4, 8, 12, 16),
        "kc": (64, 128, 192, 256, 384, 512),
        "mc": (32, 64, 96, 128, 192, 256),
        "nc": (256, 512, 1024, 2048, 4096),
        "outer_order": ("jc_pc_ic", "jc_ic_pc", "pc_jc_ic", "pc_ic_jc", "ic_jc_pc", "ic_pc_jc"),
        "inner_order": ("jr_ir", "ir_jr"),
        "pack_a": (True, False),
        "pack_b": (True, False),
        "k_unroll": (1, 2, 4, 8),
        "prefetch": ("off", "a", "b", "ab"),
        "prefetch_distance": (1, 2, 4),
        "threads": (1, 2, 4, 6, 8),
        "partition": ("rows", "cols", "tiles2d"),
        "fuse_epilogue": (True, False),
    },
    "attention": {
        "br": (8, 16, 32, 64, 128),
        "bc": (16, 32, 64, 128, 256),
        "mr": (4, 8, 12, 16),
        "nr": (4, 8, 12, 16),
        "exp_impl": ("libm", "neon_poly"),
        "k_unroll": (1, 2, 4),
        "kv_prefetch": (False, True),
        "threads": (1, 2, 4, 6, 8),
        "partition": ("heads", "q_blocks", "heads_x_q_blocks"),
    },
}
VALUE_SETS["moe"] = {
    **{name: VALUE_SETS["gemm"][name] for name in ("mr", "nr", "kc", "mc", "nc", "k_unroll")},
    "threads": (1, 2, 4, 6, 8),
    "partition": ("by_expert", "by_tiles"),
    "fuse_gating": (True, False),
    "fuse_gelu": (True, False),
    "fuse_combine": (True, False),
}
# The unfused baseline searches the GEMM parameters (its products have no epilogue, so the flag is
# not one of them); a raw schedule nests them under "gemm".
VALUE_SETS["attention_unfused"] = {
    name: values for name, values in VALUE_SETS["gemm"].items() if name != "fuse_epilogue"
}

# Bumped only when the rules that interpret a kind's value sets change; never for a frozen kind.
SPACE_RULES_VERSIONS: dict[str, str] = {
    "gemm": "1",
    "attention": "1",
    "attention_unfused": "1",
    "moe": "1",
}

_MAX_DRAWS = 1000


class SpaceFrozenError(ValueError):
    """The frozen space file of a kind exists with a different hash."""


def _check_kind(kind: str) -> None:
    if kind not in VALUE_SETS:
        raise ValueError(f"unknown schedule kind {kind!r}: expected one of {sorted(VALUE_SETS)}")


def _description(kind: str) -> dict[str, object]:
    return {
        "kind": kind,
        "value_sets": {name: list(values) for name, values in VALUE_SETS[kind].items()},
        "rules_version": SPACE_RULES_VERSIONS[kind],
    }


def space_hash(kind: str) -> str:
    """The sha256 hex of a kind's value sets and rules version."""
    _check_kind(kind)
    text = json.dumps(_description(kind), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sample_raw(
    kind: str, rng: np.random.Generator, fixed: Mapping[str, object] | None = None
) -> dict[str, object]:
    """One raw schedule: every parameter drawn independently and uniformly from its value set.

    Tuples over the register budget are rejected and redrawn. The two canonicalisations that do
    not depend on the problem (prefetch off, one thread) are applied so that equal kernels give
    equal dicts; the caller deduplicates, which gives sampling without replacement, and
    `validate_schedule` applies the problem-dependent rule. Parameters in `fixed` are not drawn.
    """
    _check_kind(kind)
    fixed = dict(fixed or {})
    for name, value in fixed.items():
        if name not in VALUE_SETS[kind]:
            raise ValueError(f"fixed parameter {name!r} is not a parameter of kind {kind!r}")
        if value not in VALUE_SETS[kind][name]:
            raise ValueError(
                f"fixed {name}={value!r} is outside its value set {VALUE_SETS[kind][name]}"
            )
    for _ in range(_MAX_DRAWS):
        raw: dict[str, object] = {"kind": kind}
        for name, values in VALUE_SETS[kind].items():
            if name in fixed:
                raw[name] = fixed[name]
            else:
                raw[name] = values[int(rng.integers(len(values)))]
        if register_vectors(int(raw["mr"]), int(raw["nr"])) > 32:  # type: ignore[call-overload]
            continue
        if kind == "gemm":
            if raw["prefetch"] == "off":
                raw["prefetch_distance"] = 1
            if raw["threads"] == 1:
                raw["partition"] = "rows"
        elif kind == "attention":
            if raw["threads"] == 1:
                raw["partition"] = "heads"
        elif kind == "moe":
            if raw["threads"] == 1:
                raw["partition"] = "by_expert"
        else:
            raw.pop("kind")
            if raw["prefetch"] == "off":
                raw["prefetch_distance"] = 1
            if raw["threads"] == 1:
                raw["partition"] = "rows"
            return {"kind": kind, "gemm": {"kind": "gemm", **raw, "fuse_epilogue": True}}
        return raw
    raise ValueError(
        f"no schedule within the register budget after {_MAX_DRAWS} draws with fixed={fixed}"
    )


def _repo_commit(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def _frozen_path(kind: str, root: Path) -> Path:
    return Path(root) / "results" / "space" / f"{kind}.json"


def freeze(kind: str, root: Path) -> Path:
    """Writes results/space/<kind>.json under `root`.

    Refuses to overwrite a file that holds a different hash: a frozen space does not change.
    """
    _check_kind(kind)
    path = _frozen_path(kind, root)
    digest = space_hash(kind)
    existing = load_frozen(kind, root)
    if existing is not None:
        if existing.get("space_hash") != digest:
            raise SpaceFrozenError(
                f"{path} is frozen with hash {existing.get('space_hash')}, "
                f"the current {kind} space hashes to {digest}"
            )
        return path
    record = {
        **_description(kind),
        "space_hash": digest,
        "frozen_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_commit": _repo_commit(Path(root)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_frozen(kind: str, root: Path) -> dict | None:
    """The frozen record of a kind, or None when it has not been frozen."""
    path = _frozen_path(kind, root)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
