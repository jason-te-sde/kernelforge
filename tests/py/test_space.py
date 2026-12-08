"""The schedule space: value sets, sampling (rule R8) and freezing."""

import json
from pathlib import Path

import numpy as np
import pytest

from kernelforge.problems import GemmProblem
from kernelforge.schedule.space import (
    SPACE_RULES_VERSIONS,
    VALUE_SETS,
    SpaceFrozenError,
    freeze,
    load_frozen,
    sample_raw,
    space_hash,
)
from kernelforge.schedule.validate import validate_schedule


def test_sample_raw_respects_fixed():
    rng = np.random.default_rng(3)
    for _ in range(30):
        raw = sample_raw("gemm", rng, fixed={"kc": 128, "threads": 4})
        assert raw["kc"] == 128 and raw["threads"] == 4


def test_sample_raw_is_valid_and_seeded():
    problem = GemmProblem(64, 64, 64, "bias")
    first = [sample_raw("gemm", np.random.default_rng(5)) for _ in range(2)]
    assert first[0] == first[1]
    rng = np.random.default_rng(11)
    for _ in range(200):
        validate_schedule(sample_raw("gemm", rng), problem)


def test_sample_raw_draws_from_the_value_sets():
    rng = np.random.default_rng(1)
    for _ in range(50):
        raw = sample_raw("gemm", rng)
        for name, values in VALUE_SETS["gemm"].items():
            assert raw[name] in values


def test_sample_raw_gives_up_on_an_impossible_fixed_tuple():
    with pytest.raises(ValueError, match="register budget"):
        sample_raw("gemm", np.random.default_rng(0), fixed={"mr": 16, "nr": 8})


def test_space_hash_is_stable_and_versioned():
    assert space_hash("gemm") == space_hash("gemm")
    assert SPACE_RULES_VERSIONS == {
        "gemm": "1",
        "attention": "1",
        "attention_unfused": "1",
        "moe": "1",
    }
    with pytest.raises(ValueError, match="kind"):
        space_hash("nope")


def test_freeze_writes_and_refuses_a_different_hash(tmp_path: Path):
    path = freeze("gemm", tmp_path)
    assert path == tmp_path / "results" / "space" / "gemm.json"
    frozen = json.loads(path.read_text())
    assert frozen["space_hash"] == space_hash("gemm")
    assert set(frozen) == {
        "kind",
        "space_hash",
        "value_sets",
        "rules_version",
        "frozen_at",
        "repo_commit",
    }
    assert load_frozen("gemm", tmp_path) == frozen
    assert freeze("gemm", tmp_path) == path  # the same hash is not an overwrite

    frozen["space_hash"] = "0" * 64
    path.write_text(json.dumps(frozen))
    with pytest.raises(SpaceFrozenError):
        freeze("gemm", tmp_path)


def test_load_frozen_missing(tmp_path: Path):
    assert load_frozen("gemm", tmp_path) is None


def test_sample_raw_rejects_bad_fixed():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="not a parameter"):
        sample_raw("gemm", rng, fixed={"colour": 1})
    with pytest.raises(ValueError, match="value set"):
        sample_raw("gemm", rng, fixed={"kc": 100})
