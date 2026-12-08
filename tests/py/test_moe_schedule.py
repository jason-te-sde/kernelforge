"""The MoE schedule kind: types, canonicalisation, value sets and sampling."""

import json

import numpy as np
import pytest

from kernelforge.codegen import GENERATOR_VERSIONS
from kernelforge.paths import repo_root
from kernelforge.problems import PRIMARY, SUPPLEMENTARY, GemmProblem, MoeProblem, problem_id
from kernelforge.schedule.space import (
    SPACE_RULES_VERSIONS,
    VALUE_SETS,
    sample_raw,
    space_hash,
)
from kernelforge.schedule.types import MoeSchedule
from kernelforge.schedule.validate import ScheduleError, validate_schedule

PROBLEM = MoeProblem(33, 48, 80, 8, 2, "none")

MOE = {
    "kind": "moe",
    "mr": 8,
    "nr": 8,
    "kc": 64,
    "mc": 64,
    "nc": 256,
    "k_unroll": 2,
    "threads": 4,
    "partition": "by_tiles",
    "fuse_gating": True,
    "fuse_gelu": True,
    "fuse_combine": True,
}


def test_primary_and_skewed_moe_problems_are_the_spec_ones():
    assert PRIMARY["moe"] == MoeProblem(1024, 1024, 2048, 8, 2, "none")
    assert SUPPLEMENTARY["moe_skew"] == MoeProblem(1024, 1024, 2048, 8, 2, "half_to_one")
    assert problem_id(PRIMARY["moe"]) == "moe-t1024-d1024-f2048-e8-k2-none"


def test_a_valid_schedule_round_trips_through_its_model():
    vs = validate_schedule(MOE, PROBLEM)
    assert isinstance(vs.schedule, MoeSchedule)
    assert vs.schedule.model_dump() == MOE
    assert len(vs.hash) == 64


def test_one_thread_has_one_partition():
    a = validate_schedule({**MOE, "threads": 1, "partition": "by_tiles"}, PROBLEM)
    b = validate_schedule({**MOE, "threads": 1, "partition": "by_expert"}, PROBLEM)
    assert a.hash == b.hash and a.schedule.partition == "by_expert"
    c = validate_schedule({**MOE, "threads": 2, "partition": "by_tiles"}, PROBLEM)
    d = validate_schedule({**MOE, "threads": 2, "partition": "by_expert"}, PROBLEM)
    assert c.hash != d.hash


def test_every_fusion_flag_changes_the_hash():
    base = validate_schedule(MOE, PROBLEM).hash
    for flag in ("fuse_gating", "fuse_gelu", "fuse_combine"):
        assert validate_schedule({**MOE, flag: False}, PROBLEM).hash != base


def test_validation_names_the_field_at_fault():
    with pytest.raises(ScheduleError, match="partition"):
        validate_schedule({**MOE, "partition": "rows"}, PROBLEM)
    with pytest.raises(ScheduleError, match="kc"):
        validate_schedule({**MOE, "kc": 100}, PROBLEM)
    with pytest.raises(ScheduleError, match="fuse_gelu"):
        validate_schedule({**MOE, "fuse_gelu": "yes"}, PROBLEM)
    with pytest.raises(ScheduleError, match="register budget"):
        validate_schedule({**MOE, "mr": 16, "nr": 16}, PROBLEM)
    with pytest.raises(ScheduleError, match="unknown"):
        validate_schedule({**MOE, "pack_a": True}, PROBLEM)


def test_a_moe_schedule_does_not_fit_a_gemm_problem():
    with pytest.raises(ScheduleError, match="MoE|Moe"):
        validate_schedule(MOE, GemmProblem(4, 4, 4, "none"))


def test_versions_exist_for_moe():
    assert GENERATOR_VERSIONS["moe"] == "1"
    assert SPACE_RULES_VERSIONS["moe"] == "1"


def test_value_sets_follow_the_spec():
    sets = VALUE_SETS["moe"]
    for name in ("mr", "nr", "kc", "mc", "nc", "k_unroll", "threads"):
        assert sets[name] == VALUE_SETS["gemm"][name], name
    assert sets["partition"] == ("by_expert", "by_tiles")
    for name in ("fuse_gating", "fuse_gelu", "fuse_combine"):
        assert sets[name] == (True, False)
    assert set(sets) == {
        "mr", "nr", "kc", "mc", "nc", "k_unroll", "threads", "partition",
        "fuse_gating", "fuse_gelu", "fuse_combine",
    }  # fmt: skip


def test_the_spaces_hash_differently():
    hashes = {space_hash(kind) for kind in ("gemm", "attention", "attention_unfused", "moe")}
    assert len(hashes) == 4


def test_sampled_moe_schedules_validate_and_are_seeded():
    first = [sample_raw("moe", np.random.default_rng(5)) for _ in range(2)]
    assert first[0] == first[1]
    rng = np.random.default_rng(11)
    for _ in range(200):
        validate_schedule(sample_raw("moe", rng), PROBLEM)


def test_sample_respects_fixed_and_rejects_unknown_names():
    rng = np.random.default_rng(3)
    for _ in range(30):
        raw = sample_raw("moe", rng, fixed={"kc": 128, "threads": 1})
        assert raw["kc"] == 128 and raw["partition"] == "by_expert"
    with pytest.raises(ValueError, match="pack_a"):
        sample_raw("moe", rng, fixed={"pack_a": True})


def test_the_other_kinds_are_unchanged():
    for kind in ("gemm", "attention", "attention_unfused"):
        frozen = json.loads((repo_root() / "results" / "space" / f"{kind}.json").read_text())
        assert space_hash(kind) == frozen["space_hash"]
        assert GENERATOR_VERSIONS[kind] == "1" and SPACE_RULES_VERSIONS[kind] == "1"


def test_moe_is_searched_with_its_own_kind():
    from kernelforge.search.state import kind_of, kinds_of, parse_fixed

    assert kinds_of(PRIMARY["moe"]) == ("moe",)
    assert kind_of(PRIMARY["moe"]) == "moe"
    assert parse_fixed("moe", ["partition=by_tiles", "fuse_gelu=false"]) == {
        "partition": "by_tiles",
        "fuse_gelu": False,
    }
