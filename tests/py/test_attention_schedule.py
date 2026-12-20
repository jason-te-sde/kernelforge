"""The attention schedule kinds: types, canonicalisation, value sets and sampling."""

import json

import numpy as np
import pytest

from kernelforge.codegen import GENERATOR_VERSIONS
from kernelforge.paths import repo_root
from kernelforge.problems import PRIMARY, AttentionProblem, GemmProblem, problem_id
from kernelforge.schedule.space import (
    SPACE_RULES_VERSIONS,
    VALUE_SETS,
    sample_raw,
    space_hash,
)
from kernelforge.schedule.types import AttentionSchedule, UnfusedAttentionSchedule
from kernelforge.schedule.validate import ScheduleError, validate_schedule

PROBLEM = AttentionProblem(3, 130, 64, True)

FUSED = {
    "kind": "attention",
    "br": 16,
    "bc": 64,
    "mr": 8,
    "nr": 8,
    "exp_impl": "libm",
    "k_unroll": 2,
    "kv_prefetch": True,
    "threads": 4,
    "partition": "heads",
}

GEMM = {
    "kind": "gemm",
    "mr": 8,
    "nr": 8,
    "kc": 64,
    "mc": 64,
    "nc": 512,
    "outer_order": "jc_pc_ic",
    "inner_order": "jr_ir",
    "pack_a": True,
    "pack_b": True,
    "k_unroll": 2,
    "prefetch": "off",
    "prefetch_distance": 1,
    "threads": 2,
    "partition": "rows",
    "fuse_epilogue": True,
}
UNFUSED = {"kind": "attention_unfused", "gemm": GEMM}


def test_primary_attention_problem_is_the_spec_one():
    assert PRIMARY["attention"] == AttentionProblem(8, 2048, 64, False)
    assert problem_id(PRIMARY["attention"]) == "attention-h8-l2048-d64-noncausal"


def test_fused_schedule_validates_and_keeps_its_fields():
    vs = validate_schedule(FUSED, PROBLEM)
    assert isinstance(vs.schedule, AttentionSchedule)
    assert vs.schedule.br == 16 and vs.schedule.exp_impl == "libm"
    assert len(vs.hash) == 64


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("br", 24),
        ("bc", 512),
        ("exp_impl", "fast"),
        ("k_unroll", 8),
        ("threads", 3),
        ("partition", "rows"),
        ("kv_prefetch", "yes"),
    ],
)
def test_fused_values_outside_the_value_sets_are_named(field, value):
    with pytest.raises(ScheduleError, match=field):
        validate_schedule({**FUSED, field: value}, PROBLEM)


def test_fused_register_budget_is_enforced():
    with pytest.raises(ScheduleError, match="register"):
        validate_schedule({**FUSED, "mr": 16, "nr": 16}, PROBLEM)


def test_one_thread_canonicalises_the_partition():
    one = validate_schedule({**FUSED, "threads": 1, "partition": "q_blocks"}, PROBLEM)
    other = validate_schedule({**FUSED, "threads": 1, "partition": "heads_x_q_blocks"}, PROBLEM)
    assert one.schedule.partition == "heads" and one.hash == other.hash


def test_a_fused_schedule_does_not_fit_a_gemm_problem():
    with pytest.raises(ScheduleError, match="GemmProblem"):
        validate_schedule(FUSED, GemmProblem(8, 8, 8, "none"))


def test_unfused_schedule_nests_a_gemm_schedule():
    vs = validate_schedule(UNFUSED, PROBLEM)
    assert isinstance(vs.schedule, UnfusedAttentionSchedule)
    assert vs.schedule.gemm.kc == 64
    assert vs.schedule.threads == 2


def test_unfused_canonical_form_has_no_epilogue_and_one_thread_rows():
    a = validate_schedule({**UNFUSED, "gemm": {**GEMM, "fuse_epilogue": False}}, PROBLEM)
    b = validate_schedule(UNFUSED, PROBLEM)
    assert a.hash == b.hash and a.schedule.gemm.fuse_epilogue is True
    one = validate_schedule(
        {**UNFUSED, "gemm": {**GEMM, "threads": 1, "partition": "cols"}}, PROBLEM
    )
    assert one.schedule.gemm.partition == "rows"


def test_unfused_register_budget_is_enforced():
    with pytest.raises(ScheduleError, match="register"):
        validate_schedule({**UNFUSED, "gemm": {**GEMM, "mr": 16, "nr": 16}}, PROBLEM)


def test_the_two_kinds_hash_differently():
    assert validate_schedule(FUSED, PROBLEM).hash != validate_schedule(UNFUSED, PROBLEM).hash


@pytest.mark.parametrize("kind", ["attention", "attention_unfused"])
def test_versions_exist_per_kind(kind):
    assert GENERATOR_VERSIONS[kind] == "1"
    assert SPACE_RULES_VERSIONS[kind] == "1"


def test_fused_value_sets_follow_the_spec():
    sets = VALUE_SETS["attention"]
    assert sets["br"] == (8, 16, 32, 64, 128)
    assert sets["bc"] == (16, 32, 64, 128, 256)
    assert sets["exp_impl"] == ("libm", "neon_poly")
    assert sets["k_unroll"] == (1, 2, 4)
    assert sets["kv_prefetch"] == (False, True)
    assert sets["threads"] == (1, 2, 4, 6, 8)
    assert sets["partition"] == ("heads", "q_blocks", "heads_x_q_blocks")


def test_unfused_value_sets_are_the_gemm_ones_without_the_epilogue():
    assert VALUE_SETS["attention_unfused"] == {
        name: values for name, values in VALUE_SETS["gemm"].items() if name != "fuse_epilogue"
    }


def test_the_three_spaces_hash_differently():
    hashes = {space_hash(kind) for kind in ("gemm", "attention", "attention_unfused")}
    assert len(hashes) == 3


@pytest.mark.parametrize("kind", ["attention", "attention_unfused"])
def test_sampled_schedules_validate_and_are_seeded(kind):
    first = [sample_raw(kind, np.random.default_rng(5)) for _ in range(2)]
    assert first[0] == first[1]
    rng = np.random.default_rng(11)
    for _ in range(200):
        validate_schedule(sample_raw(kind, rng), PROBLEM)


def test_sample_respects_fixed_and_rejects_unknown_names():
    rng = np.random.default_rng(3)
    for _ in range(30):
        raw = sample_raw("attention", rng, fixed={"br": 32, "threads": 1})
        assert raw["br"] == 32 and raw["threads"] == 1 and raw["partition"] == "heads"
        unfused = sample_raw("attention_unfused", rng, fixed={"kc": 128})
        assert unfused["gemm"]["kc"] == 128
    with pytest.raises(ValueError, match="fuse_epilogue"):
        sample_raw("attention_unfused", rng, fixed={"fuse_epilogue": True})


def test_gemm_space_hash_is_pinned_to_the_frozen_file():
    frozen = json.loads((repo_root() / "results" / "space" / "gemm.json").read_text())
    assert space_hash("gemm") == frozen["space_hash"]
    assert GENERATOR_VERSIONS["gemm"] == "1" and SPACE_RULES_VERSIONS["gemm"] == "1"
