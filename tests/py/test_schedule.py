"""Schedule validation, canonicalisation and hashing."""

import dataclasses

import pytest

from kernelforge.problems import AttentionProblem, GemmProblem
from kernelforge.schedule.validate import (
    ScheduleError,
    ValidatedSchedule,
    canonicalize,
    schedule_hash,
    validate_schedule,
)

PROBLEM = GemmProblem(256, 256, 256, "bias_gelu")

RAW = {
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
    "threads": 4,
    "partition": "rows",
    "fuse_epilogue": True,
}


def raw(**changes):
    return {**RAW, **changes}


def messages(**changes) -> str:
    with pytest.raises(ScheduleError) as info:
        validate_schedule(raw(**changes), PROBLEM)
    return "\n".join(info.value.messages)


def test_valid_schedule_is_accepted():
    vs = validate_schedule(RAW, PROBLEM)
    assert vs.schedule.mr == 8 and vs.problem == PROBLEM
    assert len(vs.hash) == 64


def test_validate_rejects_unknown_field():
    assert "colour" in messages(colour="red")


def test_validate_rejects_string_int():
    assert "mr" in messages(mr="8")


def test_validate_rejects_register_budget():
    text = messages(mr=16, nr=8)
    assert "mr" in text and "nr" in text


def test_validate_rejects_out_of_set():
    assert "kc" in messages(kc=100)


def test_validate_requires_kind():
    broken = {key: value for key, value in RAW.items() if key != "kind"}
    with pytest.raises(ScheduleError) as info:
        validate_schedule(broken, PROBLEM)
    assert "kind" in "\n".join(info.value.messages)


def test_validate_rejects_kind_that_does_not_fit_the_problem():
    with pytest.raises(ScheduleError) as info:
        validate_schedule(RAW, AttentionProblem(8, 64, 64, False))
    assert "kind" in "\n".join(info.value.messages)


def test_canonicalize_rules():
    off = canonicalize(
        validate_schedule(raw(prefetch="off", prefetch_distance=4), PROBLEM).schedule, PROBLEM
    )
    assert off.prefetch_distance == 1

    single = canonicalize(
        validate_schedule(raw(threads=1, partition="cols"), PROBLEM).schedule, PROBLEM
    )
    assert single.partition == "rows"

    plain = GemmProblem(64, 64, 64, "none")
    fused = canonicalize(validate_schedule(raw(), plain).schedule, plain)
    assert fused.fuse_epilogue is False


def test_hash_ignores_canonicalised_fields():
    a = validate_schedule(
        raw(prefetch="off", prefetch_distance=4, threads=1, partition="cols"), PROBLEM
    )
    b = validate_schedule(
        raw(prefetch="off", prefetch_distance=1, threads=1, partition="rows"), PROBLEM
    )
    assert a.hash == b.hash
    c = validate_schedule(raw(prefetch="off", prefetch_distance=1, threads=2), PROBLEM)
    assert c.hash != b.hash
    assert schedule_hash(a.schedule) == a.hash


def test_validated_schedule_cannot_be_constructed_directly():
    vs = validate_schedule(RAW, PROBLEM)
    with pytest.raises(TypeError):
        ValidatedSchedule(vs.schedule, PROBLEM, vs.hash)


def test_validated_schedule_cannot_be_forged_with_replace():
    vs = validate_schedule(RAW, PROBLEM)
    with pytest.raises(TypeError):
        dataclasses.replace(vs, hash="0" * 64)
