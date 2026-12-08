"""The attention tolerance calibration (spec 8.2, ADR 0003): its cases, its gross check and the
rule that derives tau."""

import json
from pathlib import Path

import pytest

from kernelforge import cli
from kernelforge.evaluator import calibrate
from kernelforge.problems import PRIMARY, AttentionProblem


def test_the_calibration_set_is_the_spec_one():
    assert calibrate.BLOCKS == ((16, 16), (16, 128), (64, 16), (64, 128))
    assert calibrate.GROSS_CHECK == 1e-3
    problems = calibrate.calibration_problems()
    # The three validation shapes and the primary shape, each with and without the mask.
    assert len(problems) == 8
    assert {(p.heads, p.seq_len) for p in problems} == {(1, 1), (2, 17), (3, 130), (8, 2048)}
    assert {p.causal for p in problems} == {True, False}
    assert all(p.head_dim == 64 for p in problems)
    assert PRIMARY["attention"] in problems


def test_the_calibration_kernels_use_libm_and_one_thread():
    for br, bc in calibrate.BLOCKS:
        raw = calibrate.calibration_schedule(br, bc, "libm")
        assert raw["br"] == br and raw["bc"] == bc
        assert raw["exp_impl"] == "libm" and raw["threads"] == 1
        assert raw["mr"] == 8 and raw["nr"] == 8


def rows(*errors):
    return [
        {"br": 16, "bc": 16, "exp_impl": "libm", "problem": f"p{i}", "seed": 1, "max_abs_err": e}
        for i, e in enumerate(errors)
    ]


def test_tau_is_four_times_the_largest_libm_error():
    assert calibrate.derive_tau(rows(1e-7, 2.5e-6, 4e-7)) == pytest.approx(1e-5)


def test_neon_poly_rows_do_not_enter_the_tau():
    data = rows(1e-6) + [{**rows(5e-4)[0], "exp_impl": "neon_poly"}]
    assert calibrate.derive_tau(data) == pytest.approx(4e-6)


def test_a_row_over_the_gross_check_stops_the_derivation():
    with pytest.raises(calibrate.GrossCheckFailed, match="p1"):
        calibrate.derive_tau(rows(1e-6, 2e-3))
    # The gross check also applies to the neon_poly rows: a bad polynomial is not tolerance.
    with pytest.raises(calibrate.GrossCheckFailed):
        calibrate.derive_tau(rows(1e-6) + [{**rows(5e-3)[0], "exp_impl": "neon_poly"}])


def test_an_error_of_exactly_zero_is_refused():
    with pytest.raises(ValueError, match="zero"):
        calibrate.derive_tau(rows(0.0, 0.0))


def test_the_calibration_subcommand_is_registered():
    args = cli.build_parser().parse_args(["calibrate", "attention", "--out", "x.json"])
    assert args.command == "calibrate" and args.calibrate_command == "attention"
    assert args.out == Path("x.json")


def test_the_report_names_every_case(tmp_path: Path):
    problem = AttentionProblem(1, 1, 64, False)
    calls = []

    def fake_validate(lib_key, problem, seed):
        calls.append((lib_key, problem, seed))
        return 1e-7

    report = calibrate.run_cases(
        blocks=((16, 16),),
        exp_impls=("libm",),
        problems=(problem,),
        seeds=(1, 2),
        validate=fake_validate,
    )
    assert [r["seed"] for r in report] == [1, 2]
    assert json.dumps(report)  # plain data
    assert report[0] == {
        "br": 16,
        "bc": 16,
        "exp_impl": "libm",
        "problem": "attention-h1-l1-d64-noncausal",
        "seed": 1,
        "max_abs_err": 1e-7,
    }


def fake_bench(monkeypatch, status, max_abs_err):
    from types import SimpleNamespace

    result = calibrate.BenchResult(
        status, {"ok": status == "ok", "max_abs_err": max_abs_err}, None, None, 0, None, {}, 0, 1
    )
    monkeypatch.setattr(calibrate, "run_bench", lambda *args, **kwargs: result)
    return SimpleNamespace(build=lambda source, flags: Path("lib.so"))


@pytest.mark.parametrize("max_abs_err", [0.0, 3e-7])
def test_a_non_ok_outcome_fails_the_gross_check_whatever_error_it_reports(
    monkeypatch, tmp_path, max_abs_err
):
    # A non-finite output makes kf-bench stop at the NaN, so the error it reports is only the
    # largest one before it: 0 when the NaN comes first.
    cache = fake_bench(monkeypatch, "incorrect", max_abs_err)
    validate = calibrate._validate_with_bench(Path("bench"), cache, tmp_path, tmp_path)
    raw = calibrate.calibration_schedule(16, 16, "libm")
    with pytest.raises(calibrate.GrossCheckFailed, match="incorrect"):
        validate(raw, AttentionProblem(1, 17, 64, False), 1)


def test_an_ok_outcome_returns_its_error(monkeypatch, tmp_path):
    cache = fake_bench(monkeypatch, "ok", 3e-7)
    validate = calibrate._validate_with_bench(Path("bench"), cache, tmp_path, tmp_path)
    raw = calibrate.calibration_schedule(16, 16, "libm")
    assert validate(raw, AttentionProblem(1, 17, 64, False), 1) == 3e-7


def test_the_flaw_measurement_may_see_an_incorrect_outcome(monkeypatch, tmp_path):
    cache = fake_bench(monkeypatch, "incorrect", 1.04)
    validate = calibrate._validate_with_bench(
        Path("bench"), cache, tmp_path, tmp_path, flaw="softmax_no_rescale", strict=False
    )
    raw = calibrate.calibration_schedule(16, 16, "libm")
    assert validate(raw, AttentionProblem(3, 130, 64, False), 1) == 1.04


# MoE: tau_moe from the same strict validation-only derivation (spec 8.2, ADR 0003).


def test_the_moe_calibration_schedules_are_the_documented_sixteen():
    from kernelforge.schedule.validate import validate_schedule

    schedules = calibrate.moe_calibration_schedules()
    assert len(schedules) == 16
    assert {(s["mr"], s["nr"]) for s in schedules} == {(8, 8), (4, 16)}
    assert {s["partition"] for s in schedules} == {"by_expert", "by_tiles"}
    assert {s["threads"] for s in schedules} == {1, 4}
    # Every fusion flag is on, or every one is off.
    fusions = {(s["fuse_gating"], s["fuse_gelu"], s["fuse_combine"]) for s in schedules}
    assert fusions == {(True, True, True), (False, False, False)}
    problem = calibrate.moe_calibration_problems()[0]
    hashes = {validate_schedule(s, problem).hash for s in schedules}
    assert len(hashes) == 16 - 4  # on one thread both partitions are the same kernel


def test_the_moe_calibration_problems_are_the_validation_shapes_and_the_primary_shape():
    problems = calibrate.moe_calibration_problems()
    assert len(problems) == 8
    assert {p.tokens for p in problems} == {1, 7, 129, 1024}
    assert {p.skew for p in problems} == {"none", "half_to_one"}
    assert PRIMARY["moe"] in problems
    assert all(p.experts == 8 and p.top_k == 2 for p in problems)


def moe_rows(*errors, w_errors=None):
    w_errors = w_errors or [1e-7] * len(errors)
    return [
        {
            "mr": 8,
            "nr": 8,
            "partition": "by_expert",
            "threads": 1,
            "fusion": True,
            "problem": f"p{i}",
            "seed": 1,
            "max_abs_err": e,
            "max_w_err": w_errors[i],
        }
        for i, e in enumerate(errors)
    ]


def test_moe_tau_is_four_times_the_largest_error():
    assert calibrate.derive_moe_tau(moe_rows(1e-7, 2.5e-6, 4e-7)) == pytest.approx(1e-5)


def test_a_moe_row_over_the_gross_check_stops_the_derivation():
    with pytest.raises(calibrate.GrossCheckFailed, match="p1"):
        calibrate.derive_moe_tau(moe_rows(1e-6, 2e-3))


def test_a_moe_error_of_exactly_zero_is_refused():
    with pytest.raises(ValueError, match="zero"):
        calibrate.derive_moe_tau(moe_rows(0.0, 0.0))


def test_moe_w_tau_is_four_times_the_largest_weight_error():
    rows = moe_rows(1e-7, 2e-7, 3e-7, w_errors=[1e-7, 5e-7, 2e-7])
    assert calibrate.derive_moe_w_tau(rows) == pytest.approx(2e-6)


def test_a_weight_error_over_the_gross_check_stops_the_derivation():
    rows = moe_rows(1e-7, 1e-7, w_errors=[1e-7, 2e-3])
    with pytest.raises(calibrate.GrossCheckFailed, match="p1"):
        calibrate.derive_moe_w_tau(rows)
    with pytest.raises(ValueError, match="zero"):
        calibrate.derive_moe_w_tau(moe_rows(1e-7, w_errors=[0.0]))


def test_the_moe_report_names_every_case():
    problem = calibrate.moe_calibration_problems()[2]
    calls = []

    def fake_validate(raw, problem, seed):
        calls.append((raw["mr"], seed))
        return 2e-7, 3e-8

    schedules = calibrate.moe_calibration_schedules()[:2]
    rows = calibrate.run_moe_cases(schedules, (problem,), (1, 2), fake_validate)
    assert len(rows) == 4 and json.dumps(rows)
    assert rows[0]["problem"] == "moe-t7-d24-f40-e8-k2-none"
    assert {"mr", "nr", "partition", "threads", "fusion", "seed", "max_abs_err"} <= set(rows[0])
    assert rows[0]["max_w_err"] == 3e-8


def test_a_non_ok_moe_outcome_fails_the_gross_check(monkeypatch, tmp_path):
    cache = fake_bench(monkeypatch, "incorrect", 0.0)
    validate = calibrate._validate_with_bench(
        Path("bench"), cache, tmp_path, tmp_path, weights=True
    )
    raw = calibrate.moe_calibration_schedules()[0]
    with pytest.raises(calibrate.GrossCheckFailed, match="incorrect"):
        validate(raw, calibrate.moe_calibration_problems()[1], 1)


def test_the_moe_calibration_subcommand_is_registered():
    args = cli.build_parser().parse_args(["calibrate", "moe", "--out", "m.json"])
    assert args.command == "calibrate" and args.calibrate_command == "moe"
    assert args.out == Path("m.json")


def test_a_weighted_validation_returns_both_errors(monkeypatch, tmp_path):
    result = calibrate.BenchResult(
        "ok", {"max_abs_err": 3e-7, "max_w_err": 4e-8}, None, None, 0, None, {}, 0, 1
    )
    monkeypatch.setattr(calibrate, "run_bench", lambda *args, **kwargs: result)
    cache = type("Cache", (), {"build": lambda self, source, flags: Path("lib.so")})()
    validate = calibrate._validate_with_bench(
        Path("bench"), cache, tmp_path, tmp_path, weights=True
    )
    problem = calibrate.moe_calibration_problems()[2]
    assert validate(calibrate.moe_calibration_schedules()[0], problem, 1) == (3e-7, 4e-8)
