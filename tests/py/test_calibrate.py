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
