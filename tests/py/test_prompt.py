import json

import numpy as np

from kernelforge import paths
from kernelforge.agent import prompt
from kernelforge.problems import PRIMARY
from kernelforge.schedule.space import sample_raw
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.state import Trial
from search_fakes import ns_of

PROBLEM = PRIMARY["gemm"]


def make_trials(n: int) -> list[Trial]:
    trials = []
    for i in range(n):
        raw = sample_raw("gemm", np.random.default_rng(i))
        vs = validate_schedule(raw, PROBLEM)
        trials.append(Trial(i, raw, "ok", vs.hash, ns_of(vs.hash) * 1000, f"r{i}", {}))
    return trials


def build(history):
    hw = prompt.load_hw_summary(paths.repo_root())
    schema = prompt.schedule_schema("gemm")
    return prompt.build_messages(PROBLEM, hw, schema, history, None)


def test_prompt_contains_no_counters_and_is_stable():
    history = make_trials(8)
    first, second = build(history), build(history)
    assert first == second
    text = json.dumps(first)
    assert "counters" not in text
    assert [m["role"] for m in first] == ["system", "user"]
    assert "2048" in first[1]["content"]  # the problem shape


def test_history_keeps_the_best_five_and_the_last_fifteen():
    history = make_trials(60)
    shown = prompt.select_history(history)
    assert len(shown) == 20
    best = sorted((t for t in history if t.median_ns), key=lambda t: t.median_ns)[:5]
    assert {t.index for t in best} <= {t.index for t in shown}
    assert {t.index for t in history[-15:]} <= {t.index for t in shown}
    assert [t.index for t in shown] == sorted(t.index for t in shown)


def test_history_rows_carry_the_schedule_and_the_roofline_figures():
    messages = build(make_trials(3))
    content = messages[1]["content"]
    for field in ("median_ns", "gflops", "pct_neon_peak", "pct_attainable", "bound", "dram_bytes"):
        assert field in content
    assert '"mr"' in content


def test_invalid_trials_show_their_error():
    trials = make_trials(1)
    bad = Trial(1, {"__invalid__": "x"}, "invalid", None, None, None, {"error": "kc: not allowed"})
    content = build([*trials, bad])[1]["content"]
    assert "kc: not allowed" in content


def test_prompt_hash_depends_on_template_and_version(monkeypatch):
    first = prompt.prompt_hash("gemm")
    assert len(first) == 64 and first == prompt.prompt_hash("gemm")
    monkeypatch.setattr(prompt, "PROMPT_VERSION", "2")
    assert prompt.prompt_hash("gemm") != first


def test_every_model_facing_text_is_in_the_hashed_template(monkeypatch):
    """Changing any block of the template changes the hash, and the blocks hold the strings the
    code used to hold: problem sentence, constraints, empty history and best, the re-ask."""
    template = prompt._template()
    names = prompt.block_names("gemm")
    for needed in (
        "system",
        "user",
        "problem@gemm",
        "constraints@gemm",
        "no_history",
        "no_best",
        "reask",
    ):
        assert needed in names
    base = prompt.prompt_hash("gemm")
    for name in names:
        marker = f"<!-- block: {name} -->"
        assert marker in template
        monkeypatch.setattr(prompt, "_template", lambda m=marker: template.replace(m, m + "\nX"))
        assert prompt.prompt_hash("gemm") != base, name


def test_the_history_settings_are_in_the_hash(monkeypatch):
    base = prompt.prompt_hash("gemm")
    for name, value in (("BEST_SHOWN", 4), ("RECENT_SHOWN", 14), ("ERROR_CHARS", 200)):
        monkeypatch.setattr(prompt, name, value)
        assert prompt.prompt_hash("gemm") != base, name
        monkeypatch.undo()
    monkeypatch.setattr(prompt, "ROW_FIELDS", (*prompt.ROW_FIELDS, "extra"))
    assert prompt.prompt_hash("gemm") != base


def test_history_rows_use_only_the_declared_fields():
    rows = [prompt._row(PROBLEM, prompt.Hardware.from_dict(HW), t) for t in make_trials(3)]
    for row in rows:
        assert set(row) <= set(prompt.ROW_FIELDS)


HW = prompt.load_hw_summary(paths.repo_root())


def test_the_reask_text_comes_from_the_template():
    text = prompt.reask_message("kc: not allowed")
    assert "kc: not allowed" in text and "rationale" in text


def test_the_schema_is_the_json_schema_of_the_schedule_model():
    from kernelforge.schedule.types import GemmSchedule

    assert prompt.schedule_schema("gemm") == GemmSchedule.model_json_schema()
    content = build(make_trials(1))[1]["content"]
    assert '"properties"' in content and "register" in content  # schema and the extra rules


def test_the_hardware_summary_holds_only_measured_peaks_and_bandwidths():
    hw = prompt.load_hw_summary(paths.repo_root())
    assert not any("micro" in key for key in hw)
    assert set(hw) <= {"peak_gflops", "bw_gbps", "l1d_bytes", "l2_bytes", "line_bytes", "chip"}
    assert "peak_gflops" in hw and "bw_gbps" in hw


def test_the_template_does_not_promise_reasons_for_incorrect_trials():
    text = prompt._template()
    assert "incorrect` trials say why" not in text
    assert "only `invalid` trials" in text


def test_best_profile_has_timing_and_roofline_fields():
    trial = make_trials(1)[0]
    timing = {
        "median_ns": trial.median_ns,
        "min_ns": trial.median_ns - 10,
        "p25_ns": 5,
        "p75_ns": 9,
        "cv": 0.05,
    }
    best = prompt.best_profile(PROBLEM, HW, trial, timing)
    for field in (
        "median_ns",
        "min_ns",
        "iqr_ns",
        "cv",
        "gflops",
        "gb_per_s",
        "pct_neon_peak",
        "pct_attainable",
        "bound",
        "dram_bytes",
        "schedule",
    ):
        assert field in best
    assert best["iqr_ns"] == [5, 9]
    assert prompt.best_profile(PROBLEM, HW, trial, None)["median_ns"] == trial.median_ns
