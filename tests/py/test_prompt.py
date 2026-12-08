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
    first = prompt.prompt_hash()
    assert len(first) == 64 and first == prompt.prompt_hash()
    monkeypatch.setattr(prompt, "PROMPT_VERSION", "2")
    assert prompt.prompt_hash() != first


def test_schema_lists_every_parameter_of_the_space():
    from kernelforge.schedule.space import VALUE_SETS

    schema = prompt.schedule_schema("gemm")
    assert set(schema["parameters"]) == set(VALUE_SETS["gemm"])
