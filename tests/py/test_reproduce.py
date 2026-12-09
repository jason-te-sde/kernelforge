import json
from types import SimpleNamespace

import pytest

from kernelforge import cli, paths, reproduce
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.schedule.space import freeze
from search_fakes import FakeEvaluator


def test_reproduce_quick_runs(capsys):
    """Validation only, on small shapes of every primary problem: no key, no timing."""
    assert cli.main(["reproduce", "--quick"]) == 0
    out = capsys.readouterr().out
    for key in PRIMARY:
        assert f"{key}: ok" in out
    assert "attention_unfused: ok" in out
    assert "reproduce --quick: ok" in out


def test_reproduce_quick_fails_when_a_kernel_is_incorrect(monkeypatch, capsys):
    monkeypatch.setattr(reproduce, "validate_source", lambda *a, **k: (False, "boom"))
    assert cli.main(["reproduce", "--quick"]) == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and "boom" in out


def test_the_quick_schedules_are_fixed_and_valid():
    first = reproduce.quick_schedules(samples=2)
    assert first == reproduce.quick_schedules(samples=2)
    assert {kind for kind, _, _ in first} == {"gemm", "attention", "attention_unfused", "moe"}
    assert len(first) == 10


def trial(index, raw, status, schedule_hash):
    return {
        "index": index,
        "raw": raw,
        "status": status,
        "schedule_hash": schedule_hash,
        "median_ns": None,
        "record_id": None,
        "meta": {},
    }


def agent_log(root, trials):
    pid = problem_id(PRIMARY["gemm"])
    directory = root / "results" / "search" / pid
    directory.mkdir(parents=True)
    header = {"run_id": "agent-gemm-m-r1", "method": "agent", "problem_id": pid, "kind": "gemm"}
    lines = [json.dumps(header)] + [json.dumps(t) for t in trials]
    (directory / "agent-gemm-m-r1.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_replay_remeasures_the_recorded_proposals(tmp_path, capsys):
    import numpy as np

    from kernelforge.schedule.space import sample_raw

    freeze("gemm", tmp_path)
    raw = sample_raw("gemm", np.random.default_rng(3))
    agent_log(
        tmp_path,
        [
            trial(0, raw, "ok", "x"),
            trial(1, raw, "invalid", None),
            trial(2, None, "invalid", None),
        ],
    )
    evaluator = FakeEvaluator()
    result = reproduce.replay(tmp_path, evaluator)
    assert result == {"proposals": 1, "ok": 1}
    assert len(evaluator.calls) == 1
    out = capsys.readouterr().out
    assert "re-measured recorded proposals: 1" in out


def test_replay_without_agent_logs_says_so(tmp_path, capsys):
    result = reproduce.replay(tmp_path, FakeEvaluator())
    assert result == {"proposals": 0, "ok": 0}
    assert "re-measured recorded proposals: 0" in capsys.readouterr().out


def test_replay_never_calls_a_model(tmp_path, monkeypatch):
    import kernelforge.agent.client as client

    monkeypatch.setattr(
        client.LiveBackend, "__init__", lambda *a, **k: pytest.fail("a model was called")
    )
    reproduce.replay(tmp_path, FakeEvaluator())


def test_full_reproduction_validates_and_measures_every_shape(tmp_path, monkeypatch, capsys):
    calls = []
    evaluator = SimpleNamespace(
        evaluate=lambda vs, **k: (
            calls.append((problem_id(vs.problem), k))
            or SimpleNamespace(status="ok", median_ns=1000, quiet=True)
        )
    )
    assert reproduce.full(paths.repo_root(), evaluator) == 0
    shapes = {pid for pid, _ in calls}
    from kernelforge.search.best import all_problems

    assert shapes == {problem_id(p) for p in all_problems().values()}
    assert all(k == {"truncate": False, "force_remeasure": True} for _, k in calls)
