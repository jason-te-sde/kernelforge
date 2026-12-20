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


def test_reproduce_quick_fails_when_generated_holds_no_kernel(tmp_path, monkeypatch):
    monkeypatch.setattr(reproduce, "validate_source", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(reproduce, "quick_schedules", lambda samples=2: [])
    status, lines = reproduce.quick(tmp_path, object(), tmp_path)
    assert status == 1
    assert any("no exported kernel" in line for line in lines)


def test_reproduce_replay_exits_non_zero_when_a_proposal_fails(monkeypatch, capsys):
    class Sampler:
        def stop(self):
            pass

    monkeypatch.setattr(cli, "_make_evaluator", lambda *a, **k: (object(), Sampler()))
    monkeypatch.setattr(
        reproduce,
        "replay",
        lambda root, evaluator: ({"proposals": 2, "ok": 1}, ["re-measured recorded proposals: 2"]),
    )
    assert cli.main(["reproduce", "--replay"]) == 1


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
    result, lines = reproduce.replay(tmp_path, evaluator)
    assert result == {"proposals": 1, "ok": 1}
    assert len(evaluator.calls) == 1
    assert "re-measured recorded proposals: 1" in lines[0]


def test_replay_without_agent_logs_says_so(tmp_path, capsys):
    result, lines = reproduce.replay(tmp_path, FakeEvaluator())
    assert result == {"proposals": 0, "ok": 0}
    assert "re-measured recorded proposals: 0" in lines[0]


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
    assert reproduce.full(paths.repo_root(), evaluator)[0] == 0
    shapes = {pid for pid, _ in calls}
    from kernelforge.search.best import all_problems

    assert shapes == {problem_id(p) for p in all_problems().values()}
    assert all(k == {"truncate": False, "force_remeasure": True} for _, k in calls)


def test_library_functions_write_nothing_to_stdout(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(reproduce, "validate_source", lambda *a, **k: (True, "ok"))
    status, lines = reproduce.quick(paths.repo_root(), object(), tmp_path)
    assert status == 0 and any("reproduce --quick: ok" in line for line in lines)
    evaluator = SimpleNamespace(
        evaluate=lambda vs, **k: SimpleNamespace(status="ok", median_ns=1000, quiet=True)
    )
    status, lines = reproduce.full(paths.repo_root(), evaluator)
    assert status == 0 and lines[-1] == "reproduce --full: ok"
    result, lines = reproduce.replay(tmp_path, FakeEvaluator())
    assert result == {"proposals": 0, "ok": 0}
    assert lines[0].startswith("re-measured recorded proposals: 0")
    assert capsys.readouterr().out == ""


def test_validate_source_holds_the_machine_lock(tmp_path, monkeypatch):
    held = []

    class Lock:
        def __enter__(self):
            held.append(True)

        def __exit__(self, *exc):
            held.append(False)

    class Cache:
        def build(self, source, flags):
            assert held and held[-1] is True, "compiled without the machine lock"
            return tmp_path / "k.so"

    def run_bench(*a, **k):
        assert held and held[-1] is True, "ran kf-bench without the machine lock"
        return SimpleNamespace(status="ok", verdict={})

    monkeypatch.setattr(reproduce, "MachineLock", Lock)
    monkeypatch.setattr(reproduce, "run_bench", run_bench)
    monkeypatch.setattr(reproduce, "BenchCrash", ())
    ok, _ = reproduce.validate_source(
        "src",
        PRIMARY["gemm"],
        threads=1,
        cache=Cache(),
        flags=None,
        bench_exe=tmp_path,
        reference_cache=tmp_path,
    )
    assert ok and held == [True, False]
