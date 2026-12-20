import json
import shutil
from types import SimpleNamespace

import pytest

from kernelforge import cli, paths
from kernelforge.evaluator.evaluator import PausedOutsideWindow
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.schedule.space import freeze
from search_fakes import FakeEvaluator, micro_table

PID = problem_id(PRIMARY["gemm"])


@pytest.fixture
def root(tmp_path, monkeypatch):
    real = paths.repo_root()
    (tmp_path / "results" / "hardware").mkdir(parents=True)
    shutil.copy(real / "results" / "hardware" / "m2.json", tmp_path / "results" / "hardware")
    (tmp_path / "results" / "hardware" / "microkernel.json").write_text(json.dumps(micro_table()))
    freeze("gemm", tmp_path)
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    return tmp_path


def use_evaluator(monkeypatch, make):
    sampler = SimpleNamespace(stop=lambda: None)
    monkeypatch.setattr(cli, "_make_evaluator", lambda store, quiet_gate: (make(store), sampler))


def test_search_random_writes_a_log(root, monkeypatch, capsys):
    use_evaluator(monkeypatch, FakeEvaluator)
    argv = ["search", "--method", "random", "--problem", "gemm", "--seed", "3", "--budget", "6"]
    assert cli.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {
        "run_id": "random-gemm-s3",
        "log": f"results/search/{PID}/random-gemm-s3.jsonl",
        "trials": 6,
        "paused": False,
    }
    assert (root / out["log"]).is_file()


def test_search_cost_with_a_fixed_parameter(root, monkeypatch, capsys):
    use_evaluator(monkeypatch, FakeEvaluator)
    argv = ["search", "--method", "cost", "--problem", "gemm", "--seed", "0", "--budget", "4"]
    assert cli.main([*argv, "--fix", "threads=4", "--fix", "pack_a=false"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run_id"] == "cost-gemm-s0-fix-pack_a-false-fix-threads-4"
    lines = (root / out["log"]).read_text().splitlines()
    assert json.loads(lines[0])["fixed"] == {"pack_a": False, "threads": 4}
    assert all(json.loads(line)["raw"]["threads"] == 4 for line in lines[1:])


def test_search_reports_a_pause_and_resumes(root, monkeypatch, capsys):
    class Pausing(FakeEvaluator):
        def evaluate(self, vs, **kw):
            if len(self.calls) == 2:
                raise PausedOutsideWindow("busy")
            return super().evaluate(vs, **kw)

    argv = ["search", "--method", "random", "--problem", "gemm", "--seed", "1", "--budget", "5"]
    use_evaluator(monkeypatch, Pausing)
    assert cli.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["paused"] is True and out["trials"] == 2
    use_evaluator(monkeypatch, FakeEvaluator)
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["trials"] == 5


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--method", "agent", "--problem", "gemm"], "agent"),
        (["--method", "random", "--problem", "nope", "--seed", "0"], "unknown problem"),
        (["--method", "random", "--problem", "gemm"], "needs --seed"),
        (["--method", "random", "--problem", "gemm", "--seed", "0", "--fix", "x=1"], "not a param"),
        (["--method", "random", "--problem", "gemm", "--seed", "0", "--fix", "mr=5"], "value set"),
    ],
)
def test_search_rejects_bad_arguments(root, monkeypatch, argv, message):
    use_evaluator(monkeypatch, FakeEvaluator)
    with pytest.raises(SystemExit, match=message):
        cli.main(["search", *argv])


def test_cost_search_without_the_microkernel_table_says_so(root, monkeypatch):
    (root / "results" / "hardware" / "microkernel.json").unlink()
    use_evaluator(monkeypatch, FakeEvaluator)
    with pytest.raises(SystemExit, match="microkernel.json"):
        cli.main(["search", "--method", "cost", "--problem", "gemm", "--seed", "0"])


def test_analyze_writes_the_summary(root, monkeypatch, capsys):
    use_evaluator(monkeypatch, FakeEvaluator)
    for method in ("random", "cost"):
        cli.main(
            ["search", "--method", method, "--problem", "gemm", "--seed", "0", "--budget", "5"]
        )
    capsys.readouterr()
    assert cli.main(["analyze", "--problem", "gemm"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["wrote"] == f"results/search/{PID}/summary.json"
    assert out["complete"] is True and out["unresolved_noisy_within_2x"] == 0
    summary = json.loads((root / out["wrote"]).read_text())
    assert set(summary["runs"]) == {"random-gemm-s0", "cost-gemm-s0"}


def test_analyze_remeasure_reports_the_queue(root, monkeypatch, capsys):
    use_evaluator(monkeypatch, FakeEvaluator)
    cli.main(["search", "--method", "random", "--problem", "gemm", "--seed", "0", "--budget", "3"])
    capsys.readouterr()
    assert cli.main(["analyze", "--problem", "gemm", "--remeasure"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "remeasure": {"queued": 0, "remaining": 0, "passes": 0}
    }


def test_analyze_without_logs_is_an_error(root):
    with pytest.raises(SystemExit, match="no search logs"):
        cli.main(["analyze", "--problem", "gemm"])


def test_analyze_refuses_an_incomplete_summary(root, monkeypatch, capsys):
    import numpy as np

    from kernelforge.evaluator.store import MeasurementStore
    from kernelforge.schedule.space import sample_raw
    from kernelforge.schedule.validate import validate_schedule
    from search_fakes import record

    use_evaluator(monkeypatch, FakeEvaluator)
    cli.main(["search", "--method", "random", "--problem", "gemm", "--seed", "0", "--budget", "4"])
    store = MeasurementStore(root)
    best = min(r.median_ns for r in store.effective_records(PID))
    vs = validate_schedule(sample_raw("gemm", np.random.default_rng(5)), PRIMARY["gemm"])
    store.append(record(PID, vs.hash, best + 3, False, schedule=vs.schedule.model_dump()))
    capsys.readouterr()
    with pytest.raises(SystemExit, match=r"1 noisy records.*--remeasure"):
        cli.main(["analyze", "--problem", "gemm"])
    assert not (root / "results" / "search" / PID / "summary.json").exists()
    assert cli.main(["analyze", "--problem", "gemm", "--allow-incomplete"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["complete"] is False and out["unresolved_noisy_within_2x"] == 1
    summary = json.loads((root / "results" / "search" / PID / "summary.json").read_text())
    assert summary["complete"] is False


AGENT_ARGV = ["search", "--method", "agent", "--problem", "gemm", "--rounds", "1"]


def test_agent_search_needs_models_and_rounds(root, monkeypatch):
    use_evaluator(monkeypatch, FakeEvaluator)
    with pytest.raises(SystemExit, match="--models"):
        cli.main(["search", "--method", "agent", "--problem", "gemm", "--rounds", "1"])
    with pytest.raises(SystemExit, match="--rounds"):
        cli.main(["search", "--method", "agent", "--problem", "gemm", "--models", "qwen3.8-max"])
    with pytest.raises(SystemExit, match="unknown model"):
        cli.main([*AGENT_ARGV, "--models", "gpt-x"])


@pytest.mark.parametrize(
    "extra, flag", [(["--seed", "3"], "--seed"), (["--fix", "mc=64"], "--fix")]
)
def test_agent_search_refuses_flags_it_would_ignore(root, monkeypatch, extra, flag):
    use_evaluator(monkeypatch, FakeEvaluator)
    with pytest.raises(SystemExit, match=flag):
        cli.main([*AGENT_ARGV, "--models", "qwen3.8-max", *extra])


def test_agent_search_without_the_key_fails_before_any_trial(root, monkeypatch):
    monkeypatch.delenv("DO_MODEL_ACCESS_KEY", raising=False)
    use_evaluator(monkeypatch, FakeEvaluator)
    with pytest.raises(SystemExit, match="DO_MODEL_ACCESS_KEY"):
        cli.main([*AGENT_ARGV, "--models", "qwen3.8-max"])
    assert not (root / "results" / "search").exists()
    assert not (root / "results" / "agent").exists()


def test_agent_search_runs_rounds_and_writes_logs_and_the_ledger(root, monkeypatch, capsys):
    from agent_fakes import GeneratingBackend

    use_evaluator(monkeypatch, FakeEvaluator)
    backend = GeneratingBackend()
    monkeypatch.setattr(cli, "_make_agent_backend", lambda: backend)
    assert cli.main([*AGENT_ARGV, "--models", "qwen3.8-max,kimi-k3.1-pro"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["logs"] == [
        f"results/search/{PID}/agent-gemm-qwen3.8-max-r1.jsonl",
        f"results/search/{PID}/agent-gemm-kimi-k3.1-pro-r1.jsonl",
    ]
    assert out["rounds_completed"] == 1 and out["spend_usd"] > 0 and not out["paused"]
    assert backend.count == 200
    assert (root / "results" / "agent" / "spend.jsonl").is_file()
    assert (root / "results" / "agent" / "agent-gemm-qwen3.8-max-r1.jsonl").is_file()


def test_agent_search_reports_rounds_completed_after_a_pause(root, monkeypatch, capsys):
    from agent_fakes import GeneratingBackend

    class Pausing(FakeEvaluator):
        def evaluate(self, vs, **kw):
            if len(self.calls) == 130:
                raise PausedOutsideWindow("busy")
            return super().evaluate(vs, **kw)

    backend = GeneratingBackend()
    monkeypatch.setattr(cli, "_make_agent_backend", lambda: backend)
    argv = [*AGENT_ARGV[:-1], "2", "--models", "qwen3.8-max"]
    use_evaluator(monkeypatch, Pausing)
    assert cli.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["paused"] is True and out["rounds_completed"] == 1
    use_evaluator(monkeypatch, FakeEvaluator)
    assert cli.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["paused"] is False and out["rounds_completed"] == 2
    assert len(out["logs"]) == 2


ATTENTION_PID = problem_id(PRIMARY["attention"])


def with_exp_rows(root):
    table = micro_table()
    table["exp"] = {"ns_per_element": {"exp_libm": 5.0, "exp_neon_poly": 1.0}}
    (root / "results" / "hardware" / "microkernel.json").write_text(json.dumps(table))


def test_search_random_on_the_fused_attention_kind(root, monkeypatch, capsys):
    use_evaluator(monkeypatch, FakeEvaluator)
    argv = ["search", "--method", "random", "--problem", "attention", "--seed", "0"]
    assert cli.main([*argv, "--budget", "5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run_id"] == "random-attention-s0"
    assert out["log"] == f"results/search/{ATTENTION_PID}/random-attention-s0.jsonl"
    lines = [json.loads(line) for line in (root / out["log"]).read_text().splitlines()]
    assert lines[0]["kind"] == "attention" and lines[0]["problem_id"] == ATTENTION_PID
    assert all(line["raw"]["kind"] == "attention" for line in lines[1:])


def test_search_random_on_the_unfused_kind_gets_its_own_log(root, monkeypatch, capsys):
    use_evaluator(monkeypatch, FakeEvaluator)
    argv = ["search", "--method", "random", "--problem", "attention", "--seed", "0"]
    assert cli.main([*argv, "--kind", "attention_unfused", "--budget", "5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run_id"] == "random-attention-s0-kind-attention_unfused"
    lines = [json.loads(line) for line in (root / out["log"]).read_text().splitlines()]
    assert lines[0]["kind"] == "attention_unfused"
    assert (
        lines[0]["space_hash"]
        != json.loads((root / "results" / "space" / "gemm.json").read_text())["space_hash"]
    )
    assert all(line["raw"]["kind"] == "attention_unfused" for line in lines[1:])
    assert all("gemm" in line["raw"] for line in lines[1:])
    # The fused run of the same seed has another log: the two never collide.
    assert cli.main([*argv, "--budget", "2"]) == 0
    assert capsys.readouterr().out.count("random-attention-s0.jsonl") == 1


def test_search_cost_on_attention_needs_the_exp_rows(root, monkeypatch):
    use_evaluator(monkeypatch, FakeEvaluator)
    argv = ["search", "--method", "cost", "--problem", "attention", "--seed", "0", "--budget", "2"]
    with pytest.raises(ValueError, match="exp"):
        cli.main(argv)


def test_search_cost_on_attention_with_the_exp_rows(root, monkeypatch, capsys):
    with_exp_rows(root)
    use_evaluator(monkeypatch, FakeEvaluator)
    argv = ["search", "--method", "cost", "--problem", "attention", "--seed", "0", "--budget", "3"]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["trials"] == 3


def test_search_rejects_a_kind_that_does_not_tune_the_problem(root, monkeypatch):
    use_evaluator(monkeypatch, FakeEvaluator)
    argv = ["search", "--method", "random", "--problem", "gemm", "--seed", "0"]
    with pytest.raises(SystemExit, match="tuned by"):
        cli.main([*argv, "--kind", "attention"])
    with pytest.raises(SystemExit, match="tuned by"):
        cli.main(
            [
                "search",
                "--method",
                "random",
                "--problem",
                "attention",
                "--seed",
                "0",
                "--kind",
                "gemm",
            ]
        )


def test_agent_search_runs_on_attention(root, monkeypatch, capsys):
    from agent_fakes import GeneratingBackend

    use_evaluator(monkeypatch, FakeEvaluator)
    monkeypatch.setattr(cli, "_make_agent_backend", lambda: GeneratingBackend(kind="attention"))
    argv = ["search", "--method", "agent", "--problem", "attention", "--rounds", "1"]
    assert cli.main([*argv, "--models", "qwen3.8-max"]) == 0
    out = json.loads(capsys.readouterr().out)
    pid = problem_id(PRIMARY["attention"])
    assert out["logs"] == [f"results/search/{pid}/agent-attention-qwen3.8-max-r1.jsonl"]
    assert out["rounds_completed"] == 1


def test_agent_search_runs_on_moe_with_the_reference_routing(root, monkeypatch, capsys):
    from agent_fakes import GeneratingBackend

    use_evaluator(monkeypatch, FakeEvaluator)
    monkeypatch.setattr(cli, "_make_agent_backend", lambda: GeneratingBackend(kind="moe"))
    monkeypatch.setattr(cli, "_expert_counts", lambda problem: [256] * 8)
    argv = ["search", "--method", "agent", "--problem", "moe", "--rounds", "1"]
    assert cli.main([*argv, "--models", "qwen3.8-max"]) == 0
    assert json.loads(capsys.readouterr().out)["rounds_completed"] == 1


def test_agent_search_refuses_the_unfused_kind_and_a_kind_of_another_problem(root, monkeypatch):
    use_evaluator(monkeypatch, FakeEvaluator)
    monkeypatch.setattr(cli, "_make_agent_backend", lambda: pytest.fail("no backend"))
    base = ["search", "--method", "agent", "--problem", "attention", "--rounds", "1"]
    base += ["--models", "qwen3.8-max"]
    with pytest.raises(SystemExit, match="attention_unfused"):
        cli.main([*base, "--kind", "attention_unfused"])
    with pytest.raises(SystemExit, match="kind"):
        cli.main([*base, "--kind", "gemm"])


def test_agent_smoke_uses_its_own_logs_a_scratch_store_and_no_gate(root, monkeypatch, capsys):
    from agent_fakes import GeneratingBackend

    seen = {}

    def make(store, quiet_gate):
        seen["store_root"], seen["gate"] = store.root, quiet_gate
        return FakeEvaluator(store), SimpleNamespace(stop=lambda: None)

    monkeypatch.setattr(cli, "_make_evaluator", make)
    monkeypatch.setattr(cli, "_make_agent_backend", lambda: GeneratingBackend())
    argv = ["search", "--method", "agent", "--problem", "gemm", "--smoke", "--models"]
    assert cli.main([*argv, "qwen3.8-max,kimi-k3.1-pro"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["logs"] == [
        "results/agent/smoke/agent-gemm-qwen3.8-max-smoke.jsonl",
        "results/agent/smoke/agent-gemm-kimi-k3.1-pro-smoke.jsonl",
    ]
    assert seen["gate"] is False and seen["store_root"] != root
    assert not (root / "results" / "search").exists()  # nothing for the analysis to find
    assert not (root / "results" / "measurements").exists()
    assert (root / "results" / "agent" / "agent-gemm-qwen3.8-max-smoke.jsonl").is_file()
