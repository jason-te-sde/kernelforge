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
    summary = json.loads((root / "results" / "search" / PID / "summary.json").read_text())
    assert summary["complete"] is False
