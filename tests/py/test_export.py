"""`kf export-best`: the best-known kernels as sources, and the skip of problems without results."""

import json
from pathlib import Path

import pytest

from kernelforge import paths
from kernelforge.codegen import generate
from kernelforge.evaluator.store import MeasurementStore
from kernelforge.problems import PRIMARY, SUPPLEMENTARY, problem_id
from kernelforge.report import export
from kernelforge.schedule.space import freeze
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search import best
from kernelforge.search.random_search import RandomSearch
from kernelforge.search.runner import RunSpec, run_search
from search_fakes import FakeEvaluator, record


@pytest.fixture
def store(tmp_path):
    freeze("gemm", tmp_path)
    store = MeasurementStore(tmp_path)
    run_search(
        RunSpec("random-gemm-s0", "random", "gemm", 0, None, 8),
        RandomSearch("gemm"),
        FakeEvaluator(store),
        tmp_path / "results" / "search" / problem_id(PRIMARY["gemm"]),
    )
    return store


def test_export_writes_the_best_known_source_with_its_schedule(store, tmp_path):
    out = tmp_path / "generated"
    report = export.export_best(store, store.root, out)
    found, _ = best.find_best(store, store.root)
    pid = problem_id(PRIMARY["gemm"])
    assert report["exported"] == [f"{pid}.cc"]
    text = (out / f"{pid}.cc").read_text(encoding="utf-8")
    assert text.startswith("// kernelforge best-known kernel")
    kernel = export.read_exported(out / f"{pid}.cc")
    assert kernel.problem_key == "gemm"
    assert kernel.raw == found["gemm"].raw
    assert kernel.schedule_hash == found["gemm"].schedule_hash
    vs = validate_schedule(found["gemm"].raw, PRIMARY["gemm"])
    assert kernel.source == generate(vs)
    assert text.endswith(generate(vs))


def test_export_skips_problems_without_results_and_says_why(store, tmp_path):
    out = tmp_path / "generated"
    report = export.export_best(store, store.root, out)
    skipped = report["skipped"]
    assert set(skipped) == {"gemm_mlp", "attention", "moe", *SUPPLEMENTARY}
    assert "no search logs" in skipped["attention"]
    assert sorted(p.name for p in out.iterdir()) == [f"{problem_id(PRIMARY['gemm'])}.cc"]


def test_export_is_deterministic(store, tmp_path):
    export.export_best(store, store.root, tmp_path / "a")
    export.export_best(store, store.root, tmp_path / "b")
    name = f"{problem_id(PRIMARY['gemm'])}.cc"
    assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_a_measured_supplementary_problem_is_exported_too(tmp_path):
    freeze("attention", tmp_path)
    store = MeasurementStore(tmp_path)
    run_search(
        RunSpec("random-attention-s0", "random", "attention", 0, None, 6),
        RandomSearch("attention"),
        FakeEvaluator(store),
        tmp_path / "results" / "search" / problem_id(PRIMARY["attention"]),
    )
    found, _ = best.find_best(store, tmp_path)
    supp = SUPPLEMENTARY["attention_causal"]
    vs = validate_schedule(found["attention"].raw, supp)
    store.append(record(problem_id(supp), vs.hash, 1000, quiet=True))
    report = export.export_best(store, tmp_path, tmp_path / "generated")
    assert f"{problem_id(supp)}.cc" in report["exported"]
    assert "attention_causal" not in report["skipped"]
    kernel = export.read_exported(tmp_path / "generated" / f"{problem_id(supp)}.cc")
    assert kernel.problem_key == "attention_causal"


def test_read_exported_rejects_a_file_without_a_header(tmp_path):
    path = tmp_path / "x.cc"
    path.write_text("int main() {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        export.read_exported(path)


def exported_files() -> list[Path]:
    return sorted((paths.repo_root() / "generated").glob("*.cc"))


def test_exported_sources_validate(bench_exe, kernel_cache, tmp_path):
    from kernelforge.codegen.compile import default_flags
    from kernelforge.reproduce import validate_source

    files = exported_files()
    assert files, "generated/ holds no exported kernel: run `kf export-best`"
    for path in files:
        kernel = export.read_exported(path)
        assert path.name == f"{problem_id(kernel.problem)}.cc"
        header = json.loads(
            path.read_text(encoding="utf-8").split("// schedule: ", 1)[1].splitlines()[0]
        )
        assert header == kernel.raw
        # The committed source is what the generator emits for the committed schedule today.
        assert kernel.source == generate(validate_schedule(kernel.raw, kernel.problem))
        ok, detail = validate_source(
            path.read_text(encoding="utf-8"),
            kernel.problem,
            threads=kernel.raw["threads"],
            cache=kernel_cache,
            flags=default_flags(paths.repo_root()),
            bench_exe=bench_exe,
            reference_cache=tmp_path / "reference",
        )
        assert ok, f"{path.name}: {detail}"


def _write_settled_fixture(root, raw, entry_id="gemm-aaaaaaaaaaaa"):
    problem = PRIMARY["gemm"]
    schedule_hash = validate_schedule(raw, problem).hash
    headline = root / "results" / "headline"
    headline.mkdir(parents=True, exist_ok=True)
    plan_entry = {
        "id": entry_id,
        "problem_key": "gemm",
        "kind": "gemm",
        "schedule_hash": schedule_hash,
        "schedule": raw,
        "roles": ["best"],
    }
    (headline / "plan.json").write_text(
        json.dumps({"entries": [plan_entry], "skipped": {}}), encoding="utf-8"
    )
    (headline / "settled.json").write_text(
        json.dumps(
            {
                "best": {"gemm": entry_id},
                "entries": {entry_id: {}},
                "fusion": {},
                "spread": {},
                "verdict": {},
                "windows": [],
            }
        ),
        encoding="utf-8",
    )
    return schedule_hash


def test_export_uses_settled_best(store, tmp_path):
    found, _ = best.find_best(store, store.root)
    other = next(
        json.loads(line)["raw"]
        for line in (
            next((tmp_path / "results" / "search").rglob("random-gemm-s0.jsonl"))
            .read_text()
            .splitlines()[1:]
        )
        if validate_schedule(json.loads(line)["raw"], PRIMARY["gemm"]).hash
        != found["gemm"].schedule_hash
    )
    expected = _write_settled_fixture(tmp_path, other)
    report = export.export_best(store, store.root, tmp_path / "generated")
    pid = problem_id(PRIMARY["gemm"])
    assert report["source"] == "settled"
    assert report["exported"] == [f"{pid}.cc"]
    assert set(report["skipped"]) == {"gemm_mlp", "attention", "moe"}
    kernel = export.read_exported(tmp_path / "generated" / f"{pid}.cc")
    assert kernel.schedule_hash == expected != found["gemm"].schedule_hash


def test_export_without_settled_falls_back(store, tmp_path):
    report = export.export_best(store, store.root, tmp_path / "generated")
    assert report["source"] == "search"
