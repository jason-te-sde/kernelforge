import json
from pathlib import Path

from kernelforge.report import readme_numbers


def results(tmp_path: Path) -> Path:
    root = tmp_path / "results"
    (root / "headline").mkdir(parents=True)
    (root / "headline" / "w.json").write_text(
        json.dumps({"best": {"median_ns": 55696750, "gflops": 308.4567}, "list": [{"x": 2.5}]}),
        encoding="utf-8",
    )
    return root


def readme(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "README.md"
    path.write_text(body, encoding="utf-8")
    return path


def test_readme_numbers_passes_on_match(tmp_path: Path):
    root = results(tmp_path)
    text = (
        "GEMM: <!-- results:headline/w.json#best.gflops round=1 -->308.5<!-- /results --> "
        "GFLOP/s, "
        "<!-- results:headline/w.json#best.median_ns round=2 scale=1e-6 -->55.70<!-- /results -->"
        " ms, "
        "<!-- results:headline/w.json#list.0.x round=0 -->2<!-- /results -->. "
        "Unmarked numbers like 42 are not checked.\n"
    )
    assert readme_numbers.check(readme(tmp_path, text), root) == []


def test_readme_numbers_detects_mismatch(tmp_path: Path):
    root = results(tmp_path)
    text = "<!-- results:headline/w.json#best.gflops round=1 -->309.5<!-- /results -->\n"
    problems = readme_numbers.check(readme(tmp_path, text), root)
    assert len(problems) == 1
    assert "309.5" in problems[0] and "308.5" in problems[0]
    assert "README.md:1" in problems[0]


def test_readme_numbers_reports_missing_files_keys_and_broken_spans(tmp_path: Path):
    root = results(tmp_path)
    text = (
        "<!-- results:headline/none.json#a round=1 -->1.0<!-- /results -->\n"
        "<!-- results:headline/w.json#best.nope round=1 -->1.0<!-- /results -->\n"
        "<!-- results:headline/w.json#best.gflops round=1 -->308.5\n"
        "<!-- results:headline/w.json#best.gflops -->308.5<!-- /results -->\n"
        "<!-- results:headline/w.json#best.gflops round=1 -->abc<!-- /results -->\n"
    )
    problems = readme_numbers.check(readme(tmp_path, text), root)
    assert len(problems) == 5
    assert "does not exist" in problems[0]
    assert "no key" in problems[1]
    assert "never closed" in problems[2]
    assert "round=" in problems[3]
    assert "not a number" in problems[4]


def test_readme_numbers_rejects_paths_outside_the_results_root(tmp_path: Path):
    root = results(tmp_path)
    (tmp_path / "secret.json").write_text("{}", encoding="utf-8")
    text = "<!-- results:../secret.json#a round=0 -->1<!-- /results -->\n"
    problems = readme_numbers.check(readme(tmp_path, text), root)
    assert len(problems) == 1 and "outside" in problems[0]


def test_thousands_separators_are_ignored(tmp_path: Path):
    root = results(tmp_path)
    text = "<!-- results:headline/w.json#best.median_ns round=0 -->55,696,750<!-- /results -->\n"
    assert readme_numbers.check(readme(tmp_path, text), root) == []


def test_the_committed_readme_matches_the_committed_results():
    from kernelforge import paths

    root = paths.repo_root()
    assert readme_numbers.check(root / "README.md", root / "results") == []
