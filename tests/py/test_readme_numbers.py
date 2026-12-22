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
        "Unmarked numbers without a unit, like 42, are not checked.\n"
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


def test_the_committed_results_doc_matches_the_committed_results():
    from kernelforge import paths

    root = paths.repo_root()
    assert readme_numbers.check(root / "docs" / "results.md", root / "results", True) == []


def test_a_number_with_a_unit_outside_a_span_is_a_mismatch(tmp_path: Path):
    root = results(tmp_path)
    for text in (
        "It runs at 308 GFLOP/s.",
        "Takes 55.7 ms.",
        "Uses 12 GB/s",
        "A 3.2x speedup.",
        "About 40% of peak.",
        "In 900 ns",
        "2 µs",
        "5 s total",
    ):
        problems = readme_numbers.check(readme(tmp_path, text + "\n"), root)
        assert len(problems) == 1 and "outside a results span" in problems[0], text


def test_numbers_without_a_unit_and_shapes_are_not_results(tmp_path: Path):
    root = results(tmp_path)
    text = "Shapes like 2048x2048x2048, 8 cores, the year 2026, 10 seconds and 5.4 are fine.\n"
    assert readme_numbers.check(readme(tmp_path, text), root) == []


def test_not_a_result_spans_and_code_fences_are_exempt(tmp_path: Path):
    root = results(tmp_path)
    text = (
        "A <!-- not-a-result -->16 MB<!-- /not-a-result --> L2.\n"
        "```text\nprints 55 ms\n```\n"
        "<!-- results:headline/w.json#best.gflops round=1 -->308.5<!-- /results --> GFLOP/s\n"
    )
    assert readme_numbers.check(readme(tmp_path, text), root) == []


def test_zero_spans_fail_when_spans_are_required(tmp_path: Path):
    root = results(tmp_path)
    path = readme(tmp_path, "No numbers here.\n")
    assert readme_numbers.check(path, root) == []
    problems = readme_numbers.check(path, root, require_spans=True)
    assert len(problems) == 1 and "no results span" in problems[0]
    assert readme_numbers.main([str(path), str(root), "--require-spans"]) == 1
    assert readme_numbers.main([str(path), str(root)]) == 0
