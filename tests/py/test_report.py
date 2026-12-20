"""`kf report` renders committed results into a directory and measures nothing."""

import json
import shutil

from kernelforge import cli, paths
from kernelforge.headline import load_plan
from kernelforge.model.hardware import Hardware
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.report import build
from kernelforge.report.settled import load_settled

REAL = paths.repo_root()


def test_report_on_the_committed_results(tmp_path):
    """The expectations follow whatever results are committed, so a new summary never breaks it."""
    written = build.build_report(REAL, tmp_path / "out")
    names = {p.name for p in written}
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    analysed = [
        key
        for key, problem in PRIMARY.items()
        if (REAL / "results" / "search" / problem_id(problem) / "summary.json").is_file()
    ]
    assert "gemm" in analysed  # the GEMM search is committed
    assert "report.md" in names
    for key, problem in PRIMARY.items():
        heading = f"### {key} ({problem_id(problem)})"
        assert heading in text
        if key in analysed:
            assert f"search-{key}.svg" in names
        else:
            assert f"search-{key}.svg" not in names
    assert text.count("No analysed search results yet") == len(PRIMARY) - len(analysed)
    assert ("range restriction" in text) == bool(analysed)
    has_window = any((REAL / "results" / "headline").glob("window-*.json"))
    assert ("No headline window is committed yet" in text) == (not has_window)
    assert "/Users/" not in text and "/Volumes/" not in text


def test_kf_report_writes_into_the_directory_it_is_given(tmp_path, capsys):
    assert cli.main(["report", "--out", str(tmp_path / "r")]) == 0
    assert (tmp_path / "r" / "report.md").is_file()
    assert json.loads(capsys.readouterr().out)["wrote"]


def window(raw):
    def entry(key, roles, median, gflops, threads=8):
        return {
            "id": f"{key}-x",
            "problem_key": key,
            "roles": roles,
            "median_ns": median,
            "cv": 0.02,
            "gflops": gflops,
            "workspace_bytes": 0,
            "schedule_hash": "a" * 64,
            "schedule": {**raw, "threads": threads},
            "quiet": True,
        }

    return {"entries": [entry("gemm", ["best"], 55_000_000, 300.0)], "baselines": []}


def test_report_with_a_headline_window_draws_the_roofline(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(REAL / "results" / "hardware", root / "results" / "hardware")
    shutil.copytree(REAL / "results" / "space", root / "results" / "space")
    pid = problem_id(PRIMARY["gemm"])
    shutil.copytree(REAL / "results" / "search" / pid, root / "results" / "search" / pid)
    summary = json.loads((root / "results" / "search" / pid / "summary.json").read_text())
    trial = json.loads(
        next(root.glob(f"results/search/{pid}/random-gemm-s0.jsonl")).read_text().splitlines()[1]
    )
    (root / "results" / "headline").mkdir()
    (root / "results" / "headline" / "window-1.json").write_text(
        json.dumps(window(trial["raw"])), encoding="utf-8"
    )
    written = build.build_report(root, tmp_path / "out")
    assert "roofline.svg" in {p.name for p in written}
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "### Best kernels" in text and "### Reproducibility" in text
    assert summary["problem_id"] == pid


def test_roofline_points_use_modeled_intensity():
    hw = Hardware(peak_gflops={1: 100.0, 8: 550.0}, bw_gbps={"dram": {1: 59.0, 8: 64.0}})
    trial = json.loads(
        (REAL / "results" / "search" / problem_id(PRIMARY["gemm"]) / "random-gemm-s0.jsonl")
        .read_text()
        .splitlines()[1]
    )
    points = build.roofline_points(window(trial["raw"]), hw)
    assert len(points) == 1
    assert points[0].threads == 8 and points[0].achieved_gflops == 300.0
    assert points[0].ai > 1.0


def test_report_shows_settled_and_all_windows(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(REAL / "results" / "hardware", root / "results" / "hardware")
    headline = root / "results" / "headline"
    headline.mkdir(parents=True)
    for n in (1, 2, 3):
        (headline / f"window-{n}.json").write_text(
            json.dumps({"window_id": f"w{n}", "entries": [], "baselines": []}), encoding="utf-8"
        )
    shutil.copy(REAL / "results" / "headline" / "settled.json", headline / "settled.json")
    shutil.copy(REAL / "results" / "headline" / "plan.json", headline / "plan.json")
    settled = json.loads((headline / "settled.json").read_text(encoding="utf-8"))
    build.build_report(root, tmp_path / "out")
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    for n in (1, 2, 3):
        assert f"window-{n}.json" in text
    for entry_id in settled["best"].values():
        assert entry_id in text
    assert "### Settled values" in text
    assert "not exported" in text
    for model in settled["verdict"]["gemm"]["remeasured"]["verdict"]:
        assert model in text


def test_budget_gated_agent_rows_say_not_run(tmp_path):
    build.build_report(REAL, tmp_path / "out")
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    for key in ("attention", "moe"):
        pid = problem_id(PRIMARY[key])
        section = text.split(f"### {key} ({pid})", 1)[1].split("\n### ", 1)[0]
        section = section.split("\n## ", 1)[0]
        assert "not run: budget (docs/agent.md)" in section
        assert "No agent runs are recorded" not in section


def _section(text, heading):
    start = text.index(heading)
    end = text.find("\n### ", start + len(heading))
    return text[start : end if end != -1 else len(text)]


def test_report_tables_use_settled_values(tmp_path):
    build.build_report(REAL, tmp_path / "out")
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    best = _section(text, "### Best kernels")
    assert text.count("median of the three window medians") == 1
    assert text.index("median of the three window medians") < text.index("### Best kernels")
    assert "gemm_mlp-0f089d8bc971" in best and "attention-738846ec72c7" in best
    assert "gemm_mlp-75b4199cd26f" not in best
    assert "parent's planned best" in best
    against = _section(text, "### Against PyTorch")
    assert "gemm_mlp-75b4199cd26f" not in against
    fusion = _section(text, "### Fusion")
    assert "gemm_mlp-721749e8feb9" in fusion and "attention-593d326accc5" in fusion


def test_roofline_points_from_settled():
    hw = Hardware(peak_gflops={1: 100.0, 8: 550.0}, bw_gbps={"dram": {1: 59.0, 8: 64.0}})
    settled = load_settled(REAL)
    entries, _ = load_plan(REAL)
    points = build.roofline_points_from_settled(settled, entries, hw)
    best = settled["best"]
    expected = {
        f"{settled['entries'][eid]['problem_key']}": settled["entries"][eid]["gflops"]
        for eid in best.values()
        if settled["entries"][eid]["problem_key"] != "moe"
    }
    supplementary = [
        e for e in settled["entries"].values() if "parent_best" in e["roles"] and e["gflops"]
    ]
    by_name = {p.name.split(" (")[0]: p.achieved_gflops for p in points}
    for key, rate in expected.items():
        assert by_name[key] == rate
    assert len(points) == len(expected) + sum(
        1 for e in supplementary if e["problem_key"] != "moe_skew"
    )


def test_settled_verdict_heading_is_in_ms_and_only_gemm_has_a_table(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(REAL / "results" / "hardware", root / "results" / "hardware")
    headline = root / "results" / "headline"
    headline.mkdir(parents=True)
    for n in (1, 2, 3):
        (headline / f"window-{n}.json").write_text(
            json.dumps({"window_id": f"w{n}", "entries": [], "baselines": []}), encoding="utf-8"
        )
    for name in ("settled.json", "plan.json"):
        shutil.copy(REAL / "results" / "headline" / name, headline / name)
    build.build_report(root, tmp_path / "out")
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    verdict = text.split("#### Verdict", 1)[1].split("\n### ", 1)[0]
    headings = [line for line in verdict.splitlines() if line.startswith("**")]
    assert len(headings) == 4
    assert all("e+" not in line and ".000000" not in line for line in headings)
    assert all(" ns" not in line for line in headings)
    gemm = next(line for line in headings if line.startswith("**gemm**"))
    assert "41.92 ms" in gemm
    assert verdict.count("Re-measured:") == 1
    assert verdict.index("Re-measured:") > verdict.index("**gemm**")
    assert verdict.index("Re-measured:") < verdict.index("**gemm_mlp**")


def test_report_says_when_settled_json_is_missing(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(REAL / "results" / "hardware", root / "results" / "hardware")
    headline = root / "results" / "headline"
    headline.mkdir(parents=True)
    for n in (1, 2, 3):
        shutil.copy(REAL / "results" / "headline" / f"window-{n}.json", headline)
    shutil.copy(REAL / "results" / "headline" / "plan.json", headline / "plan.json")
    build.build_report(root, tmp_path / "out")
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    note = (
        "No settled values (results/headline/settled.json): "
        "the tables below use the latest window, window-3.json."
    )
    assert note in text
    shutil.copy(REAL / "results" / "headline" / "settled.json", headline / "settled.json")
    build.build_report(root, tmp_path / "out2")
    assert "No settled values" not in (tmp_path / "out2" / "report.md").read_text(encoding="utf-8")
