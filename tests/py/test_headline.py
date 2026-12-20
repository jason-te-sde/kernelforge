"""The headline run: its preconditions, its record and its reproducibility figures.

Everything here uses fakes: no kernel is timed.
"""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernelforge import headline
from kernelforge.evaluator.load import LoadSnapshot, QuietThresholds
from kernelforge.evaluator.store import (
    DirtyTreeError,
    MeasurementKey,
    MeasurementRecord,
    MeasurementStore,
)
from kernelforge.evaluator.window import close_window, open_window
from kernelforge.problems import PRIMARY, SUPPLEMENTARY, problem_id
from kernelforge.schedule.space import freeze
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.random_search import RandomSearch
from kernelforge.search.runner import RunSpec, run_search
from search_fakes import FakeEvaluator

QUIET = LoadSnapshot(0.1, 0.5, 0, "normal", True, False, "nominal")


@pytest.fixture(autouse=True)
def cache(monkeypatch, tmp_path):
    monkeypatch.setenv("KF_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("KF_WINDOW_NOTE_DIR", raising=False)


def git_repo(path: Path, *, dirty: bool) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for command in (
        ["init", "-q"],
        ["config", "user.name", "t"],
        ["config", "user.email", "t@example.invalid"],
    ):
        subprocess.run(["git", "-C", str(path), *command], check=True)
    (path / "a.txt").write_text("a\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "init"], check=True)
    if dirty:
        (path / "a.txt").write_text("changed\n", encoding="utf-8")
    return path


def test_headline_requires_window(tmp_path):
    root = git_repo(tmp_path / "repo", dirty=False)
    with pytest.raises(headline.WindowRequired, match="kf window open"):
        headline.run_headline(1, root=root, evaluator=object())
    assert not (root / "results" / "headline").exists()


def test_headline_refuses_dirty_tree(tmp_path):
    root = git_repo(tmp_path / "repo", dirty=True)
    open_window(1.0)
    try:
        with pytest.raises(DirtyTreeError, match="clean working tree"):
            headline.run_headline(1, root=root, evaluator=object())
    finally:
        close_window()
    assert not (root / "results" / "headline").exists()


def test_headline_window_index_is_one_to_three(tmp_path):
    root = git_repo(tmp_path / "repo", dirty=False)
    for bad in (0, 4):
        with pytest.raises(ValueError, match="window index"):
            headline.run_headline(bad, root=root, evaluator=object())


def window_file(path: Path, medians: list[int], cv: float = 0.01, kernel: str = "k") -> Path:
    path.write_text(
        json.dumps(
            {
                "entries": [
                    {"id": kernel, "median_ns": m, "cv": cv, "quiet": True} for m in medians[:1]
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def test_reproducibility_math(tmp_path):
    windows = [
        window_file(tmp_path / f"w{i}.json", [m], cv=0.01 * (i + 1))
        for i, m in enumerate((100, 102, 101))
    ]
    result = headline.reproducibility(windows)
    kernel = result["k"]
    assert kernel["between_window_spread"] == pytest.approx(0.0198, abs=1e-4)
    assert kernel["medians_ns"] == [100, 102, 101]
    assert kernel["within_window_cv"] == pytest.approx([0.01, 0.02, 0.03])
    assert kernel["windows"] == 3


def test_reproducibility_with_one_window_has_no_spread(tmp_path):
    result = headline.reproducibility([window_file(tmp_path / "w.json", [100])])
    assert result["k"]["between_window_spread"] is None


def test_reproducibility_ignores_non_quiet_entries(tmp_path):
    first = window_file(tmp_path / "a.json", [100])
    second = tmp_path / "b.json"
    second.write_text(
        json.dumps({"entries": [{"id": "k", "median_ns": 900, "cv": 0.5, "quiet": False}]}),
        encoding="utf-8",
    )
    assert headline.reproducibility([first, second])["k"]["windows"] == 1


# --- A whole run on fakes ------------------------------------------------------------------


class HeadlineFake:
    """An evaluator that records each call and stores a quiet record with samples."""

    def __init__(self, store: MeasurementStore) -> None:
        self.store = store
        self.calls: list[tuple[str, dict]] = []
        self.timing: dict = {}
        self.thresholds = QuietThresholds()
        self.flags = SimpleNamespace(cxx="c++", flags=("-O3",), repo="")
        self.sampler = SimpleNamespace(snapshot=lambda window_s=10.0: QUIET)

    def quiet_snapshot(self):
        return QUIET

    def evaluate(self, vs, **kwargs):
        pid = problem_id(vs.problem)
        self.calls.append((vs.hash, kwargs))
        base = 1000 + int(vs.hash[:4], 16) % 500
        samples = [base + i for i in range(30)]
        rec = MeasurementRecord(
            record_id=f"r{len(self.calls)}",
            key=MeasurementKey(pid, vs.hash, "1", "kh", "clang", "fh"),
            schedule=vs.schedule.model_dump(),
            status="ok",
            verdict={},
            timing={"median_ns": base + 15, "samples_ns": samples, "cv": 0.01, "truncated": False},
            gflops=2.0,
            workspace_bytes=64,
            load=QUIET,
            quiet=True,
            window_id="w",
            headline=True,
            repo_commit="abc",
            tree_dirty=False,
            measured_at="2026-12-20T00:00:00Z",
        )
        self.store.append(rec)
        return SimpleNamespace(
            status="ok",
            median_ns=rec.median_ns,
            record_id=rec.record_id,
            quiet=True,
            truncated=False,
        )


@pytest.fixture
def prepared(tmp_path):
    root = git_repo(tmp_path / "repo", dirty=False)
    freeze("gemm", root)
    store = MeasurementStore(root)
    pid = problem_id(PRIMARY["gemm"])
    for seed in (0, 1):
        run_search(
            RunSpec(f"random-gemm-s{seed}", "random", "gemm", seed, None, 12),
            RandomSearch("gemm"),
            FakeEvaluator(store),
            root / "results" / "search" / pid,
        )
    commit_all(root, "search results")
    headline.write_plan(root, store)
    commit_all(root, "headline plan")
    return root, store


def commit_all(root: Path, message: str) -> None:
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", message], check=True)


def fake_baseline(problem, threads):
    return {"problem_id": problem_id(problem), "threads": threads, "variants": {}}


def run_fake(root, store, window=1, evaluator=None, **overrides):
    evaluator = evaluator if evaluator is not None else HeadlineFake(store)
    determinism_calls: list[str] = []

    def determinism(entry):
        determinism_calls.append(entry.id)
        return {"id": entry.id, "runs": 3, "identical": True}

    open_window(1.0)
    try:
        path = headline.run_headline(
            window,
            root=root,
            store=store,
            evaluator=evaluator,
            baseline=overrides.pop("baseline", fake_baseline),
            determinism=overrides.pop("determinism", determinism),
            machine=lambda: {"chip": "fake"},
            **overrides,
        )
    finally:
        close_window()
    return path, evaluator, determinism_calls


def test_run_headline_times_every_entry_in_three_interleaved_rounds(prepared):
    root, store = prepared
    # The plan is made before the run: the run's own records become the effective ones.
    entries, _ = headline.plan_entries(store, root)
    path, evaluator, determinism_calls = run_fake(root, store)
    assert path == root / "results" / "headline" / "window-1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    gemm = [e.schedule_hash for e in entries if e.problem_key == "gemm"]
    assert len(gemm) >= 5
    # Rounds: the whole list in a fixed order, three times over.
    assert [h for h, _ in evaluator.calls] == gemm * 3
    assert all(
        kwargs == {"truncate": False, "headline": True, "force_remeasure": True}
        for _, kwargs in evaluator.calls
    )
    assert evaluator.timing == {"min_repeats": 30, "min_seconds": 0.5, "max_repeats": 200}
    entry = data["entries"][0]
    assert entry["roles"][0] == "best" and entry["quiet"] is True
    assert len(entry["rounds"]) == 3
    assert entry["median_ns"] is not None and entry["cv"] > 0
    assert entry["repeats"] == 90  # the median is over all samples of the three rounds
    assert data["machine"] == {"chip": "fake"}
    assert data["window_index"] == 1 and data["protocol"]["rounds"] == 3
    assert "attention" in data["skipped"]
    assert entry["rounds"][0]["load"] == asdict(QUIET)
    assert determinism_calls == [entry["id"]]  # only the best kernel of gemm is a "best"


def test_run_headline_runs_the_baselines_on_one_and_eight_threads(prepared):
    root, store = prepared
    seen = []

    def baseline(problem, threads):
        seen.append((problem_id(problem), threads))
        return fake_baseline(problem, threads)

    path, _, _ = run_fake(root, store, baseline=baseline)
    expected = [
        (problem_id(p), t) for p in (*PRIMARY.values(), *SUPPLEMENTARY.values()) for t in (1, 8)
    ]
    assert seen == expected
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [(b["problem_id"], b["threads"]) for b in data["baselines"]] == expected
    assert all(b["quiet"] is True for b in data["baselines"])


def test_a_determinism_failure_stops_the_window_and_writes_nothing(prepared):
    root, store = prepared

    def broken(entry):
        raise headline.DeterminismError(f"{entry.id}: outputs differ")

    with pytest.raises(headline.DeterminismError, match="outputs differ"):
        run_fake(root, store, determinism=broken)
    assert not (root / "results" / "headline" / "window-1.json").exists()


def test_an_existing_window_file_is_never_overwritten(prepared):
    root, store = prepared
    run_fake(root, store)
    with pytest.raises(ValueError, match="already exists"):
        run_fake(root, store)


def test_a_failed_kernel_stops_the_window(prepared):
    root, store = prepared

    class Failing(HeadlineFake):
        def evaluate(self, vs, **kwargs):
            result = super().evaluate(vs, **kwargs)
            return SimpleNamespace(**{**vars(result), "status": "incorrect"})

    open_window(1.0)
    try:
        with pytest.raises(headline.HeadlineFailure, match="incorrect"):
            headline.run_headline(
                1,
                root=root,
                store=store,
                evaluator=Failing(store),
                baseline=fake_baseline,
                determinism=lambda e: {},
                machine=lambda: {},
            )
    finally:
        close_window()


def test_the_window_file_holds_no_absolute_path(prepared):
    root, store = prepared
    path, _, _ = run_fake(root, store)
    text = path.read_text(encoding="utf-8")
    for prefix in ("/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"):
        assert prefix not in text


def test_identical_outputs_compare_bytewise(tmp_path):
    for name, content in (("a", b"1"), ("b", b"1"), ("c", b"2")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "out.npy").write_bytes(content)
    assert headline.outputs_identical([tmp_path / "a", tmp_path / "b"])
    assert not headline.outputs_identical([tmp_path / "a", tmp_path / "c"])
    (tmp_path / "b" / "extra.npy").write_bytes(b"x")
    assert not headline.outputs_identical([tmp_path / "a", tmp_path / "b"])


def test_check_determinism_runs_a_real_kernel_three_times(bench_exe, kernel_cache):
    from conftest import GOOD_RAW
    from kernelforge.codegen.compile import default_flags
    from kernelforge.paths import repo_root
    from kernelforge.problems import GemmProblem

    evaluator = SimpleNamespace(
        cache=kernel_cache,
        flags=default_flags(repo_root()),
        bench_exe=bench_exe,
        seed=1,
        repo_root=repo_root(),
    )
    entry = SimpleNamespace(id="gemm-small", raw=GOOD_RAW, problem=GemmProblem(64, 64, 64, "none"))
    result = headline.check_determinism(evaluator, entry)
    assert result == {"id": "gemm-small", "runs": 3, "identical": True, "files": result["files"]}
    assert result["files"] >= 1


def test_run_baselines_writes_one_file_per_problem_and_thread_count(tmp_path):
    root = git_repo(tmp_path / "repo", dirty=False)
    evaluator = HeadlineFake(MeasurementStore(root))
    problems = {"gemm": PRIMARY["gemm"], "moe": PRIMARY["moe"]}
    written = headline.run_baselines(
        problems,
        (1, 8),
        tmp_path / "out",
        evaluator=evaluator,
        baseline=fake_baseline,
        machine=lambda: {"chip": "fake"},
    )
    assert [p.name for p in written] == [
        f"{problem_id(p)}-t{t}.json" for p in problems.values() for t in (1, 8)
    ]
    data = json.loads(written[0].read_text(encoding="utf-8"))
    assert data["threads"] == 1 and data["quiet"] is True and data["machine"] == {"chip": "fake"}
    assert data["load"] == asdict(QUIET)


def test_a_round_that_was_not_quiet_never_enters_the_entry_figures(prepared):
    root, store = prepared

    class Noisy(HeadlineFake):
        def evaluate(self, vs, **kwargs):
            result = super().evaluate(vs, **kwargs)
            if [h for h, _ in self.calls].count(vs.hash) == 3:  # the third round of the entry
                rec = self.store.by_record_id(problem_id(vs.problem), result.record_id)
                object.__setattr__(rec, "quiet", False)
            return result

    open_window(1.0)
    try:
        path = headline.run_headline(
            1,
            root=root,
            store=store,
            evaluator=Noisy(store),
            baseline=fake_baseline,
            determinism=lambda e: {},
            machine=lambda: {},
        )
    finally:
        close_window()
    first = json.loads(path.read_text(encoding="utf-8"))["entries"][0]
    assert first["quiet"] is False
    assert [r["quiet"] for r in first["rounds"]] == [True, True, False]
    assert first["repeats"] == 60  # the 30 samples of the noisy round are left out


# --- The plan: one list for all three windows ------------------------------------------------


def test_the_plan_holds_the_planned_list_and_loads_back(prepared):
    root, store = prepared
    entries, skipped = headline.plan_entries(store, root)
    loaded, loaded_skipped = headline.load_plan(root)
    assert loaded == entries and loaded_skipped == skipped
    data = json.loads((root / "results" / "headline" / "plan.json").read_text(encoding="utf-8"))
    assert [e["id"] for e in data["entries"]] == [e.id for e in entries]
    assert data["entries"][0]["roles"][0] == "best"
    assert data["entries"][0]["schedule"] == entries[0].raw


def test_the_plan_is_never_remade(prepared):
    root, store = prepared
    with pytest.raises(ValueError, match="never remade"):
        headline.write_plan(root, store)


def test_no_plan_is_made_after_a_headline_record(prepared):
    root, store = prepared
    (root / "results" / "headline" / "plan.json").unlink()
    entries, _ = headline.plan_entries(store, root)
    HeadlineFake(store).evaluate(validate_schedule(entries[0].raw, entries[0].problem))
    with pytest.raises(ValueError, match="before the first headline"):
        headline.write_plan(root, store)


def test_a_window_without_a_plan_measures_nothing(prepared):
    root, store = prepared
    (root / "results" / "headline" / "plan.json").unlink()
    commit_all(root, "drop the plan")
    evaluator = HeadlineFake(store)
    with pytest.raises(ValueError, match="kf headline --plan"):
        run_fake(root, store, evaluator=evaluator)
    assert evaluator.calls == []


def test_an_uncommitted_plan_makes_the_tree_dirty(prepared):
    root, store = prepared
    plan = root / "results" / "headline" / "plan.json"
    plan.write_text(plan.read_text(encoding="utf-8") + " ", encoding="utf-8")
    evaluator = HeadlineFake(store)
    with pytest.raises(DirtyTreeError, match="clean working tree"):
        run_fake(root, store, evaluator=evaluator)
    assert evaluator.calls == []


def test_a_planned_schedule_that_does_not_match_its_hash_is_refused(prepared):
    root, _ = prepared
    plan = root / "results" / "headline" / "plan.json"
    data = json.loads(plan.read_text(encoding="utf-8"))
    data["entries"][0]["schedule_hash"] = "0" * 64
    plan.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="does not hash to"):
        headline.load_plan(root)


def test_every_window_times_the_planned_list_after_the_ranking_moves(prepared):
    root, store = prepared
    planned, _ = headline.load_plan(root)
    best = planned[0].schedule_hash

    class SlowBest(HeadlineFake):
        """Window 1 finds the planned best much slower than its search value."""

        def evaluate(self, vs, **kwargs):
            result = super().evaluate(vs, **kwargs)
            if vs.hash == best:
                rec = self.store.by_record_id(problem_id(vs.problem), result.record_id)
                object.__setattr__(rec, "timing", {**rec.timing, "median_ns": 10**9})
            return result

    _, first, _ = run_fake(root, store, window=1, evaluator=SlowBest(store))
    # Ranked again from the store, the list no longer moves: the ranking ignores headline records.
    replanned, _ = headline.plan_entries(store, root)
    assert [e.id for e in replanned] == [e.id for e in planned]
    _, second, _ = run_fake(root, store, window=2)
    _, third, _ = run_fake(root, store, window=3)
    assert [h for h, _ in second.calls] == [h for h, _ in first.calls]
    assert [h for h, _ in third.calls] == [h for h, _ in first.calls]
