"""Settled headline values, best-known kernels and the re-measured verdict.

Fake window files and a fake store: no kernel is timed. One test reads the committed results.
"""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from kernelforge.evaluator.store import MeasurementStore
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.report import settled
from kernelforge.schedule.space import freeze, load_frozen
from search_fakes import record

PID = problem_id(PRIMARY["gemm"])
REPO = Path(__file__).resolve().parents[2]


def h(letter: str) -> str:
    return letter * 64


def entry(eid: str, schedule_hash: str, median_ns: int, quiet: bool = True) -> dict:
    return {
        "id": eid,
        "problem_key": "gemm",
        "problem_id": PID,
        "kind": "gemm",
        "schedule_hash": schedule_hash,
        "roles": ["best"],
        "median_ns": median_ns,
        "cv": 0.01,
        "quiet": quiet,
    }


def write_windows(tmp_path: Path, per_window: list[list[dict]]) -> list[Path]:
    paths = []
    for index, entries in enumerate(per_window, start=1):
        path = tmp_path / f"window-{index}.json"
        path.write_text(
            json.dumps({"window_id": f"w{index}", "window_index": index, "entries": entries}),
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def three(eid: str, schedule_hash: str, medians: tuple[int, int, int]) -> list[list[dict]]:
    return [[entry(eid, schedule_hash, m)] for m in medians]


def test_value_is_median_of_window_medians(tmp_path):
    windows = write_windows(tmp_path, three("gemm-a", h("a"), (30, 50, 40)))
    values, left_out = settled.headline_values(windows)
    assert left_out == {}
    assert values["gemm-a"]["window_medians_ns"] == [30, 50, 40]
    assert values["gemm-a"]["value_ns"] == 40
    assert values["gemm-a"]["schedule_hash"] == h("a")
    assert values["gemm-a"]["problem_key"] == "gemm"


def test_entry_noisy_in_one_window_is_left_out(tmp_path):
    per_window = [
        [entry("gemm-a", h("a"), 30), entry("gemm-b", h("b"), 31)],
        [entry("gemm-a", h("a"), 30), entry("gemm-b", h("b"), 31, quiet=False)],
        [entry("gemm-a", h("a"), 30), entry("gemm-b", h("b"), 31)],
    ]
    values, left_out = settled.headline_values(write_windows(tmp_path, per_window))
    assert "gemm-b" not in values
    assert "window 2" in left_out["gemm-b"]
    assert "gemm-a" in values


def test_entry_missing_from_a_window_is_left_out(tmp_path):
    per_window = [[entry("gemm-a", h("a"), 30)], [], [entry("gemm-a", h("a"), 30)]]
    values, left_out = settled.headline_values(write_windows(tmp_path, per_window))
    assert values == {}
    assert "window 2" in left_out["gemm-a"]


def test_best_is_lowest_value_ties_to_lower_hash(tmp_path):
    per_window = [
        [entry("gemm-a", h("b"), 30), entry("gemm-b", h("a"), 30), entry("gemm-c", h("c"), 31)]
        for _ in range(3)
    ]
    values, _ = settled.headline_values(write_windows(tmp_path, per_window))
    assert settled.settled_best(values) == {"gemm": "gemm-b"}


def make_root(tmp_path: Path) -> tuple[Path, MeasurementStore]:
    root = tmp_path / "repo"
    root.mkdir()
    freeze("gemm", root)
    return root, MeasurementStore(root)


def write_log(root: Path, run_id: str, method: str, hashes: list[str | None], **extra) -> None:
    directory = root / "results" / "search" / PID
    directory.mkdir(parents=True, exist_ok=True)
    header = {
        "run_id": run_id,
        "method": method,
        "problem_id": PID,
        "kind": "gemm",
        "seed": 0,
        "model": extra.pop("model", None),
        "fixed": {},
        "space_hash": load_frozen("gemm", root)["space_hash"],
        **extra,
    }
    lines = [json.dumps(header)]
    for index, schedule_hash in enumerate(hashes):
        lines.append(
            json.dumps(
                {
                    "index": index,
                    "raw": None,
                    "status": "ok" if schedule_hash else "invalid",
                    "schedule_hash": schedule_hash,
                    "median_ns": None,
                    "record_id": None,
                    "meta": {},
                }
            )
        )
    (directory / f"{run_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def listed_values(tmp_path: Path) -> dict:
    # a is the best at 1000 ns; b re-measures at 1040 (inside 1.05 x 1000)
    per_window = [[entry("gemm-a", h("a"), 1000), entry("gemm-b", h("b"), 1040)]] * 3
    values, _ = settled.headline_values(write_windows(tmp_path, per_window))
    return values


def test_trial_without_search_record_takes_headline_value(tmp_path):
    root, store = make_root(tmp_path)
    values = listed_values(tmp_path)
    write_log(root, "random-gemm-s0", "random", [h("b")])
    out = settled.remeasured_ttw(store, root, values, "gemm")
    assert out["best_ns"] == 1000
    assert out["runs"] == {"random-gemm-s0": 1}


def test_remeasured_ttw_uses_headline_values_and_settled_best(tmp_path):
    root, store = make_root(tmp_path)
    values = listed_values(tmp_path)
    store.append(record(PID, h("a"), 1500))
    store.append(record(PID, h("b"), 2000))  # its search value is slow; the headline value counts
    store.append(replace(record(PID, h("b"), 1040), record_id="hb", headline=True))
    store.append(record(PID, h("c"), 5000))
    store.append(record(PID, h("d"), 1200))
    write_log(root, "random-gemm-s0", "random", [h("c"), h("b"), h("a")])
    write_log(root, "random-gemm-s1", "random", [h("c"), h("d"), None])
    write_log(root, "random-gemm-s2", "random", [h("c"), h("a")])
    out = settled.remeasured_ttw(store, root, values, "gemm")
    assert out["best_ns"] == 1000
    assert out["line_ns"] == pytest.approx(1050)
    # s0: b at trial 2 (1040); s1: d keeps its search value 1200, never inside 1050; s2: a at 2
    assert out["runs"] == {"random-gemm-s0": 2, "random-gemm-s1": 101, "random-gemm-s2": 2}
    assert out["verdict"] == {}


def test_verdict_by_model(tmp_path):
    root, store = make_root(tmp_path)
    values = listed_values(tmp_path)
    store.append(record(PID, h("c"), 5000))
    for seed in range(3):
        write_log(root, f"random-gemm-s{seed}", "random", [h("c")] * 3)
        write_log(root, f"cost-gemm-s{seed}", "cost", [h("c")] * 3, seed=seed)
        write_log(root, f"agent-gemm-m1-r{seed}", "agent", [h("c"), h("a")], model="m1")
        write_log(root, f"agent-gemm-m2-r{seed}", "agent", [h("c")] * 2, model="m2")
    out = settled.remeasured_ttw(store, root, values, "gemm")
    assert out["verdict"]["m1"]["helped"] is True
    assert out["verdict"]["m2"]["helped"] is False
    assert all("pass" in r or "fail" in r for r in out["verdict"]["m1"]["reasons"])


def test_write_settled_matches_committed_windows(tmp_path):
    needed = [REPO / "results" / "headline" / f"window-{i}.json" for i in (1, 2, 3)]
    if not all(p.is_file() for p in needed):
        pytest.skip("the headline windows are not committed")
    for name in ("headline", "search", "measurements", "space"):
        shutil.copytree(REPO / "results" / name, tmp_path / "results" / name)
    data = json.loads(settled.write_settled(tmp_path).read_text(encoding="utf-8"))
    assert data["best"]["gemm"] == "gemm-e0ac2b47be16"
    assert data["best"]["gemm_mlp"] == "gemm_mlp-0f089d8bc971"
    assert data["best"]["attention"] == "attention-738846ec72c7"
    assert data["best"]["moe"] == "moe-abd43fb1b14e"
    assert data["fusion"]["gemm_mlp"] == {
        "fused": "gemm_mlp-721749e8feb9",
        "unfused": "gemm_mlp-0f089d8bc971",
    }
    verdict = data["verdict"]["gemm"]["remeasured"]["verdict"]
    assert verdict["kimi-k3.1-pro"]["helped"] is True
    assert verdict["deepseek-v4-pro-0813"]["helped"] is True
    assert verdict["qwen3.8-max"]["helped"] is False
    assert data["verdict"]["gemm"]["search_only"]
    assert abs(data["entries"]["gemm-7a66d0e243c4"]["search_ns"] - 55.70e6) < 0.01e6
    assert abs(data["entries"]["gemm-e0ac2b47be16"]["search_ns"] - 36.118e6) < 0.01e6
    assert abs(data["entries"]["gemm-e0ac2b47be16"]["gflops"] - 17179869184 / 39922354) < 0.5
    variants = data["baselines"]["gemm-2048x2048x2048-none-t8"]["variants"]
    assert [v["label"] for v in variants.values()] == ["torch.mm"]


def test_same_hash_in_another_problem_does_not_change_the_value(tmp_path):
    root, store = make_root(tmp_path)
    other = {**entry("gemm_x-a", h("b"), 100), "problem_key": "gemm_x", "problem_id": "gemm-other"}
    per_window = [[entry("gemm-a", h("a"), 1000), entry("gemm-b", h("b"), 1200), other]] * 3
    values, _ = settled.headline_values(write_windows(tmp_path, per_window))
    write_log(root, "random-gemm-s0", "random", [h("b")])
    out = settled.remeasured_ttw(store, root, values, "gemm")
    # b is 1200 ns here, outside 1.05 x 1000; the other problem's 100 ns must not leak in
    assert out["runs"] == {"random-gemm-s0": 101}
    assert out["best_ns"] == 1000


def baseline(variants: dict, threads: int = 8, quiet: bool = True, pid: str = "p") -> dict:
    return {
        "problem_id": pid,
        "threads": threads,
        "quiet": quiet,
        "labels": {name: f"torch.{name}" for name in variants},
        "variants": variants,
    }


def write_baseline_windows(tmp_path: Path, per_window: list[list[dict]]) -> list[Path]:
    paths = []
    for index, items in enumerate(per_window, start=1):
        path = tmp_path / f"window-{index}.json"
        path.write_text(
            json.dumps({"window_id": f"w{index}", "window_index": index, "baselines": items}),
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def test_baseline_value_is_median_of_window_medians(tmp_path):
    windows = write_baseline_windows(
        tmp_path, [[baseline({"mm": {"median_ns": m}})] for m in (30, 50, 40)]
    )
    values, left_out = settled.baseline_values(windows)
    assert left_out == {}
    item = values["p-t8"]
    assert (item["problem_id"], item["threads"]) == ("p", 8)
    assert item["variants"]["mm"] == {
        "label": "torch.mm",
        "window_medians_ns": [30, 50, 40],
        "value_ns": 40,
    }


def test_baseline_reads_int_and_dict_variants(tmp_path):
    per_window = [
        [baseline({"mm": 30})],
        [baseline({"mm": {"median_ns": 50, "cv": 0.1}})],
        [baseline({"mm": 40})],
    ]
    values, _ = settled.baseline_values(write_baseline_windows(tmp_path, per_window))
    assert values["p-t8"]["variants"]["mm"]["window_medians_ns"] == [30, 50, 40]


def test_baseline_not_quiet_in_a_window_is_left_out(tmp_path):
    per_window = [
        [baseline({"mm": 30})],
        [baseline({"mm": 30}, quiet=False)],
        [baseline({"mm": 30})],
    ]
    values, left_out = settled.baseline_values(write_baseline_windows(tmp_path, per_window))
    assert values == {}
    assert "window 2" in left_out["baseline:p-t8"]


def test_baseline_missing_from_a_window_is_left_out(tmp_path):
    per_window = [[baseline({"mm": 30})], [], [baseline({"mm": 30})]]
    values, left_out = settled.baseline_values(write_baseline_windows(tmp_path, per_window))
    assert values == {}
    assert "absent from window 2" in left_out["baseline:p-t8"]


def test_entries_carry_search_ns(tmp_path):
    root, store = make_root(tmp_path)
    store.append(record(PID, h("a"), 1500))
    store.append(replace(record(PID, h("b"), 1040), record_id="hb", headline=True))
    per_window = [[entry("gemm-a", h("a"), 1000), entry("gemm-b", h("b"), 1040)]] * 3
    values, _ = settled.headline_values(write_windows(tmp_path, per_window))
    settled.add_search_values(store, values)
    assert values["gemm-a"]["search_ns"] == 1500
    assert values["gemm-b"]["search_ns"] is None


def test_entries_carry_flops_and_gflops(tmp_path):
    def with_flops(item: dict, flops: float | None) -> dict:
        rounds = [] if flops is None else [{"round": r, "flops": flops} for r in (1, 2, 3)]
        return {**item, "rounds": rounds}

    per_window = [
        [
            with_flops(entry("gemm-a", h("a"), 1000), 4000.0),
            with_flops(entry("gemm-b", h("b"), 2000), None),
        ]
    ] * 3
    values, _ = settled.headline_values(write_windows(tmp_path, per_window))
    assert values["gemm-a"]["flops"] == 4000.0
    assert values["gemm-a"]["gflops"] == 4000.0 / 1000
    assert values["gemm-b"]["flops"] is None
    assert values["gemm-b"]["gflops"] is None


def test_load_settled_absent_is_none(tmp_path):
    assert settled.load_settled(tmp_path) is None


def test_load_settled_missing_key_names_it(tmp_path):
    path = tmp_path / settled.SETTLED_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"windows": [], "entries": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"settled\.json.*best"):
        settled.load_settled(tmp_path)


def test_load_settled_returns_the_document(tmp_path):
    doc = {k: {} for k in ("best", "entries", "fusion", "spread", "verdict", "windows")}
    path = tmp_path / settled.SETTLED_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert settled.load_settled(tmp_path) == doc


def test_committed_settled_json_is_reproducible(tmp_path):
    needed = [REPO / "results" / "headline" / f"window-{i}.json" for i in (1, 2, 3)]
    if not all(p.is_file() for p in needed):
        pytest.skip("the headline windows are not committed")
    shutil.copytree(REPO / "results", tmp_path / "results")
    written = settled.write_settled(tmp_path)
    committed = REPO / "results" / "headline" / "settled.json"
    assert written.read_bytes() == committed.read_bytes()
