"""The settled headline values, the best-known kernels and the verdict on the re-measured values.

The pre-registered rule says the verdict uses the re-measured values (docs/search.md). Here that
means:

- A listed kernel's value is the median of its three window medians, and it is listed only when
  it was timed quietly in every window.
- The best known kernel of a problem is the listed kernel with the lowest value.
- A trial counts at the headline value of its schedule when the schedule is listed, and at its
  pre-headline search value otherwise: the latest quiet `ok` record of a key that is not a
  headline record, the lowest over the keys of the schedule.
- Trials-to-within-5% is then read against the best known value, and the unchanged
  `agent_helped` rule gives the verdict.

Nothing here times a kernel: it reads the windows, the search logs and the store.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kernelforge.evaluator.store import MeasurementRecord, MeasurementStore
from kernelforge.headline import RESULT_DIR, load_plan, reproducibility
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.search.analysis import NOT_REACHED, TOLERANCE, check_space, load_logs
from kernelforge.search.state import kind_of, problem_for_id
from kernelforge.search.verdict import agent_helped

SETTLED_FILE = RESULT_DIR / "settled.json"


def _flops(item: dict[str, Any]) -> float | None:
    """The FLOP count of the entry's problem, read from its rounds; None when they carry none."""
    for round_ in item.get("rounds") or []:
        if round_.get("flops") is not None:
            return float(round_["flops"])
    return None


def headline_values(windows: Sequence[Path]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The settled value of every kernel timed quietly in every window, and why the rest are out.

    The value is the median of the kernel's window medians, in window order.
    """
    loaded = [json.loads(Path(w).read_text(encoding="utf-8")) for w in windows]
    labels = [str(data.get("window_index", position)) for position, data in enumerate(loaded, 1)]
    meta: dict[str, dict[str, Any]] = {}
    medians: dict[str, dict[int, int]] = defaultdict(dict)
    noisy: dict[str, list[str]] = defaultdict(list)
    for position, data in enumerate(loaded):
        for item in data["entries"]:
            meta.setdefault(item["id"], item)
            if item.get("quiet") is True and item.get("median_ns") is not None:
                medians[item["id"]][position] = int(item["median_ns"])
            else:
                noisy[item["id"]].append(labels[position])
    values: dict[str, dict[str, Any]] = {}
    left_out: dict[str, str] = {}
    for eid, item in meta.items():
        if len(medians[eid]) == len(loaded):
            per_window = [medians[eid][position] for position in range(len(loaded))]
            flops = _flops(item)
            value_ns = int(statistics.median(per_window))
            values[eid] = {
                "problem_key": item["problem_key"],
                "problem_id": item["problem_id"],
                "schedule_hash": item["schedule_hash"],
                "roles": list(item["roles"]),
                "window_medians_ns": per_window,
                "value_ns": value_ns,
                "flops": flops,
                "gflops": None if flops is None else flops / value_ns,
            }
            continue
        missing = [labels[p] for p in range(len(loaded)) if p not in medians[eid]]
        absent = [lab for lab in missing if lab not in noisy[eid]]
        parts = []
        if noisy[eid]:
            parts.append("not quiet in window " + ", ".join(noisy[eid]))
        if absent:
            parts.append("absent from window " + ", ".join(absent))
        left_out[eid] = "; ".join(parts)
    return values, left_out


def _variant_median(value: Any) -> int | None:
    """A baseline variant is stored either as its median in ns or as a dict with `median_ns`."""
    raw = value.get("median_ns") if isinstance(value, dict) else value
    return None if raw is None else int(raw)


def baseline_values(windows: Sequence[Path]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The settled value of every PyTorch baseline timed quietly in every window.

    Keyed `<problem_id>-t<threads>`; each variant's value is the median of its window medians.
    A baseline that is absent or not quiet in a window is left out, keyed `baseline:<key>`.
    """
    loaded = [json.loads(Path(w).read_text(encoding="utf-8")) for w in windows]
    labels = [str(data.get("window_index", position)) for position, data in enumerate(loaded, 1)]
    meta: dict[str, dict[str, Any]] = {}
    seen: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    noisy: dict[str, list[str]] = defaultdict(list)
    for position, data in enumerate(loaded):
        for item in data.get("baselines", []):
            key = f"{item['problem_id']}-t{item['threads']}"
            meta.setdefault(key, item)
            if item.get("quiet") is True:
                seen[key][position] = item
            else:
                noisy[key].append(labels[position])
    values: dict[str, dict[str, Any]] = {}
    left_out: dict[str, str] = {}
    for key, item in meta.items():
        if len(seen[key]) == len(loaded):
            variants: dict[str, dict[str, Any]] = {}
            for name in item["variants"]:
                per_window = [
                    _variant_median(seen[key][p]["variants"].get(name)) for p in range(len(loaded))
                ]
                if any(m is None for m in per_window):
                    continue
                medians = [int(m) for m in per_window if m is not None]
                variants[name] = {
                    "label": item["labels"][name],
                    "window_medians_ns": medians,
                    "value_ns": int(statistics.median(medians)),
                }
            values[key] = {
                "problem_id": item["problem_id"],
                "threads": item["threads"],
                "variants": variants,
            }
            continue
        absent = [
            labels[p]
            for p in range(len(loaded))
            if p not in seen[key] and labels[p] not in noisy[key]
        ]
        parts = []
        if noisy[key]:
            parts.append("not quiet in window " + ", ".join(noisy[key]))
        if absent:
            parts.append("absent from window " + ", ".join(absent))
        left_out[f"baseline:{key}"] = "; ".join(parts)
    return values, left_out


def settled_best(values: dict[str, dict[str, Any]]) -> dict[str, str]:
    """The listed kernel with the lowest value of each problem key; ties go to the lower hash."""
    best: dict[str, tuple[int, str, str]] = {}
    for eid, item in values.items():
        rank = (item["value_ns"], item["schedule_hash"], eid)
        key = item["problem_key"]
        if key not in best or rank < best[key]:
            best[key] = rank
    return {key: rank[2] for key, rank in sorted(best.items())}


def _search_values(store: MeasurementStore, pid: str) -> dict[str, int]:
    """Per schedule hash, the lowest pre-headline value: for each key the latest quiet `ok`
    record that is not a headline record."""
    path = store.root / "results" / "measurements" / f"{pid}.jsonl"
    if not path.is_file():
        return {}
    latest: dict[Any, MeasurementRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = MeasurementRecord.from_json(json.loads(line))
        if rec.quiet is True and not rec.headline:
            latest[rec.key] = rec
    out: dict[str, int] = {}
    for rec in latest.values():
        ns = rec.median_ns
        if rec.status == "ok" and ns is not None:
            digest = rec.key.schedule_hash
            out[digest] = min(out.get(digest, ns), ns)
    return out


def add_search_values(store: MeasurementStore, values: dict[str, dict[str, Any]]) -> None:
    """Gives every listed kernel `search_ns`: the pre-headline search value of its schedule on its
    own problem, or None when it has none."""
    tables: dict[str, dict[str, int]] = {}
    for item in values.values():
        pid = item["problem_id"]
        if pid not in tables:
            tables[pid] = _search_values(store, pid)
        item["search_ns"] = tables[pid].get(item["schedule_hash"])


REQUIRED_KEYS = ("best", "entries", "fusion", "spread", "verdict", "windows")


def load_settled(root: Path) -> dict[str, Any] | None:
    """`results/headline/settled.json` as a dict, None when absent.

    Raises ValueError naming the file and the key when a top-level key is missing.
    """
    path = Path(root) / SETTLED_FILE
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in REQUIRED_KEYS:
        if not isinstance(data, dict) or key not in data:
            raise ValueError(f"{SETTLED_FILE.as_posix()} is malformed: missing key {key!r}")
    return data  # type: ignore[no-any-return]


def _label(header: dict[str, Any], default_kind: str) -> str:
    name = f"agent:{header['model']}" if header["method"] == "agent" else header["method"]
    kind = header.get("kind")
    return name if kind is None or kind == default_kind else f"{name}:{kind}"


def remeasured_ttw(
    store: MeasurementStore, root: Path, values: dict[str, dict[str, Any]], problem_key: str
) -> dict[str, Any]:
    """Trials-to-within-5% of every run of a problem, read on the re-measured values, and the
    verdict per agent model.

    Raises ValueError when the problem has no listed kernel to be the best known.
    """
    pid = problem_id(PRIMARY[problem_key])
    best_id = settled_best({k: v for k, v in values.items() if v["problem_id"] == pid}).get(
        problem_key
    )
    if best_id is None:
        raise ValueError(
            f"{problem_key}: no kernel of the problem was timed quietly in every window"
        )
    best_ns = values[best_id]["value_ns"]
    table = _search_values(store, pid)
    # A listed schedule takes its headline value, even where its search value is lower. Only the
    # entries of this problem count: a supplementary problem can list the same schedule hash.
    own = [v for v in values.values() if v["problem_id"] == pid]
    for item in own:
        digest = item["schedule_hash"]
        table[digest] = min(v["value_ns"] for v in own if v["schedule_hash"] == digest)
    default_kind = kind_of(problem_for_id(pid))
    runs: dict[str, int] = {}
    groups: dict[str, list[int]] = defaultdict(list)
    for log in load_logs(root, pid):
        check_space(log, store)
        if log.header.get("discarded") or log.header.get("incomplete"):
            continue
        ttw = NOT_REACHED
        current: int | None = None
        for count, trial in enumerate(log.trials, start=1):
            if trial.status == "ok" and trial.schedule_hash in table:
                value = table[trial.schedule_hash]
                current = value if current is None or value < current else current
            if current is not None and current <= best_ns * (1.0 + TOLERANCE):
                ttw = count
                break
        run_id = log.header["run_id"]
        runs[run_id] = ttw
        kind = log.header.get("kind")
        if not log.header.get("fixed") and (kind is None or kind == default_kind):
            groups[_label(log.header, default_kind)].append(ttw)
    verdict: dict[str, dict[str, Any]] = {}
    if groups.get("random") and groups.get("cost"):
        for label in sorted(groups):
            if label.startswith("agent:"):
                result = agent_helped(groups[label], groups["random"], groups["cost"])
                verdict[label[len("agent:") :]] = {
                    "helped": result.helped,
                    "reasons": result.reasons,
                }
    return {
        "best_ns": best_ns,
        "line_ns": best_ns * (1.0 + TOLERANCE),
        "runs": runs,
        "verdict": verdict,
    }


def _fusion(values: dict[str, dict[str, Any]], root: Path) -> dict[str, dict[str, str]]:
    entries, _ = load_plan(root)
    fused: dict[str, bool] = {
        e.id: bool(e.raw.get("fuse_epilogue")) for e in entries if e.problem_key == "gemm_mlp"
    }
    picks: dict[bool, tuple[int, str, str]] = {}
    for eid, flag in fused.items():
        item = values.get(eid)
        if item is None:
            continue
        rank = (item["value_ns"], item["schedule_hash"], eid)
        if flag not in picks or rank < picks[flag]:
            picks[flag] = rank
    if True not in picks or False not in picks:
        return {}
    return {"gemm_mlp": {"fused": picks[True][2], "unfused": picks[False][2]}}


def write_settled(root: Path) -> Path:
    """Writes `results/headline/settled.json` from the committed windows, plan, logs and store."""
    root = Path(root)
    windows = sorted((root / RESULT_DIR).glob("window-*.json"))
    values, left_out = headline_values(windows)
    baselines, baseline_left_out = baseline_values(windows)
    left_out.update(baseline_left_out)
    store = MeasurementStore(root)
    add_search_values(store, values)
    verdict: dict[str, Any] = {}
    for key, problem in PRIMARY.items():
        pid = problem_id(problem)
        if not load_logs(root, pid):
            continue
        summary_path = root / "results" / "search" / pid / "summary.json"
        search_only: dict[str, int] = {}
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            search_only = {run_id: run["ttw"] for run_id, run in summary["runs"].items()}
        verdict[key] = {
            "remeasured": remeasured_ttw(store, root, values, key),
            "search_only": search_only,
        }
    document = {
        "windows": [json.loads(w.read_text(encoding="utf-8"))["window_id"] for w in windows],
        "entries": values,
        "baselines": baselines,
        "left_out": left_out,
        "best": {k: v for k, v in settled_best(values).items() if k in PRIMARY},
        "fusion": _fusion(values, root),
        "spread": reproducibility(windows),
        "verdict": verdict,
    }
    out = root / SETTLED_FILE
    out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
