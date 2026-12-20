"""`kf export-best`: the source of each problem's best-known kernel, one file per problem.

Each file is the generated C++ source, led by a comment that names the problem and carries the
schedule as JSON, so a reader can rebuild the kernel from the file alone. A problem without a
best-known schedule is skipped and the reason is returned; nothing is ever invented.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kernelforge.codegen import generate
from kernelforge.evaluator.store import MeasurementStore
from kernelforge.headline import load_plan
from kernelforge.problems import PRIMARY, Problem, problem_id
from kernelforge.report.settled import SETTLED_FILE, load_settled
from kernelforge.schedule.validate import validate_schedule
from kernelforge.search.best import all_problems, find_best

HEADER_TITLE = "// kernelforge best-known kernel"


@dataclass(frozen=True)
class ExportedKernel:
    problem_key: str
    problem: Problem
    raw: dict[str, Any]
    schedule_hash: str
    source: str  # the generated source, without the leading comment


def render(key: str, raw: dict[str, Any], schedule_hash: str, source: str) -> str:
    problem = all_problems()[key]
    header = [
        HEADER_TITLE,
        f"// problem: {key} ({problem_id(problem)})",
        f"// schedule_hash: {schedule_hash}",
        f"// schedule: {json.dumps(raw, sort_keys=True, separators=(',', ':'))}",
        "",
    ]
    return "\n".join(header) + "\n" + source


def _settled_best(root: Path) -> tuple[dict[str, tuple[dict[str, Any], str]], dict[str, str]]:
    """The settled best of each primary problem from `settled.json`, with its raw schedule from
    the headline plan, and the reason for each primary problem without one."""
    settled = load_settled(root)
    if settled is None:
        raise ValueError(f"{SETTLED_FILE.as_posix()} is absent")
    entries = {e.id: e for e in load_plan(root)[0]}
    found: dict[str, tuple[dict[str, Any], str]] = {}
    skipped: dict[str, str] = {}
    for key in PRIMARY:
        entry_id = settled["best"].get(key)
        if entry_id is None:
            skipped[key] = "no settled best: no listed kernel of this problem"
        elif entry_id not in entries:
            raise ValueError(f"{key}: the settled best {entry_id} is not in the headline plan")
        else:
            found[key] = (entries[entry_id].raw, entries[entry_id].schedule_hash)
    return found, skipped


def export_best(store: MeasurementStore, root: Path, out_dir: Path) -> dict[str, Any]:
    """Writes `<out_dir>/<problem_id>.cc` for every problem that has a best-known schedule.

    With `results/headline/settled.json` the best-known schedules are the settled best of the
    primary problems (the store's effective values mix the last window with search records);
    supplementary problems are not exported then, as they were timed only with the planned
    parent best. Without it, the best comes from the search results.

    Returns `{"exported": [file names], "skipped": {problem key: reason}, "source": "settled" or
    "search"}`.
    """
    root = Path(root)
    chosen: dict[str, tuple[dict[str, Any], str]]
    if (root / SETTLED_FILE).is_file():
        source = "settled"
        chosen, skipped = _settled_best(root)
    else:
        source = "search"
        found, skipped = find_best(store, root)
        chosen = {key: (best.raw, best.schedule_hash) for key, best in found.items()}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    for key, (raw, schedule_hash) in chosen.items():
        problem = all_problems()[key]
        vs = validate_schedule(raw, problem)
        if vs.hash != schedule_hash:
            raise AssertionError(f"{key}: the schedule validates to {vs.hash}, not its own hash")
        name = f"{problem_id(problem)}.cc"
        (out_dir / name).write_text(render(key, raw, schedule_hash, generate(vs)), encoding="utf-8")
        exported.append(name)
    return {"exported": exported, "skipped": skipped, "source": source}


def read_exported(path: Path) -> ExportedKernel:
    """Parses an exported file back into its problem, schedule and source."""
    text = Path(path).read_text(encoding="utf-8")
    head, separator, source = text.partition("\n\n")
    lines = head.splitlines()
    if not separator or not lines or lines[0] != HEADER_TITLE or len(lines) != 4:
        raise ValueError(f"{Path(path).name}: not an exported kernel: the header is missing")
    fields = {}
    for line in lines[1:]:
        name, _, value = line.removeprefix("// ").partition(": ")
        fields[name] = value
    key = fields["problem"].split(" ", 1)[0]
    problems = all_problems()
    if key not in problems:
        raise ValueError(f"{Path(path).name}: unknown problem {key!r}")
    return ExportedKernel(
        key,
        problems[key],
        json.loads(fields["schedule"]),
        fields["schedule_hash"],
        source.lstrip("\n"),
    )
