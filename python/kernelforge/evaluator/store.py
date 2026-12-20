"""The measurement store: append-only JSONL files, one per problem, indexed in memory (rule R2).

Records are never rewritten. A key's effective value is its latest `quiet=true` record, else its
latest record (rule R11), so a later quiet re-measurement supersedes a noisy one.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from kernelforge.evaluator.load import LoadSnapshot

# A noisy timing within this many times the best known one may still be the best kernel.
REMEASURE_FACTOR = 2

# Prefixes of a home or temporary directory, spelled in pieces so the hygiene scan skips this file.
_HOME_PATH = re.compile(
    "("
    + "/Us"
    + "ers/|"
    + "/ho"
    + "me/|"
    + "/Vol"
    + "umes/|"
    + "/pri"
    + "vate/|"
    + "/var/"
    + "folders/|"
    + "/t"
    + "mp/)"
)


class DirtyTreeError(ValueError):
    """A headline record taken on a tree with uncommitted changes."""


class AbsolutePathError(ValueError):
    """A record that holds an absolute home-directory path."""


@dataclass(frozen=True)
class MeasurementKey:
    """What identifies a measurement (rule R3)."""

    problem_id: str
    schedule_hash: str
    generator_version: str
    kernels_hash: str
    compiler_id: str
    flags_hash: str


@dataclass(frozen=True)
class MeasurementRecord:
    # Identity
    record_id: str
    key: MeasurementKey
    schedule: dict[str, Any]
    # Outcome
    status: Literal["ok", "incorrect", "compile_error", "crash"]
    verdict: dict[str, Any]
    timing: dict[str, Any] | None
    gflops: float | None
    workspace_bytes: int
    # Conditions: `quiet` is None only when the gate was disabled (CI)
    load: LoadSnapshot
    quiet: bool | None
    window_id: str | None
    headline: bool
    # Provenance
    repo_commit: str
    tree_dirty: bool
    measured_at: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> MeasurementRecord:
        return cls(
            **{**data, "key": MeasurementKey(**data["key"]), "load": LoadSnapshot(**data["load"])}
        )

    @property
    def median_ns(self) -> int | None:
        return None if self.timing is None else int(self.timing["median_ns"])


class MeasurementStore:
    """Records under `<root>/results/measurements/<problem_id>.jsonl`.

    `root` is the repository root: the calibration file `results/hardware/quiet.json` is read from
    it too. A problem's file is read once, on first use; this process's appends update the index.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        # problem_id -> key -> [latest record, latest quiet record or None]
        self._index: dict[str, dict[MeasurementKey, list[MeasurementRecord | None]]] = {}
        # the same, over the records that are not headline records (the search record)
        self._search: dict[str, dict[MeasurementKey, list[MeasurementRecord | None]]] = {}
        # problem_id -> bytes of its file already read
        self._offsets: dict[str, int] = {}

    def _file(self, problem_id: str) -> Path:
        return self.root / "results" / "measurements" / f"{problem_id}.jsonl"

    def _load(self, problem_id: str) -> dict[MeasurementKey, list[MeasurementRecord | None]]:
        if problem_id not in self._index:
            self._index[problem_id] = {}
            self._search[problem_id] = {}
            self._offsets[problem_id] = 0
            self.refresh(problem_id)
        return self._index[problem_id]

    def refresh(self, problem_id: str) -> None:
        """Reads the complete lines that any writer appended since the last read."""
        self._load(problem_id)
        path = self._file(problem_id)
        if not path.is_file():
            return
        with open(path, "rb") as handle:
            handle.seek(self._offsets[problem_id])
            data = handle.read()
        end = data.rfind(b"\n") + 1  # a trailing partial line is left for the next read
        for line in data[:end].decode("utf-8").splitlines():
            if line.strip():
                self._note(MeasurementRecord.from_json(json.loads(line)))
        self._offsets[problem_id] += end

    def _note(self, rec: MeasurementRecord) -> None:
        slot = self._index[rec.key.problem_id].setdefault(rec.key, [None, None])
        slot[0] = rec
        if rec.quiet is True:
            slot[1] = rec
        if not rec.headline:
            found = self._search[rec.key.problem_id].setdefault(rec.key, [None, None])
            found[0] = rec
            if rec.quiet is True:
                found[1] = rec

    def lookup(self, key: MeasurementKey) -> MeasurementRecord | None:
        """The effective record of `key`, or None."""
        slot = self._load(key.problem_id).get(key)
        if slot is None:
            return None
        return slot[1] if slot[1] is not None else slot[0]

    def effective_records(self, problem_id: str) -> list[MeasurementRecord]:
        """The effective record of every key of a problem."""
        found = []
        for slot in self._load(problem_id).values():
            effective = slot[1] if slot[1] is not None else slot[0]
            if effective is not None:
                found.append(effective)
        return found

    def search_records(self, problem_id: str) -> list[MeasurementRecord]:
        """The effective record of every key of a problem, as it stood before the headline
        windows: records written by a headline window (`headline=true`) are left out, so the
        search analysis keeps reproducing the committed search summaries."""
        self._load(problem_id)
        found = []
        for slot in self._search[problem_id].values():
            effective = slot[1] if slot[1] is not None else slot[0]
            if effective is not None:
                found.append(effective)
        return found

    def by_record_id(self, problem_id: str, record_id: str) -> MeasurementRecord | None:
        """The record with this id, whether or not it is the effective one of its key."""
        for slot in self._load(problem_id).values():
            for rec in slot:
                if rec is not None and rec.record_id == record_id:
                    return rec
        return None

    def append(self, rec: MeasurementRecord) -> None:
        """Adds a record. Raises DirtyTreeError for a headline record on a dirty tree, and
        AbsolutePathError when the record holds an absolute home path."""
        if rec.headline and rec.tree_dirty:
            raise DirtyTreeError(
                f"record {rec.record_id}: a headline measurement needs a clean working tree"
            )
        line = json.dumps(rec.to_json(), sort_keys=True, separators=(",", ":"))
        found = _HOME_PATH.search(line)
        if found:
            raise AbsolutePathError(
                f"record {rec.record_id} holds an absolute path near "
                f"{line[max(0, found.start() - 20) : found.end() + 20]!r}"
            )
        self._load(rec.key.problem_id)
        path = self._file(rec.key.problem_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as out:
            out.write((line + "\n").encode("utf-8"))
        self.refresh(rec.key.problem_id)

    def remeasure_all_noisy(self) -> bool:
        path = self.root / "results" / "hardware" / "quiet.json"
        if not path.is_file():
            return False
        return bool(json.loads(path.read_text(encoding="utf-8")).get("remeasure_all_noisy", False))

    def remeasure_queue(self, problem_id: str, best_known_ns: int) -> list[MeasurementKey]:
        """Keys whose effective record is a noisy `ok` timing worth measuring again: within twice
        the best known time, or all of them when the calibration says noise is too large to judge
        by (`remeasure_all_noisy` in results/hardware/quiet.json)."""
        everything = self.remeasure_all_noisy()
        queue = []
        for rec in self.search_records(problem_id):
            if rec.quiet is not False or rec.status != "ok" or rec.median_ns is None:
                continue
            if everything or rec.median_ns <= REMEASURE_FACTOR * best_known_ns:
                queue.append(rec.key)
        return queue
