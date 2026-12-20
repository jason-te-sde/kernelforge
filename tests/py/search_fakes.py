"""Fakes shared by the search tests: a hardware, a micro-kernel table and evaluators."""

from __future__ import annotations

import json
from types import SimpleNamespace

from kernelforge.evaluator.load import LoadSnapshot
from kernelforge.evaluator.store import MeasurementKey, MeasurementRecord, MeasurementStore
from kernelforge.model.hardware import Hardware, MicroEfficiency
from kernelforge.problems import problem_id

HW = Hardware(
    peak_gflops={1: 100.0, 4: 400.0, 8: 550.0},
    bw_gbps={
        "dram": {1: 59.0, 4: 64.0, 8: 64.0},
        "l2": {1: 90.0, 4: 310.0, 8: 410.0},
    },
)
SHAPES = ((4, 4), (4, 8), (4, 12), (4, 16), (8, 4), (8, 8), (8, 12), (12, 4), (12, 8), (16, 4))
LOAD = LoadSnapshot(0.1, 0.5, 0, "normal", True, False, "nominal")


def micro_table() -> dict:
    rows = []
    for mr, nr in SHAPES:
        for ku in (1, 2, 4, 8):
            for pa in (True, False):
                for pb in (True, False):
                    gflops = (
                        60.0 + 3.0 * (mr * nr) ** 0.5 + ku - (0 if pa else 5) - (0 if pb else 3)
                    )
                    rows.append(
                        {
                            "mr": mr,
                            "nr": nr,
                            "k_unroll": ku,
                            "pack_a": pa,
                            "pack_b": pb,
                            "gflops": gflops,
                        }
                    )
    return {"tool": "kf-microkernel", "results": rows}


def efficiency() -> MicroEfficiency:
    return MicroEfficiency.from_dict(micro_table(), HW)


def ns_of(schedule_hash: str) -> int:
    """A fixed pseudo-random time per schedule: the 'table of values' of a fake machine."""
    return 1000 + int(schedule_hash[:6], 16) % 9000


def record(
    pid: str,
    schedule_hash: str,
    median_ns: int,
    quiet: bool | None = True,
    status: str = "ok",
    schedule: dict | None = None,
) -> MeasurementRecord:
    return MeasurementRecord(
        record_id=f"r-{schedule_hash[:10]}-{median_ns}-{quiet}",
        key=MeasurementKey(pid, schedule_hash, "1", "kh", "clang", "fh"),
        schedule=schedule or {},
        status=status,  # type: ignore[arg-type]
        verdict={},
        timing={"median_ns": median_ns, "truncated": False},
        gflops=1.0,
        workspace_bytes=0,
        load=LOAD,
        quiet=quiet,
        window_id=None,
        headline=False,
        repo_commit="abc",
        tree_dirty=False,
        measured_at="2026-12-08T00:00:00Z",
    )


class FakeEvaluator:
    """Times every schedule by `ns_of`. With a store it also records each measurement as quiet.

    `fail_on_call` makes the n-th call (0-based) raise once, like a killed process.
    """

    def __init__(self, store: MeasurementStore | None = None, fail_on_call: int | None = None):
        self.store = store
        self.fail_on_call = fail_on_call
        self.calls: list[str] = []
        self._failed = False

    def evaluate(self, vs, **_: object):
        if self.fail_on_call == len(self.calls) and not self._failed:
            self._failed = True
            raise RuntimeError("killed")
        self.calls.append(vs.hash)
        ns = ns_of(vs.hash)
        rec = record(problem_id(vs.problem), vs.hash, ns)
        if self.store is not None:
            self.store.append(rec)
        return SimpleNamespace(
            status="ok", median_ns=ns, record_id=rec.record_id, quiet=True, truncated=False
        )


def trial_lines(path) -> list[dict]:
    """The trial lines of a log, without the header."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines[1:]]
