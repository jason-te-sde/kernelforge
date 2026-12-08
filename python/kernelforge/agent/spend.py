"""The spend ledger: an append-only JSONL file that caps what the agent may cost."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kernelforge.agent.client import ChatReply
from kernelforge.agent.pricing import CONSERVATIVE_PER_PROPOSAL, cost_usd

CAP_USD = 45.0
MEASURED_AFTER = 50  # proposals of a model needed before its measured cost replaces the assumption
SAFETY = 1.1


class SpendCapReached(RuntimeError):
    """The next call could take the total past the cap."""


def append_line(path: Path, record: dict[str, Any]) -> None:
    """Appends one JSON line and flushes it to disk, so a killed process leaves whole lines."""
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as out:
        out.write(line.encode("utf-8"))
        out.flush()
        os.fsync(out.fileno())


def read_lines(path: Path) -> list[dict[str, Any]]:
    """The complete lines of a JSONL file; a last line without its newline is ignored."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    return [json.loads(line) for line in lines if line.strip()]


class SpendLedger:
    """Every charge is one line of `path`. The file is the state: instances over one file agree."""

    def __init__(self, path: Path | str, cap_usd: float = CAP_USD) -> None:
        self.path = Path(path)
        self.cap_usd = cap_usd

    def _records(self) -> list[dict[str, Any]]:
        return read_lines(self.path)

    def total(self) -> float:
        return sum(r["cost_usd"] for r in self._records())

    def charge(self, reply: ChatReply, run_id: str, purpose: str) -> float:
        """Records the cost of `reply` and returns it, or returns 0.0 for a reply already charged
        (the same `response_id`), which is what lets a resumed run re-read its transcript."""
        if reply.response_id and any(
            r["response_id"] == reply.response_id for r in self._records()
        ):
            return 0.0
        cost = cost_usd(reply.model, reply.prompt_tokens, reply.completion_tokens)
        append_line(
            self.path,
            {
                "response_id": reply.response_id,
                "run_id": run_id,
                "purpose": purpose,
                "model": reply.model,
                "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens,
                "cost_usd": cost,
                "charged_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
        return cost

    def ensure_headroom(self, estimate_usd: float) -> None:
        total = self.total()
        if total + estimate_usd > self.cap_usd:
            raise SpendCapReached(
                f"spent ${total:.4f} of the ${self.cap_usd:.2f} cap; the next call is estimated "
                f"at ${estimate_usd:.4f}"
            )

    def proposal_stats(self, model: str) -> tuple[int, float]:
        """(proposals, USD) of experiment calls to `model`; a re-ask costs but is no proposal."""
        mine = [r for r in self._records() if r["model"] == model]
        proposals = sum(1 for r in mine if r["purpose"] == "proposal")
        cost = sum(r["cost_usd"] for r in mine if r["purpose"] in ("proposal", "reask"))
        return proposals, cost


def per_call_estimate(model: str, ledger: SpendLedger) -> float:
    """USD to assume for one proposal of `model`: 1.1 x the measured mean cost per proposal once
    at least 50 are on the ledger, else the conservative figure."""
    if model not in CONSERVATIVE_PER_PROPOSAL:
        raise ValueError(f"unknown model {model!r}: one of {sorted(CONSERVATIVE_PER_PROPOSAL)}")
    proposals, cost = ledger.proposal_stats(model)
    if proposals >= MEASURED_AFTER:
        return SAFETY * cost / proposals
    return CONSERVATIVE_PER_PROPOSAL[model]
