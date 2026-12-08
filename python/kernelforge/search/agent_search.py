"""Agent search: a hosted model proposes each schedule, given what has been measured so far.

Every exchange with the model is appended to a transcript, `<ledger dir>/<run_id>.jsonl`. When a
run is resumed, the runner replays the logged trials through the proposer, and the proposer serves
each proposal from that transcript: no backend call and no charge for anything it already asked.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from kernelforge import paths
from kernelforge.agent import prompt
from kernelforge.agent.client import ChatBackend, ChatReply, ReplayBackend
from kernelforge.agent.parse import ReplyFormatError, parse_reply
from kernelforge.agent.pricing import CONSERVATIVE_PER_PROPOSAL, cost_usd
from kernelforge.agent.spend import (
    SpendCapReached,
    SpendLedger,
    append_line,
    per_call_estimate,
    read_lines,
)
from kernelforge.problems import PRIMARY
from kernelforge.schedule.validate import ScheduleError, validate_schedule
from kernelforge.search.runner import RunSpec, make_run_id, mark_log, read_log, run_search
from kernelforge.search.state import INVALID_PROPOSAL, SearchState

BUDGET = 100  # trials per run (pre-registered)


class ExperimentRequiresLiveModel(ValueError):
    """An experiment run was given a replay backend: its numbers would not be the model's."""


class AgentProposer:
    """Asks `backend` for one schedule per trial, re-asking up to `max_reasks` times when the
    reply cannot be parsed or the schedule is invalid. If every ask fails, it returns
    `{"__invalid__": <last error>}` and the runner logs an `invalid` trial.

    `experiment=False` marks smoke runs: their calls are charged with purpose `smoke`, which keeps
    them out of the per-proposal cost estimate.
    """

    name = "agent"

    def __init__(
        self,
        backend: ChatBackend,
        model: str,
        ledger: SpendLedger,
        run_id: str,
        *,
        experiment: bool,
        max_reasks: int = 2,
        kind: str = "gemm",
        hw_summary: dict[str, Any] | None = None,
        transcript_dir: Path | str | None = None,
    ) -> None:
        if experiment and isinstance(backend, ReplayBackend):
            raise ExperimentRequiresLiveModel(
                f"{run_id}: an experiment run needs a live model, not a replay"
            )
        self.backend = backend
        self.model = model
        self.ledger = ledger
        self.run_id = run_id
        self.experiment = experiment
        self.max_reasks = max_reasks
        self.kind = kind
        self.hw_summary = hw_summary or prompt.load_hw_summary(paths.repo_root())
        self.schema = prompt.schedule_schema(kind)
        self.prompt_hash = prompt.prompt_hash()
        self.transcript = Path(transcript_dir or ledger.path.parent) / f"{run_id}.jsonl"
        self.last_meta: dict[str, Any] = {}

    def _recorded(self, index: int) -> dict[int, dict[str, Any]]:
        return {r["attempt"]: r for r in read_lines(self.transcript) if r.get("trial") == index}

    def _best_profile(self, state: SearchState) -> dict[str, Any] | None:
        from kernelforge.model.hardware import Hardware

        measured = [t for t in state.trials if t.status == "ok" and t.median_ns is not None]
        if not measured:
            return None
        best = min(measured, key=lambda t: (t.median_ns, t.index))
        profile = prompt.trial_profile(state.problem, Hardware.from_dict(self.hw_summary), best)
        return {
            "index": best.index,
            "schedule": best.raw,
            "median_ns": best.median_ns,
            **(profile or {}),
        }

    def _exchange(
        self, index: int, attempt: int, messages: list[dict], recorded: dict[int, dict]
    ) -> ChatReply:
        """The reply to ask number `attempt` of trial `index`: from the transcript when it is
        there, else from the backend (after the spend check), recorded before it is charged."""
        purpose = ("proposal" if attempt == 0 else "reask") if self.experiment else "smoke"
        if attempt in recorded:
            line = recorded[attempt]
            if line["messages"] != messages:
                raise ValueError(
                    f"{self.transcript.name}: the recorded request for trial {index}, attempt "
                    f"{attempt} does not match the prompt built now; the transcript was written "
                    "by different code or settings"
                )
            reply = ChatReply(
                line["reply_text"],
                line["response_id"],
                line["usage"]["prompt_tokens"],
                line["usage"]["completion_tokens"],
                line["model"],
                line["created_at"],
            )
            self.ledger.charge(reply, self.run_id, purpose)  # a no-op when it was charged
            return reply
        self.ledger.ensure_headroom(per_call_estimate(self.model, self.ledger))
        reply = self.backend.complete(messages, model=self.model)
        append_line(
            self.transcript,
            {
                "run_id": self.run_id,
                "trial": index,
                "attempt": attempt,
                "model": reply.model,
                "messages": messages,
                "reply_text": reply.text,
                "response_id": reply.response_id,
                "usage": {
                    "prompt_tokens": reply.prompt_tokens,
                    "completion_tokens": reply.completion_tokens,
                },
                "cost_usd": cost_usd(reply.model, reply.prompt_tokens, reply.completion_tokens),
                "created_at": reply.created_at,
                "recorded_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
        self.ledger.charge(reply, self.run_id, purpose)
        return reply

    def propose(self, state: SearchState, rng: np.random.Generator) -> dict[str, Any]:
        index = len(state.trials)
        messages = prompt.build_messages(
            state.problem, self.hw_summary, self.schema, state.trials, self._best_profile(state)
        )
        recorded = self._recorded(index)
        replies: list[ChatReply] = []
        error = ""
        for attempt in range(self.max_reasks + 1):
            reply = self._exchange(index, attempt, messages, recorded)
            replies.append(reply)
            try:
                parsed = parse_reply(reply.text)
                validate_schedule(parsed.schedule, state.problem)
            except (ReplyFormatError, ScheduleError) as problem:
                error = str(problem)
                messages = [
                    *messages,
                    {"role": "assistant", "content": reply.text},
                    {
                        "role": "user",
                        "content": f"That reply was rejected: {error}\n"
                        "Reply again with exactly one JSON object with the keys schedule, "
                        "rationale and expected_effect.",
                    },
                ]
                continue
            self.last_meta = self._meta(replies, parsed.rationale, parsed.expected_effect)
            return parsed.schedule
        self.last_meta = self._meta(replies, None, None)
        return {INVALID_PROPOSAL: error}

    def _meta(self, replies: list[ChatReply], rationale: str | None, effect: str | None):
        return {
            "model": self.model,
            "attempts": len(replies),
            "response_ids": [r.response_id for r in replies],
            "cost_usd": sum(
                cost_usd(r.model, r.prompt_tokens, r.completion_tokens) for r in replies
            ),
            "rationale": rationale,
            "expected_effect": effect,
        }


def run_agent_rounds(
    models: Sequence[str],
    problem_key: str,
    rounds: int,
    ledger: SpendLedger,
    evaluator: Any,
    log_dir: Path | str,
    *,
    backend: ChatBackend,
    experiment: bool = True,
    hw_summary: dict[str, Any] | None = None,
) -> list[Path]:
    """Round r runs run r of every model, in the order given, so the models stay level.

    Before a round, the ledger must have headroom for 100 proposals of every model; otherwise the
    function stops and returns the logs written so far. A round that the cap interrupts is marked
    `discarded` in the header of each of its logs, so that every model keeps the same number of
    runs and the discarded runs stay out of the verdict. The returned paths include them.
    """
    if problem_key not in PRIMARY:
        raise ValueError(f"unknown problem {problem_key!r}: one of {sorted(PRIMARY)}")
    hw_summary = hw_summary or prompt.load_hw_summary(paths.repo_root())
    produced: list[Path] = []
    for round_ in range(1, rounds + 1):
        ids = [make_run_id("agent", problem_key, model=m, round_=round_) for m in models]
        for run_id in ids:
            existing = Path(log_dir) / f"{run_id}.jsonl"
            if existing.is_file() and read_log(existing).header.get("discarded"):
                raise ValueError(f"{existing.name} is a discarded run: move it aside to run again")
        try:
            ledger.ensure_headroom(sum(per_call_estimate(m, ledger) * BUDGET for m in models))
        except SpendCapReached:
            break
        round_paths: list[Path] = []
        try:
            for model, run_id in zip(models, ids, strict=True):
                method = AgentProposer(
                    backend,
                    model,
                    ledger,
                    run_id,
                    experiment=experiment,
                    hw_summary=hw_summary,
                )
                spec = RunSpec(run_id, "agent", problem_key, None, model, BUDGET)
                round_paths.append(run_search(spec, method, evaluator, log_dir))
        except SpendCapReached:
            for run_id in ids:
                path = Path(log_dir) / f"{run_id}.jsonl"
                if path.is_file():
                    mark_log(path, discarded=True, discard_reason="spend cap reached")
                    if path not in round_paths:
                        round_paths.append(path)
            produced.extend(round_paths)
            break
        produced.extend(round_paths)
    return produced


def select_followup_model(gemm_ttw_by_model: dict[str, list[int]]) -> str:
    """The model with the smallest median trials-to-within-5% on GEMM; ties go to the cheapest."""
    if not gemm_ttw_by_model:
        raise ValueError("no models to choose from")

    def key(model: str) -> tuple[float, float]:
        median = statistics.median(gemm_ttw_by_model[model])
        tie_break = CONSERVATIVE_PER_PROPOSAL.get(model, float("inf"))
        return (median, tie_break)

    return min(gemm_ttw_by_model, key=key)
