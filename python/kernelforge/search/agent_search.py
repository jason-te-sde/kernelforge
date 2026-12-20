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
    per_call_estimate,
    read_lines,
)
from kernelforge.evaluator.store import MeasurementStore
from kernelforge.jsonl import append_line
from kernelforge.problems import PRIMARY, problem_id
from kernelforge.schedule.validate import ScheduleError, validate_schedule
from kernelforge.search.runner import RunSpec, make_run_id, mark_log, read_log, run_search
from kernelforge.search.state import INVALID_PROPOSAL, SearchState

BUDGET = 100  # trials per run (pre-registered)


class ExperimentRequiresLiveModel(ValueError):
    """An experiment run was given a replay backend: its numbers would not be the model's."""


class DuplicateResponseId(AssertionError):
    """The backend returned a response id the ledger has already charged.

    The ledger charges each id once, so an id seen twice on the live path would be free and the
    spend cap would stop meaning anything. Either the provider reuses ids or something is wrong
    with the backend; both are stopped here.
    """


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
        expert_counts: Sequence[int] | None = None,
        hw_summary: dict[str, Any] | None = None,
        transcript_dir: Path | str | None = None,
        store: MeasurementStore | None = None,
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
        self.schema = prompt.schedule_schema(kind)  # refuses a kind the agent has no prompt for
        if kind == "moe" and expert_counts is None:
            raise ValueError(f"{run_id}: a MoE agent needs expert_counts, the reference routing")
        self.expert_counts = expert_counts
        self.hw_summary = hw_summary or prompt.load_hw_summary(paths.repo_root())
        self.prompt_hash = prompt.prompt_hash(kind)
        self.transcript = Path(transcript_dir or ledger.path.parent) / f"{run_id}.jsonl"
        self.store = store
        self.last_meta: dict[str, Any] = {}

    def _recorded(self, index: int) -> dict[int, dict[str, Any]]:
        return {r["attempt"]: r for r in read_lines(self.transcript) if r.get("trial") == index}

    def _best_profile(self, state: SearchState) -> dict[str, Any] | None:
        measured = [t for t in state.trials if t.status == "ok" and t.median_ns is not None]
        if not measured:
            return None
        best = min(measured, key=lambda t: (t.median_ns, t.index))
        timing = None
        if self.store is not None and best.record_id is not None:
            record = self.store.by_record_id(problem_id(state.problem), best.record_id)
            timing = record.timing if record is not None else None
        return prompt.best_profile(state.problem, self.hw_summary, best, timing, self.expert_counts)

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
        if self.ledger.has_charged(reply.response_id):
            raise DuplicateResponseId(
                f"{self.run_id}: the backend returned response id {reply.response_id!r}, which "
                "the ledger has already charged"
            )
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
        if prompt.kind_of_problem(state.problem) != self.kind:
            raise ValueError(
                f"{self.run_id}: an agent for kind {self.kind!r} was given a "
                f"{type(state.problem).__name__}, which is tuned by kind "
                f"{prompt.kind_of_problem(state.problem)!r}"
            )
        messages = prompt.build_messages(
            state.problem,
            self.hw_summary,
            self.schema,
            state.trials,
            self._best_profile(state),
            self.expert_counts,
        )
        recorded = self._recorded(index)
        replies: list[ChatReply] = []
        error = ""
        for attempt in range(self.max_reasks + 1):
            reply = self._exchange(index, attempt, messages, recorded)
            replies.append(reply)
            try:
                parsed = parse_reply(reply.text)
                proposed = validate_schedule(parsed.schedule, state.problem)
                if proposed.schedule.kind != self.kind:
                    raise ScheduleError(
                        [
                            f"kind: must be {self.kind!r} for this problem, got "
                            f"{proposed.schedule.kind!r}"
                        ]
                    )
            except (ReplyFormatError, ScheduleError) as problem:
                error = str(problem)
                messages = [
                    *messages,
                    {"role": "assistant", "content": reply.text},
                    {"role": "user", "content": prompt.reask_message(error)},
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


def _finished(path: Path, budget: int = BUDGET) -> bool:
    """A run that needs no more trials: its budget is spent, or it ended as incomplete."""
    if not path.is_file():
        return False
    log = read_log(path)
    return len(log.trials) >= budget or bool(log.header.get("incomplete"))


def completed_rounds(
    models: Sequence[str], problem_key: str, rounds: int, log_dir: Path | str
) -> int:
    """How many rounds, counted from round 1, have a finished run that is not discarded for every
    model."""
    done = 0
    for round_ in range(1, rounds + 1):
        logs = [
            Path(log_dir) / f"{make_run_id('agent', problem_key, model=m, round_=round_)}.jsonl"
            for m in models
        ]
        if not all(_finished(p) and not read_log(p).header.get("discarded") for p in logs):
            break
        done += 1
    return done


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
    store: MeasurementStore | None = None,
    expert_counts: Sequence[int] | None = None,
    budget: int = BUDGET,
    smoke: bool = False,
) -> list[Path]:
    """Round r runs run r of every model, in the order given, so the models stay level.

    A round that is already finished is skipped. Before the others, the ledger must have headroom
    for the trials that remain in the round (100 per model, less what is already logged);
    otherwise the function stops and returns the logs so far. If the round had already started,
    its logs are marked `discarded`, as they are when the cap interrupts the round: every model
    keeps the same number of runs, and the discarded runs stay out of the verdict. The returned
    paths include the finished, the discarded and the unfinished logs.

    `smoke` runs one round of `budget` trials with `experiment=False`: the logs are named
    `agent-<problem>-<model>-smoke`, the calls are charged as `smoke`, and analysis ignores them.
    """
    if problem_key not in PRIMARY:
        raise ValueError(f"unknown problem {problem_key!r}: one of {sorted(PRIMARY)}")
    if smoke and (experiment or rounds != 1):
        raise ValueError("a smoke run is one round with experiment=False")
    if experiment and budget != BUDGET:
        raise ValueError(f"an experiment run has the pre-registered budget of {BUDGET} trials")
    kind = prompt.kind_of_problem(PRIMARY[problem_key])
    if kind == "moe" and expert_counts is None:
        raise ValueError("a MoE round needs expert_counts, the reference routing of the inputs")
    hw_summary = hw_summary or prompt.load_hw_summary(paths.repo_root())
    produced: list[Path] = []

    def discard(round_paths: list[Path]) -> None:
        for path in round_paths:
            if path.is_file():
                mark_log(path, discarded=True, discard_reason="spend cap reached")
        produced.extend(p for p in round_paths if p.is_file() and p not in produced)

    for round_ in range(1, rounds + 1):
        ids = [
            make_run_id("agent", problem_key, model=m, round_=round_, smoke=smoke) for m in models
        ]
        logs = [Path(log_dir) / f"{run_id}.jsonl" for run_id in ids]
        for path in logs:
            if path.is_file() and read_log(path).header.get("discarded"):
                raise ValueError(
                    f"{path.name} is a discarded run: remove it (its transcript stays in "
                    "results/agent) to run the round again"
                )
        if all(_finished(p, budget) for p in logs):
            produced.extend(logs)
            continue
        remaining = [
            0 if _finished(p, budget) else budget - (len(read_log(p).trials) if p.is_file() else 0)
            for p in logs
        ]
        try:
            ledger.ensure_headroom(
                sum(
                    per_call_estimate(m, ledger) * n for m, n in zip(models, remaining, strict=True)
                )
            )
        except SpendCapReached:
            discard(logs)
            break
        try:
            for model, run_id, path in zip(models, ids, logs, strict=True):
                if _finished(path, budget):
                    produced.append(path)
                    continue
                method = AgentProposer(
                    backend,
                    model,
                    ledger,
                    run_id,
                    experiment=experiment,
                    kind=kind,
                    expert_counts=expert_counts,
                    hw_summary=hw_summary,
                    store=store,
                )
                spec = RunSpec(run_id, "agent", problem_key, None, model, budget, kind=kind)
                produced.append(run_search(spec, method, evaluator, log_dir))
        except SpendCapReached:
            discard(logs)
            break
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
