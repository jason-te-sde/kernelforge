import json

import pytest

from agent_fakes import GeneratingBackend
from kernelforge.agent.client import ChatReply
from kernelforge.agent.pricing import CONSERVATIVE_PER_PROPOSAL, cost_usd
from kernelforge.agent.prompt import prompt_hash
from kernelforge.agent.spend import SpendLedger
from kernelforge.evaluator.evaluator import PausedOutsideWindow
from kernelforge.search.agent_search import (
    completed_rounds,
    run_agent_rounds,
    select_followup_model,
)
from kernelforge.search.runner import make_run_id, read_log
from search_fakes import FakeEvaluator

MODELS = ["kimi-k3.1-pro", "deepseek-v4-pro-0813", "qwen3.8-max"]


def run_ids(model_ids, rounds):
    return [make_run_id("agent", "gemm", model=m, round_=r) for r in rounds for m in model_ids]


def kept(paths):
    return [p for p in paths if not read_log(p).header.get("discarded")]


def test_round_robin_equal_counts(tmp_path):
    # One round costs 100 calls of each model; the first round is gated by the conservative
    # estimates ($16.20), so a cap of $16.5 allows the second and third rounds (gated by measured
    # costs, about $5.6 each on top of the $5.1 spent per round) and refuses the fourth.
    ledger = SpendLedger(tmp_path / "agent" / "spend.jsonl", cap_usd=16.5)
    backend = GeneratingBackend()
    paths = run_agent_rounds(
        MODELS, "gemm", 5, ledger, FakeEvaluator(), tmp_path / "logs", backend=backend
    )
    assert [p.name for p in paths] == [f"{r}.jsonl" for r in run_ids(MODELS, [1, 2, 3])]
    assert len(kept(paths)) == 9
    for model in MODELS:
        mine = [p for p in kept(paths) if f"-{model}-" in p.name]
        assert len(mine) == 3
    assert ledger.total() <= 16.5
    assert backend.count == 900


def interrupted_by_other_spender(tmp_path, cap):
    """Rounds 1 and 2 pass their gates; during round 3 another consumer spends $6."""
    ledger = SpendLedger(tmp_path / "agent" / "spend.jsonl", cap_usd=cap)

    def other_spender(count: int) -> None:
        if count == 650:
            ledger.charge(
                ChatReply("t", "other", 1_000_000, 400_000, "kimi-k3.1-pro", "x"), "x", "other"
            )

    backend = GeneratingBackend(on_call=other_spender)
    paths = run_agent_rounds(
        MODELS, "gemm", 5, ledger, FakeEvaluator(), tmp_path / "logs", backend=backend
    )
    return ledger, paths


def test_a_round_interrupted_by_the_cap_is_discarded_in_every_model(tmp_path):
    ledger, paths = interrupted_by_other_spender(tmp_path, 20.0)
    third = [p for p in paths if p.name.endswith("-r3.jsonl")]
    assert len(third) == 3  # all three logs of the round exist, and all are marked
    assert all(read_log(p).header["discarded"] is True for p in third)
    assert len(kept(paths)) == 6
    assert ledger.total() <= 20.0


def test_a_discarded_round_is_not_resumed(tmp_path):
    interrupted_by_other_spender(tmp_path, 20.0)
    richer = SpendLedger(tmp_path / "agent" / "spend.jsonl", cap_usd=90.0)
    with pytest.raises(ValueError, match="discarded"):
        run_agent_rounds(
            MODELS,
            "gemm",
            5,
            richer,
            FakeEvaluator(),
            tmp_path / "logs",
            backend=GeneratingBackend(),
        )


def test_the_round_gate_uses_the_conservative_estimate_first(tmp_path):
    ledger = SpendLedger(tmp_path / "agent" / "spend.jsonl", cap_usd=10.0)
    backend = GeneratingBackend()
    paths = run_agent_rounds(
        MODELS, "gemm", 3, ledger, FakeEvaluator(), tmp_path / "logs", backend=backend
    )
    expected = 100 * sum(CONSERVATIVE_PER_PROPOSAL[m] for m in MODELS)
    assert expected > 10.0 and paths == [] and backend.count == 0


def test_transcripts_are_written_beside_the_ledger(tmp_path):
    ledger = SpendLedger(tmp_path / "agent" / "spend.jsonl", cap_usd=45.0)
    run_agent_rounds(
        MODELS[:1],
        "gemm",
        1,
        ledger,
        FakeEvaluator(),
        tmp_path / "logs",
        backend=GeneratingBackend(),
    )
    transcript = tmp_path / "agent" / "agent-gemm-kimi-k3.1-pro-r1.jsonl"
    assert len(transcript.read_text().splitlines()) == 100
    first = json.loads(transcript.read_text().splitlines()[0])
    assert first["cost_usd"] == pytest.approx(cost_usd("kimi-k3.1-pro", 2000, 2000))


def test_select_followup_model():
    assert (
        select_followup_model({"a": [5, 9, 101], "b": [4, 101, 101], "c": [101, 101, 101]}) == "a"
    )
    # Equal medians: the cheaper model wins.
    tie = {"kimi-k3.1-pro": [10, 10, 10], "deepseek-v4-pro-0813": [10, 10, 10]}
    assert select_followup_model(tie) == "kimi-k3.1-pro"
    tie = {"deepseek-v4-pro-0813": [10, 10, 10], "qwen3.8-max": [10, 10, 10]}
    assert select_followup_model(tie) == "qwen3.8-max"
    with pytest.raises(ValueError, match="no models"):
        select_followup_model({})


class PausingEvaluator(FakeEvaluator):
    """Raises PausedOutsideWindow on its n-th evaluation, once."""

    def __init__(self, at: int):
        super().__init__()
        self.at = at
        self.fired = False

    def evaluate(self, vs, **kw):
        if len(self.calls) == self.at and not self.fired:
            self.fired = True
            raise PausedOutsideWindow("window closed")
        return super().evaluate(vs, **kw)


def test_resume_does_not_regate_finished_rounds_and_discards_a_refused_started_round(tmp_path):
    ledger_path = tmp_path / "agent" / "spend.jsonl"
    backend = GeneratingBackend()
    evaluator = PausingEvaluator(350)  # round 1 is 300 evaluations; pause 50 trials into round 2
    with pytest.raises(PausedOutsideWindow):
        run_agent_rounds(
            MODELS,
            "gemm",
            2,
            SpendLedger(ledger_path, cap_usd=45.0),
            evaluator,
            tmp_path / "logs",
            backend=backend,
        )
    spent = SpendLedger(ledger_path).total()
    # Headroom for a couple of calls, not for the rest of round 2 (and far below a full round).
    tight = SpendLedger(ledger_path, cap_usd=spent + 0.5)
    calls_before = backend.count
    paths = run_agent_rounds(
        MODELS, "gemm", 2, tight, evaluator, tmp_path / "logs", backend=backend
    )
    assert backend.count == calls_before  # refused at the gate: no call was made
    names = [p.name for p in paths]
    assert names[:3] == [f"{r}.jsonl" for r in run_ids(MODELS, [1])]
    discarded = [p for p in paths if read_log(p).header.get("discarded")]
    assert [p.name for p in discarded] == ["agent-gemm-kimi-k3.1-pro-r2.jsonl"]
    assert len(kept(paths)) == 3  # every model has exactly one non-discarded run


def test_resume_gates_only_the_remaining_trials(tmp_path):
    ledger_path = tmp_path / "agent" / "spend.jsonl"
    backend = GeneratingBackend()
    evaluator = PausingEvaluator(350)
    with pytest.raises(PausedOutsideWindow):
        run_agent_rounds(
            MODELS,
            "gemm",
            2,
            SpendLedger(ledger_path),
            evaluator,
            tmp_path / "logs",
            backend=backend,
        )
    spent = SpendLedger(ledger_path).total()
    # The rest of round 2 is estimated at 4.24 and a whole round at 5.56: $5 of headroom allows
    # the first and refuses the second.
    roomy = SpendLedger(ledger_path, cap_usd=spent + 5.0)
    paths = run_agent_rounds(
        MODELS, "gemm", 2, roomy, evaluator, tmp_path / "logs", backend=backend
    )
    assert len(kept(paths)) == 6


def test_completed_rounds_counts_only_finished_undiscarded_rounds(tmp_path):
    ledger = SpendLedger(tmp_path / "agent" / "spend.jsonl")
    evaluator = PausingEvaluator(350)
    with pytest.raises(PausedOutsideWindow):
        run_agent_rounds(
            MODELS, "gemm", 2, ledger, evaluator, tmp_path / "logs", backend=GeneratingBackend()
        )
    assert completed_rounds(MODELS, "gemm", 2, tmp_path / "logs") == 1


def test_rounds_run_on_attention_and_moe(tmp_path):
    for problem, kind, counts in (("attention", "attention", None), ("moe", "moe", [256] * 8)):
        ledger = SpendLedger(tmp_path / problem / "spend.jsonl", cap_usd=45.0)
        paths = run_agent_rounds(
            MODELS[:1],
            problem,
            1,
            ledger,
            FakeEvaluator(),
            tmp_path / problem / "logs",
            backend=GeneratingBackend(kind=kind),
            expert_counts=counts,
        )
        log = read_log(paths[0])
        assert log.header["kind"] == kind and log.header["method"] == "agent"
        assert log.header["run_id"] == f"agent-{problem}-kimi-k3.1-pro-r1"
        assert log.header["prompt_hash"] == prompt_hash(kind)
        assert len(log.trials) == 100


def test_a_moe_round_without_the_routing_is_refused(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    with pytest.raises(ValueError, match="expert_counts"):
        run_agent_rounds(
            MODELS[:1],
            "moe",
            1,
            ledger,
            FakeEvaluator(),
            tmp_path / "logs",
            backend=GeneratingBackend(kind="moe"),
        )


def test_smoke_rounds_write_their_own_logs_and_transcripts(tmp_path):
    ledger = SpendLedger(tmp_path / "agent" / "spend.jsonl")
    paths = run_agent_rounds(
        MODELS,
        "gemm",
        1,
        ledger,
        FakeEvaluator(),
        tmp_path / "smoke",
        backend=GeneratingBackend(),
        experiment=False,
        smoke=True,
        budget=2,
    )
    assert [p.name for p in paths] == [
        "agent-gemm-kimi-k3.1-pro-smoke.jsonl",
        "agent-gemm-deepseek-v4-pro-0813-smoke.jsonl",
        "agent-gemm-qwen3.8-max-smoke.jsonl",
    ]
    for path in paths:
        log = read_log(path)
        assert len(log.trials) == 2 and log.header["experiment"] is False
        assert log.header["budget"] == 2
        assert (tmp_path / "agent" / path.name).is_file()  # the transcript
    purposes = {
        json.loads(x)["purpose"]
        for x in (tmp_path / "agent" / "spend.jsonl").read_text().splitlines()
    }
    assert purposes == {"smoke"}
    # An experiment round 1 of the same models is a different run: nothing collides.
    full = run_agent_rounds(
        MODELS[:1],
        "gemm",
        1,
        ledger,
        FakeEvaluator(),
        tmp_path / "logs",
        backend=GeneratingBackend(prefix="exp"),
    )
    assert full[0].name == "agent-gemm-kimi-k3.1-pro-r1.jsonl"


def test_a_smoke_run_must_not_be_an_experiment(tmp_path):
    with pytest.raises(ValueError, match="smoke"):
        run_agent_rounds(
            MODELS,
            "gemm",
            1,
            SpendLedger(tmp_path / "s.jsonl"),
            FakeEvaluator(),
            tmp_path,
            backend=GeneratingBackend(),
            experiment=True,
            smoke=True,
            budget=2,
        )
