import json

import pytest

from kernelforge.agent.client import ChatReply
from kernelforge.agent.pricing import CONSERVATIVE_PER_PROPOSAL, PRICES, cost_usd
from kernelforge.agent.spend import SpendCapReached, SpendLedger, per_call_estimate

KIMI = "kimi-k3.1-pro"


def reply(n: int, model: str = KIMI, prompt=1000, completion=500) -> ChatReply:
    return ChatReply("t", f"resp-{n}", prompt, completion, model, "2026-12-08T00:00:00Z")


def test_cost_usd_uses_per_million_prices():
    price_in, price_out = PRICES[KIMI]
    assert cost_usd(KIMI, 1_000_000, 0) == pytest.approx(price_in)
    assert cost_usd(KIMI, 0, 1_000_000) == pytest.approx(price_out)
    assert cost_usd(KIMI, 1000, 500) == pytest.approx((1000 * price_in + 500 * price_out) / 1e6)
    with pytest.raises(ValueError, match="no price"):
        cost_usd("gpt-x", 1, 1)


def test_spend_ledger_persists_and_caps(tmp_path):
    path = tmp_path / "spend.jsonl"
    first = SpendLedger(path, cap_usd=0.01)
    assert first.total() == 0.0
    charged = first.charge(reply(1), "run-a", "proposal")
    assert charged == pytest.approx(cost_usd(KIMI, 1000, 500))
    second = SpendLedger(path, cap_usd=0.01)  # a second instance sees the first one's charge
    assert second.total() == pytest.approx(charged)
    with pytest.raises(SpendCapReached, match="cap"):
        second.ensure_headroom(0.02)
    second.ensure_headroom(0.0)
    # The charge is visible to the first instance too: the file is the ledger.
    second.charge(reply(2), "run-a", "proposal")
    assert first.total() == pytest.approx(2 * charged)


def test_charging_the_same_response_twice_charges_once(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    assert ledger.charge(reply(1), "run-a", "proposal") > 0
    assert ledger.charge(reply(1), "run-a", "proposal") == 0.0
    assert len((tmp_path / "spend.jsonl").read_text().splitlines()) == 1


def test_ledger_ignores_a_cut_off_last_line(tmp_path):
    path = tmp_path / "spend.jsonl"
    ledger = SpendLedger(path)
    ledger.charge(reply(1), "run-a", "proposal")
    with open(path, "ab") as out:
        out.write(b'{"response_id": "resp-9", "cost')
    assert ledger.total() == pytest.approx(cost_usd(KIMI, 1000, 500))


def test_per_call_estimate_is_conservative_until_fifty_proposals(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    assert per_call_estimate(KIMI, ledger) == CONSERVATIVE_PER_PROPOSAL[KIMI]
    for n in range(49):
        ledger.charge(reply(n), "run-a", "proposal")
    assert per_call_estimate(KIMI, ledger) == CONSERVATIVE_PER_PROPOSAL[KIMI]
    ledger.charge(reply(49), "run-a", "proposal")
    assert per_call_estimate(KIMI, ledger) == pytest.approx(1.1 * cost_usd(KIMI, 1000, 500))


def test_per_call_estimate_counts_reasks_in_the_cost_but_not_smoke_or_other_models(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    one = cost_usd(KIMI, 1000, 500)
    for n in range(50):
        ledger.charge(reply(n), "run-a", "proposal")
    for n in range(100, 110):  # re-asks add cost but are not proposals
        ledger.charge(reply(n), "run-a", "reask")
    for n in range(200, 260):
        ledger.charge(reply(n), "run-s", "smoke")
        ledger.charge(reply(n + 1000, "qwen3.8-max"), "run-q", "proposal")
    assert per_call_estimate(KIMI, ledger) == pytest.approx(1.1 * 60 * one / 50)


def test_per_call_estimate_rejects_an_unknown_model(tmp_path):
    with pytest.raises(ValueError, match="unknown model"):
        per_call_estimate("gpt-x", SpendLedger(tmp_path / "spend.jsonl"))


def test_an_append_after_a_cut_off_line_keeps_the_ledger_readable(tmp_path):
    path = tmp_path / "spend.jsonl"
    ledger = SpendLedger(path)
    first = ledger.charge(reply(1), "run-a", "proposal")
    with open(path, "ab") as out:
        out.write(b'{"response_id": "resp-9", "cost')  # a write cut short by a kill
    second = ledger.charge(reply(2), "run-a", "proposal")
    assert ledger.total() == pytest.approx(first + second)
    lines = path.read_text().split("\n")
    assert lines[-1] == "" and all(json.loads(line) for line in lines[:-1])
    assert len(lines) == 3


def test_has_charged_reports_known_response_ids(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    assert not ledger.has_charged("resp-1")
    ledger.charge(reply(1), "run-a", "proposal")
    assert ledger.has_charged("resp-1") and not ledger.has_charged("resp-2")


def test_the_conservative_estimates_are_the_measured_figures():
    assert CONSERVATIVE_PER_PROPOSAL == {
        "kimi-k3.1-pro": 0.046,
        "deepseek-v4-pro-0813": 0.083,
        "qwen3.8-max": 0.033,
    }
