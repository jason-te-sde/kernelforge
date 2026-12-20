"""The pre-registered verdict: did the agent help? (docs/search.md quotes this rule.)"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Verdict:
    helped: bool
    reasons: list[str]


def agent_helped(agent: Sequence[int], random: Sequence[int], cost: Sequence[int]) -> Verdict:
    """Inputs are trials-to-within-5% per run (the sentinel 101 when never reached).

    True iff both: median(agent) < median(random) and median(agent) < median(cost); and at
    least two agent runs are faster than the median random run.
    """
    if not agent or not random or not cost:
        raise ValueError("agent_helped needs at least one run of each method")
    m_agent = statistics.median(agent)
    m_random = statistics.median(random)
    m_cost = statistics.median(cost)
    faster = sum(a < m_random for a in agent)
    checks = [
        (m_agent < m_random, f"median(agent)={m_agent} vs median(random)={m_random}"),
        (m_agent < m_cost, f"median(agent)={m_agent} vs median(cost)={m_cost}"),
        (faster >= 2, f"{faster} agent runs beat median(random)={m_random}; at least 2 needed"),
    ]
    reasons = [("pass: " if ok else "fail: ") + text for ok, text in checks]
    return Verdict(all(ok for ok, _ in checks), reasons)
