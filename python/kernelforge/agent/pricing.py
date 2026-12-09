"""What a model call costs. Prices are USD per million input and output tokens."""

from __future__ import annotations

# Source: the DigitalOcean serverless inference pricing page, checked 2026-12-02 (spec section 11).
# The ids are the exact ones `GET /v1/models` lists (checked 2026-12-09).
PRICES: dict[str, tuple[float, float]] = {
    "kimi-k3.1-pro": (2.00, 10.00),
    "deepseek-v4-pro-0813": (1.32, 3.96),
    "qwen3.8-max": (2.00, 6.00),
}

# Assumed USD per proposal (one proposal slot, re-asks included) before any has been measured.
CONSERVATIVE_PER_PROPOSAL: dict[str, float] = {
    "kimi-k3.1-pro": 0.046,
    "deepseek-v4-pro-0813": 0.022,
    "qwen3.8-max": 0.033,
}


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """The price of one call."""
    if model not in PRICES:
        raise ValueError(f"no price for model {model!r}: one of {sorted(PRICES)}")
    price_in, price_out = PRICES[model]
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000
