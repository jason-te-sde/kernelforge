"""The PyTorch baseline of the MoE layer (spec section 10).

PyTorch CPU has no fused MoE operator, so this is our own implementation in PyTorch operators: it
loops over the experts and moves each expert's tokens with `index_select` and `index_add_`. It is
a straightforward reference, not an optimised library operator, and the README labels it that way.
The layer is the one the kernels implement: logits = x W_gate + bias, the top-k experts per token
(ties to the lower index), a softmax over the k chosen logits, and y = sum of w * W2 GELU(W1 x)
with the tanh GELU.
"""

from __future__ import annotations

import torch


def route(
    x: torch.Tensor, w_gate: torch.Tensor, gate_bias: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The chosen experts [tokens, top_k], largest logit first, and their softmax weights.

    `torch.topk` does not promise an order among equal logits. A stable ascending sort of the
    negated logits does: equal logits keep their order, so the lower index comes first.
    """
    logits = x @ w_gate + gate_bias
    _, order = torch.sort(-logits, dim=1, stable=True)
    idx = order[:, :top_k]
    return idx, torch.softmax(torch.gather(logits, 1, idx), dim=1)


def moe_forward(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    gate_bias: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """y [tokens, d_model] of a MoE layer; x is [tokens, d_model], w_gate [d_model, experts],
    gate_bias [experts], w1 [experts, d_model, d_ff] and w2 [experts, d_ff, d_model]."""
    idx, weights = route(x, w_gate, gate_bias, top_k)
    y = torch.zeros_like(x)
    for expert in range(w1.shape[0]):
        token, slot = torch.nonzero(idx == expert, as_tuple=True)
        if token.numel() == 0:
            continue
        rows = x.index_select(0, token)
        hidden = torch.nn.functional.gelu(rows @ w1[expert], approximate="tanh")
        out = (hidden @ w2[expert]) * weights[token, slot].unsqueeze(1)
        y.index_add_(0, token, out)
    return y
