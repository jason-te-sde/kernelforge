"""A pre-LN Transformer block for inference, with and without the kernelforge kernels.

The block is `x + attention(ln1(x))` followed by `x + ffn(ln2(x))`, on a single sequence
(batch 1). The feed-forward part is a dense GELU MLP, or a top-k mixture of experts with the same
GELU experts. The two variants hold identical weights (they come from `seed` alone); only the
operators differ:

* `use_kernelforge=False`: `torch.addmm`, `F.scaled_dot_product_attention`, and the hand-written
  PyTorch MoE layer of `kernelforge.baseline.torch_moe`.
* `use_kernelforge=True`: the custom ops of `kernelforge.torch_ops.ops` in their place.

Layer normalisation and the residual additions are PyTorch in both.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from kernelforge.baseline import torch_moe
from kernelforge.torch_ops import limits


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        heads: int = 8,
        d_ff: int = 2048,
        moe: bool = False,
        experts: int = 8,
        top_k: int = 2,
        *,
        use_kernelforge: bool,
        causal: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(f"d_model {d_model} is not divisible by heads {heads}")
        if moe:
            if experts > limits.MOE_MAX_EXPERTS:
                raise ValueError(f"experts must be at most {limits.MOE_MAX_EXPERTS}, got {experts}")
            if not 1 <= top_k <= min(experts, limits.MOE_MAX_TOP_K):
                raise ValueError(
                    f"top_k must be in [1, {min(experts, limits.MOE_MAX_TOP_K)}] for {experts} "
                    f"experts, got {top_k}"
                )
        if use_kernelforge:
            from kernelforge.torch_ops import ops  # noqa: F401  (registers kernelforge::*)
        self.d_model, self.heads, self.moe = d_model, heads, moe
        self.top_k, self.causal, self.use_kernelforge = top_k, causal, use_kernelforge
        generator = torch.Generator().manual_seed(seed)

        def weight(*shape: int, fan_in: int) -> nn.Parameter:
            values = torch.randn(*shape, generator=generator) / math.sqrt(fan_in)
            return nn.Parameter(values, requires_grad=False)

        def vector(size: int) -> nn.Parameter:
            return nn.Parameter(torch.randn(size, generator=generator) * 0.1, requires_grad=False)

        self.ln1_weight = nn.Parameter(torch.ones(d_model), requires_grad=False)
        self.ln1_bias = nn.Parameter(torch.zeros(d_model), requires_grad=False)
        self.ln2_weight = nn.Parameter(torch.ones(d_model), requires_grad=False)
        self.ln2_bias = nn.Parameter(torch.zeros(d_model), requires_grad=False)
        self.w_qkv = weight(d_model, 3 * d_model, fan_in=d_model)
        self.b_qkv = vector(3 * d_model)
        self.w_out = weight(d_model, d_model, fan_in=d_model)
        self.b_out = vector(d_model)
        if moe:
            self.w_gate = weight(d_model, experts, fan_in=d_model)
            self.gate_bias = vector(experts)
            self.w1 = weight(experts, d_model, d_ff, fan_in=d_model)
            self.w2 = weight(experts, d_ff, d_model, fan_in=d_ff)
        else:
            self.w_up = weight(d_model, d_ff, fan_in=d_model)
            self.b_up = vector(d_ff)
            self.w_down = weight(d_ff, d_model, fan_in=d_ff)
            self.b_down = vector(d_model)

    # The operators that differ between the two variants.

    def _linear(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.use_kernelforge:
            return torch.ops.kernelforge.gemm_bias(x, w, b)
        return torch.addmm(b, x, w)

    def _linear_gelu(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.use_kernelforge:
            return torch.ops.kernelforge.gemm_bias_gelu(x, w, b)
        return F.gelu(torch.addmm(b, x, w), approximate="tanh")

    def _attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if self.use_kernelforge:
            return torch.ops.kernelforge.attention(q, k, v, self.causal)
        return F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)

    def _experts(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_kernelforge:
            return torch.ops.kernelforge.moe(
                x, self.w_gate, self.gate_bias, self.w1, self.w2, self.top_k
            )
        return torch_moe.moe_forward(x, self.w_gate, self.gate_bias, self.w1, self.w2, self.top_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x is [seq_len, d_model]; the result has the same shape."""
        length, width = x.shape
        head_dim = width // self.heads
        h = F.layer_norm(x, (width,), self.ln1_weight, self.ln1_bias)
        qkv = self._linear(h, self.w_qkv, self.b_qkv)
        # [seq, 3, heads, head_dim] -> [3, heads, seq, head_dim], one copy for q, k and v together.
        q, k, v = qkv.view(length, 3, self.heads, head_dim).permute(1, 2, 0, 3).contiguous()
        context = self._attention(q, k, v).permute(1, 0, 2).reshape(length, width)
        x = x + self._linear(context, self.w_out, self.b_out)
        h = F.layer_norm(x, (width,), self.ln2_weight, self.ln2_bias)
        if self.moe:
            return x + self._experts(h)
        return x + self._linear(
            self._linear_gelu(h, self.w_up, self.b_up), self.w_down, self.b_down
        )
