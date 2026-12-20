"""`torch.library` custom ops over `kernelforge._native`.

Importing this module registers `kernelforge::gemm_bias_gelu`, `kernelforge::gemm_bias`,
`kernelforge::attention` and `kernelforge::moe`. Each op hands its tensors to the native module
through `tensor.numpy()`, which shares the tensor's memory, and wraps the result with
`torch.from_numpy`, so no data is copied on either side. The native module accepts only float32
C-contiguous arrays and raises `ValueError` for anything else; the ops do not hide that by making
a contiguous copy, because a copy would be time the measurement would charge to the kernel.

The ops are inference-only: they register no autograd formula.
"""

from __future__ import annotations

import torch

from kernelforge import _native
from kernelforge.torch_ops import limits

_threads = 8


def set_threads(threads: int) -> None:
    """The workers the kernels run on (each schedule fixes its own task count)."""
    global _threads
    if not 1 <= threads <= limits.MAX_THREADS:
        raise ValueError(f"threads must be between 1 and {limits.MAX_THREADS}, got {threads}")
    _threads = threads


def get_threads() -> int:
    return _threads


def _array(tensor: torch.Tensor):
    if tensor.dtype != torch.float32:
        raise ValueError(f"every tensor must be float32, got {tensor.dtype}")
    return tensor.detach().numpy()


@torch.library.custom_op("kernelforge::gemm_bias_gelu", mutates_args=())
def gemm_bias_gelu(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """gelu_tanh(a @ b + bias) for a [m, k], b [k, n] and bias [n]."""
    return torch.from_numpy(_native.gemm(_array(a), _array(b), _array(bias), "bias_gelu", _threads))


@gemm_bias_gelu.register_fake
def _(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return a.new_empty(a.shape[0], b.shape[1])


@torch.library.custom_op("kernelforge::gemm_bias", mutates_args=())
def gemm_bias(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """a @ b + bias for a [m, k], b [k, n] and bias [n]."""
    return torch.from_numpy(_native.gemm(_array(a), _array(b), _array(bias), "bias", _threads))


@gemm_bias.register_fake
def _(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return a.new_empty(a.shape[0], b.shape[1])


@torch.library.custom_op("kernelforge::attention", mutates_args=())
def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    """softmax(q k^T / sqrt(d)) v per head, for q, k and v of shape [heads, seq_len, head_dim]."""
    return torch.from_numpy(_native.attention(_array(q), _array(k), _array(v), causal, _threads))


@attention.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    return torch.empty_like(q)


@torch.library.custom_op("kernelforge::moe", mutates_args=())
def moe(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    gate_bias: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """The mixture-of-experts layer y [tokens, d_model]; the routing is not returned."""
    y, _, _ = _native.moe(
        _array(x), _array(w_gate), _array(gate_bias), _array(w1), _array(w2), top_k, _threads
    )
    return torch.from_numpy(y)


@moe.register_fake
def _(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    gate_bias: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    return torch.empty_like(x)
