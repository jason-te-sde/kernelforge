# PyTorch custom ops

`KF_BUILD_TORCH_EXT` (off by default) builds `kernelforge._native`, a pybind11 module over the
best-known kernels, and the torch custom ops and Transformer block in `kernelforge.torch_ops`
that sit on it. The default build, and every CI job that does not name the option, is unchanged.

## Build

```bash
uv run kf export-best        # writes the best-known kernels to generated/
cmake -S . -B build/torch-ext -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DKF_BUILD_TESTS=OFF -DKF_BUILD_TORCH_EXT=ON -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/torch-ext
uv run pytest tests/py/test_torch_ops.py
```

CMake builds every `generated/*.cc` as its own library, `python/kernelforge/kf_gen_<problem id>.so`,
with the flags a kernel is compiled with everywhere else, and `kernelforge._native` next to them.
Nothing in the module names a schedule: it loads whatever `generated/` holds, so after a headline
window moves a best kernel, `kf export-best` and a rebuild are all it takes. The module and the
libraries are build products and are not tracked.

## What the module runs

- `gemm(a, b, bias, epilogue, threads)`: the exported GEMM kernel whose problem has that epilogue
  (`none`, or `bias_gelu` for `bias` and `bias_gelu`), else any exported GEMM kernel. The kernels
  take the shape and the epilogue as arguments, so a kernel tuned for one shape runs any other;
  it is just not tuned for it.
- `attention(q, k, v, causal, threads)` and `moe(x, w_gate, gate_bias, w1, w2, top_k, threads)`:
  the exported attention and MoE kernels. `moe` also returns the routing, `topk_idx` and `topk_w`.
- `kernels()`: the loaded libraries with their schedule hashes.
- Every array is float32 and C-contiguous; anything else raises `ValueError`.

`threads` is the size of the worker pool the kernels are handed. Each schedule fixes its own task
count, so the result does not depend on it.

## Ops and block

`kernelforge.torch_ops.ops` registers `kernelforge::gemm_bias_gelu`, `kernelforge::gemm_bias`,
`kernelforge::attention` (tensors `[heads, seq_len, head_dim]`) and `kernelforge::moe`. The
`gemm_bias` op is not in the original list; the block's QKV, output and down projections need it.
The ops read and write tensor memory through `numpy()` and `from_numpy()` without a copy, and
they are inference-only.

`TransformerBlock` is a pre-LN block on one sequence. `use_kernelforge=False` is the PyTorch
reference (`addmm`, `scaled_dot_product_attention`, the hand-written MoE layer of
`kernelforge.baseline.torch_moe`); `True` swaps in the ops. Equal seeds give equal weights.

## Measuring

```bash
uv run kf window open
uv run kf e2e --threads 8 --repeats 30
uv run kf window close
```

`kf e2e` writes `results/e2e/block.json`: for the dense and the MoE block, 30 timed calls of each
variant under a quiet snapshot and the machine lock, the largest absolute difference between the
two outputs (it stops if that is 1e-3 or more), the speed-up of the medians, and the schedule hashes
of the kernels that ran.
