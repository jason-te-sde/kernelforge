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
window moves a best kernel, `kf export-best` and `cmake --build build/torch-ext` are all it takes.
The module and the libraries are build products and are not tracked.

`kf e2e` refuses to time a stale build: before anything runs it compares the schedule hash of every
loaded library with the header of the matching `generated/*.cc` and stops on any difference.

## What the module runs

An op is served by the library of one primary problem, chosen by problem id. File order plays no
part, and a missing library is an error, never a fallback:

| op | epilogue | problem |
| --- | --- | --- |
| `gemm` | `none` | `gemm-2048x2048x2048-none` |
| `gemm` | `bias`, `bias_gelu` | `gemm-512x4096x1024-bias_gelu` |
| `attention` | | `attention-h8-l2048-d64-noncausal` |
| `moe` | | `moe-t1024-d1024-f2048-e8-k2-none` |

The kernels take the shape and the epilogue as arguments, so a kernel tuned for one shape runs any
other; it is just not tuned for it (the `bias` epilogue, for instance, runs the kernel tuned for
512x4096x1024 with GELU). Supplementary exports may add libraries; they are loaded and listed by
`kernels()` but serve nothing until a table row names them. `kernel_for(op, epilogue)` returns the
library that serves a call: file, problem id and schedule hash.

- `gemm(a, b, bias, epilogue, threads)`, `attention(q, k, v, causal, threads)` and
  `moe(x, w_gate, gate_bias, w1, w2, top_k, threads)`; `moe` also returns `topk_idx` and `topk_w`.
- `kernels()`: every loaded library with its problem id and schedule hash.

### What an array must be

Every argument is a numpy array that is float32 (native byte order), C-contiguous and aligned (its
data pointer is a multiple of 4). Nothing else is accepted: a list, a torch tensor, another dtype,
a transposed or sliced view, or an unaligned buffer raises `ValueError`. The kernels read through
`float*`, so natural alignment is all they need; NEON loads take any such address. The ops apply
the same rule to tensors (a non-float32 tensor raises `ValueError`) and never make a contiguous
copy, because the copy would be time charged to the kernel.

### Limits

- `threads` is between 1 and 64 (`MAX_THREADS`). It is the size of the worker pool the kernels are
  handed; a schedule fixes its own task count, so the result does not depend on it. The cap is a
  constant, not the core count, so that a small CI runner and a laptop accept the same values. A
  calling thread keeps one pool; asking for another size replaces it, so pools do not pile up.
- MoE: `top_k` is between 1 and `min(experts, 4)`, and `experts` is at most 64
  (`MOE_MAX_TOP_K`, `MOE_MAX_EXPERTS`). That is what the generated kernel supports.
- Two Python threads may run the same kernel at once; each uses its own pool.

## Ops and block

`kernelforge.torch_ops.ops` registers `kernelforge::gemm_bias_gelu`, `kernelforge::gemm_bias`,
`kernelforge::attention` (tensors `[heads, seq_len, head_dim]`) and `kernelforge::moe`. The ops read
and write tensor memory through `numpy()` and `from_numpy()` without a copy, and they are
inference-only.

`kernelforge::gemm_bias` is an addition to the plan, which lists only the other three (ruling P46).
The block's QKV, output and down projections need a bias without GELU; without that op they would
stay on `torch.addmm` and the kernelforge block would be mostly PyTorch.

`TransformerBlock` is a pre-LN block on one sequence. `use_kernelforge=False` is the PyTorch
reference (`addmm`, `scaled_dot_product_attention`, the hand-written MoE layer of
`kernelforge.baseline.torch_moe`); `True` swaps in the ops. Equal seeds give equal weights.
`causal` and `seed` are additions to the plan's signature.

## Measuring

```bash
cmake --build build/torch-ext     # a no-op when the build is current
uv run kf window open
uv run kf e2e --threads 8 --repeats 30
uv run kf window close
```

`kf e2e` writes `results/e2e/block.json`. For the dense and the MoE block it holds:

- 30 timed calls of each variant after three warm-up rounds, the two variants alternating call by
  call (native, kernelforge, native, ...), under one quiet snapshot and the machine lock;
- the largest absolute difference between the two outputs (the run stops if it is 1e-3 or more),
  measured on the same input that is timed;
- the speed-up of the medians;
- the kernels that block ran, each with its problem id, schedule hash and file (not every loaded
  library);
- `torch_version`, the intra-op thread count, `torch_config` (which names the BLAS backend) and
  `torch_parallel_info` (which names the OpenMP runtime). `torch_parallel_info` is read after the
  run has restored PyTorch's previous thread count, so its `at::get_num_threads()` line shows that
  count, not the timed one; the timed count is `torch_intra_op_threads`.

The committed `block.json` was measured in window `648715963baa` (2026-12-20T08:06Z), after the
best kernels were re-exported from the settled headline values (`results/headline/settled.json`), on
a quiet load (`other_cpu_cores` 0.11 and 0.12 in the snapshots of the dense and the MoE block), with
no Docker container running and the Mac idle. The block measured on 2026-12-15 ran the kernels
exported before the headline windows; it is in the history of this file.

### Known differences between the variants

These are not removed; read the speed-up with them in mind.

- The kernelforge ops allocate the kernel's workspace on every call (about 64 MiB for the MoE block
  at the default sizes, page-faulted each time). `kf-bench` allocates it once.
- The kernelforge pool raises its worker threads and the calling thread to user-interactive QoS.
  PyTorch's workers get no such call, and after the first kernelforge call the main thread stays
  raised for the PyTorch variant as well.
- PyTorch's ATen backend here is OpenMP, whose workers can spin after a parallel region while the
  kernelforge pool runs on the same cores.
- Layer normalisation, the residual additions and the head split and merge are PyTorch in both.
