#!/usr/bin/env bash
# scripts/run-flaws.sh [--control] [--tsan-bench PATH] [flaw ...]
# scripts/run-flaws.sh --list-controls
#
# Runs `kf check-flaw` for each named flaw, or for all nine when none is named, and prints one
# verdict line per flaw. Exit status: 0 when every flaw is CAUGHT (CLEAN with --control), 1 when
# one is MISSED or the check failed, 2 on bad usage.
#
# kf-bench comes from $KF_BENCH_BIN (default build/release/src/kf-bench). The flaw list is the
# one in include/kf/kernels/flaws.h; topk_unstable_tie configures and builds its own C++ tree.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 2

all=(
  gemm_drop_k_tail
  gemm_edge_tile_skip
  pack_b_stride_slip
  partition_overlap
  gelu_wrong_constant
  softmax_no_rescale
  causal_off_by_one
  moe_drop_overflow_tokens
  topk_unstable_tie
)

# Flaws that have no control run: topk_unstable_tie is caught by a C++ unit test, because seeded
# MoE inputs never contain an exact tie, so there is no schedule set to run clean (kf check-flaw
# refuses --control for it). --list-controls prints the others, for the callers that run a control
# pass, so that a flaw added to `all` is controlled unless it is named here.
no_control=(topk_unstable_tie)

if [ "${1:-}" = "--list-controls" ]; then
  for name in "${all[@]}"; do
    skipped=0
    for no in "${no_control[@]}"; do [ "$no" = "$name" ] && skipped=1; done
    [ "$skipped" -eq 1 ] || echo "$name"
  done
  exit 0
fi

options=()
names=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --control)
      options+=(--control)
      ;;
    --tsan-bench)
      [ "$#" -ge 2 ] || {
        echo "run-flaws: --tsan-bench needs a path" >&2
        exit 2
      }
      options+=(--tsan-bench "$2")
      shift
      ;;
    -*)
      echo "run-flaws: unknown option $1" >&2
      exit 2
      ;;
    *)
      names+=("$1")
      ;;
  esac
  shift
done
[ "${#names[@]}" -gt 0 ] || names=("${all[@]}")

status=0
for name in "${names[@]}"; do
  uv run --locked kf check-flaw ${options[@]+"${options[@]}"} "$name"
  code=$?
  if [ "$code" -eq 2 ]; then
    exit 2
  elif [ "$code" -ne 0 ]; then
    status=1
  fi
done
exit "$status"
