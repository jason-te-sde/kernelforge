#!/usr/bin/env bash
# tests/scripts/layering_test.sh
#
# Tests scripts/check-layering.sh against throwaway trees: a clean one must pass, and one offending
# file per rule must each make the script exit 1. A rule that silently stopped matching would turn
# its case green, which is the failure this test exists to catch.
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$here/../.." && pwd)"
script="$repo_root/scripts/check-layering.sh"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

failures=0

# make_tree <name>: a tree with one clean file in each layer.
make_tree() {
  local dir="$work/$1"
  mkdir -p "$dir/include/kf/kernels" "$dir/src/runtime" "$dir/src/tools"
  printf '#include <stdint.h>\n' >"$dir/include/kf/abi.h"
  printf '#include <arm_neon.h>\n#include <cstdint>\n#include "kf/abi.h"\n#include "kf/kernels/other.h"\n' \
    >"$dir/include/kf/kernels/gemm_micro.h"
  printf '#include <vector>\n#include "kf/abi.h"\n#include "runtime/error.h"\n#include "own.h"\n' \
    >"$dir/src/runtime/thread_pool.cc"
  printf '#include <iostream>\n#include "runtime/timer.h"\nint main() { std::cout << 1; }\n' \
    >"$dir/src/tools/kf_bench_main.cc"
  echo "$dir"
}

# expect_status <case> <dir> <expected status>
expect_status() {
  local name=$1 dir=$2 expected=$3 status
  bash "$script" "$dir" >/dev/null 2>&1
  status=$?
  if [ "$status" -ne "$expected" ]; then
    echo "FAIL: $name: expected exit $expected, got $status"
    failures=$((failures + 1))
  else
    echo "ok:   $name"
  fi
}

# offend <case> <file> <line> [status]: the clean tree plus one more line in <file>.
offend() {
  local dir
  dir="$(make_tree "$1")"
  printf '%s\n' "$3" >>"$dir/$2"
  expect_status "$1" "$dir" "${4:-1}"
}

expect_status "clean tree passes" "$(make_tree clean)" 0

offend "kernels include of the runtime fails" include/kf/kernels/gemm_micro.h '#include "runtime/error.h"'
offend "kernels include of pthread fails" include/kf/kernels/gemm_micro.h '#include <pthread.h>'
offend "kernels include of a sys header fails" include/kf/kernels/gemm_micro.h '#include <sys/mman.h>'
offend "runtime include of a kernel header fails" src/runtime/thread_pool.cc '#include "kf/kernels/gemm_micro.h"'
offend "runtime include of tools fails" src/runtime/thread_pool.cc '#include "tools/bench_json.h"'
offend "tools include of an unknown layer fails" src/tools/kf_bench_main.cc '#include "evaluator/x.h"'
offend "public header include of src fails" include/kf/abi.h '#include "runtime/error.h"'
offend "BLAS header fails" src/tools/kf_bench_main.cc '#include <cblas.h>'
offend "Accelerate header fails" src/tools/kf_bench_main.cc '#include <Accelerate/Accelerate.h>'
offend "include that climbs out fails" src/runtime/thread_pool.cc '#include "../tools/x.h"'
offend "stdout in the runtime fails" src/runtime/thread_pool.cc 'void f() { std::cout << 1; }'
offend "printf in a kernel header fails" include/kf/kernels/gemm_micro.h 'inline void f() { printf("x"); }'

dir="$(make_tree comment-only)"
printf '// std::cout and printf( in a comment are fine\n' >>"$dir/src/runtime/thread_pool.cc"
expect_status "output named in a comment passes" "$dir" 0

dir="$(make_tree unknown-layer)"
mkdir -p "$dir/src/extra"
printf '#include <vector>\n' >"$dir/src/extra/x.cc"
expect_status "an unknown layer fails" "$dir" 1

mkdir -p "$work/empty/include"
expect_status "a tree with no C++ files is not checked" "$work/empty" 2
mkdir -p "$work/nothing"
expect_status "a root with no include or src is not checked" "$work/nothing" 2

if [ "$failures" -ne 0 ]; then
  echo "layering_test: $failures case(s) failed" >&2
  exit 1
fi
echo "layering_test: all cases passed"
