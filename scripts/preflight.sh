#!/usr/bin/env bash
# scripts/preflight.sh [--list] [--dry-run] [--only STAGE]... [--skip STAGE]... [--tag vX.Y.Z]
#
# The full local matrix, in one command, before anything is pushed: the checks that the CI jobs run
# and the one that only the release workflow runs. Every stage runs even after an earlier one has
# failed, and the exit status is 1 if any stage failed, so one run lists everything that is wrong.
#
#   hygiene         no CJK, no authorship credit, no absolute home path (scripts/check-hygiene.sh)
#   layering        include and library boundaries (scripts/check-layering.sh)
#   script-tests    the tests of the scripts themselves (tests/scripts)
#   lint            ruff and clang-format, as the lint job runs them
#   version         CMake and pyproject versions agree; with --tag, the release gate
#   dev             the dev preset (Debug): configure, build, every ctest
#   asan            the asan preset (address and undefined behaviour): build and ctest
#   tsan            the tsan preset: the thread pool under ThreadSanitizer
#   objects         no vendor library in the built binaries (scripts/check-objects.sh)
#   pytest          the Python tests, without the ones marked live
#   readme-numbers  every number in the README sits in a span and matches the results
#   flaws           every injected flaw is caught, and the same schedules without it pass
#                   (topk_unstable_tie is a unit test, so it has no control run)
#   space-freeze    the frozen schedule spaces still hash to what was frozen
#
# --list prints the stage names, --dry-run prints each command instead of running it, --only and
# --skip (each repeatable) select stages, and --tag makes the version stage the release gate.
# KF_PREFLIGHT_CMD_<STAGE> (upper case, dashes as underscores) replaces a stage's command; the
# tests of this script use it.
#
# Not run here: the stages that need a machine of another kind (Linux with GCC and clang-tidy) and
# the tests marked live, which compare against the real machine load. CI covers the first and the
# nightly job's wider sweep the second.
#
# Exit status: 0 every selected stage passed, 1 a stage failed, 2 usage.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"

stages=(hygiene layering script-tests lint version dev asan tsan objects pytest readme-numbers flaws space-freeze)

only=()
skip=()
tag=""
list=0
dry=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --list) list=1 ;;
    --dry-run) dry=1 ;;
    --only | --skip | --tag)
      [ "$#" -ge 2 ] || { echo "preflight: $1 needs a value" >&2; exit 2; }
      case "$1" in
        --only) only+=("$2") ;;
        --skip) skip+=("$2") ;;
        --tag) tag="$2" ;;
      esac
      shift
      ;;
    *)
      echo "preflight: unknown option $1" >&2
      exit 2
      ;;
  esac
  shift
done

is_stage() {
  local name
  for name in "${stages[@]}"; do
    [ "$name" = "$1" ] && return 0
  done
  return 1
}
for name in ${only[@]+"${only[@]}"} ${skip[@]+"${skip[@]}"}; do
  is_stage "$name" || { echo "preflight: unknown stage '$name' (see --list)" >&2; exit 2; }
done

selected=()
for name in "${stages[@]}"; do
  if [ "${#only[@]}" -gt 0 ]; then
    keep=0
    for want in "${only[@]}"; do [ "$want" = "$name" ] && keep=1; done
    [ "$keep" -eq 1 ] || continue
  fi
  drop=0
  for no in ${skip[@]+"${skip[@]}"}; do [ "$no" = "$name" ] && drop=1; done
  [ "$drop" -eq 0 ] || continue
  selected+=("$name")
done

if [ "$list" -eq 1 ]; then
  printf '%s\n' ${selected[@]+"${selected[@]}"}
  exit 0
fi

asan_options="strict_string_checks=1"
[ "$(uname -s)" = "Linux" ] && asan_options="detect_leaks=1:$asan_options"

default_command() { # <stage>
  case "$1" in
    hygiene) echo "bash scripts/check-hygiene.sh" ;;
    layering) echo "bash scripts/check-layering.sh" ;;
    script-tests)
      echo "for t in hygiene layering objects readme_commands version preflight; do bash tests/scripts/\${t}_test.sh || exit 1; done"
      ;;
    lint)
      echo "git ls-files -z -- '*.h' '*.cc' ':!include/kf/abi.h' ':!generated' | xargs -0 -r uv run --locked clang-format --dry-run --Werror && uv run --locked ruff check . && uv run --locked ruff format --check ."
      ;;
    version) echo "bash scripts/check-version.sh${tag:+ --tag $tag}" ;;
    dev) echo "cmake --preset dev && cmake --build --preset dev && ctest --preset dev" ;;
    asan)
      echo "cmake --preset asan && cmake --build --preset asan && ASAN_OPTIONS=$asan_options UBSAN_OPTIONS=print_stacktrace=1 ctest --preset asan --exclude-regex '_script\$'"
      ;;
    tsan)
      echo "cmake --preset tsan && cmake --build --preset tsan --target ThreadPool_test && ctest --preset tsan --tests-regex '^ThreadPool_test\$'"
      ;;
    objects)
      echo "bash scripts/check-objects.sh build/dev/tests/ThreadPool_test build/dev/tests/Timer_test build/dev/tests/Inputs_test build/dev/src/kf-peak build/dev/src/kf-stream build/dev/src/kf-ref-dump build/dev/src/kf-bench build/dev/src/kf-microkernel"
      ;;
    pytest)
      echo "KF_BENCH_BIN=\$PWD/build/dev/src/kf-bench uv run --locked pytest -q -m 'not live'"
      ;;
    readme-numbers) echo "bash scripts/check-readme-numbers.sh" ;;
    flaws)
      echo "cmake --preset release && cmake --build --preset release --target kf-bench && cmake --preset tsan && cmake --build --preset tsan --target kf-bench && export KF_BENCH_BIN=\$PWD/build/release/src/kf-bench && bash scripts/run-flaws.sh --tsan-bench build/tsan/src/kf-bench && bash scripts/run-flaws.sh --control gemm_drop_k_tail gemm_edge_tile_skip pack_b_stride_slip partition_overlap gelu_wrong_constant softmax_no_rescale causal_off_by_one moe_drop_overflow_tokens"
      ;;
    space-freeze) echo "uv run --locked pytest -q tests/py/test_frozen_spaces.py" ;;
  esac
}

command_for() { # <stage>
  local variable="KF_PREFLIGHT_CMD_$(printf '%s' "$1" | tr 'a-z-' 'A-Z_')"
  if [ -n "${!variable:-}" ]; then
    printf '%s' "${!variable}"
  else
    default_command "$1"
  fi
}

cd "$root" || exit 2

if [ "$dry" -eq 1 ]; then
  for name in ${selected[@]+"${selected[@]}"}; do
    printf '%s: %s\n' "$name" "$(command_for "$name")"
  done
  exit 0
fi

results=()
failed=0
for name in ${selected[@]+"${selected[@]}"}; do
  command="$(command_for "$name")"
  printf '\n==> %s\n    %s\n' "$name" "$command"
  start=$SECONDS
  if bash -c "$command"; then
    results+=("$(printf 'ok   %s (%ss)' "$name" "$((SECONDS - start))")")
  else
    results+=("$(printf 'FAIL %s (%ss)' "$name" "$((SECONDS - start))")")
    failed=1
  fi
done

printf '\npreflight summary\n'
printf '  %s\n' ${results[@]+"${results[@]}"}
if [ "$failed" -ne 0 ]; then
  echo "preflight: FAILED"
  exit 1
fi
echo "preflight: all selected stages passed"
