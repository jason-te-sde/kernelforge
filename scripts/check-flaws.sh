#!/usr/bin/env bash
# scripts/check-flaws.sh
#
# The flaw matrix as preflight runs it: build kf-bench (release) and a ThreadSanitizer kf-bench, then
# the "caught" pass (every flaw must be CAUGHT, partition_overlap also under ThreadSanitizer) and the
# control pass (the same schedules without the flaw must be CLEAN). The two passes are independent,
# so both run even when the first fails, and either failing fails the script. The control pass takes
# its flaw list from `run-flaws.sh --list-controls`, never from a copy.
#
# KF_RUN_FLAWS replaces scripts/run-flaws.sh and KF_SKIP_BUILD=1 skips the builds; the tests of this
# script use both. Exit status: 0 both passes clean, 1 a pass failed or a build failed.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 2
runner="${KF_RUN_FLAWS:-$root/scripts/run-flaws.sh}"

if [ "${KF_SKIP_BUILD:-0}" != "1" ]; then
  cmake --preset release && cmake --build --preset release --target kf-bench \
    && cmake --preset tsan && cmake --build --preset tsan --target kf-bench || exit 1
  export KF_BENCH_BIN="$root/build/release/src/kf-bench"
fi

controls="$(bash "$runner" --list-controls)" || exit 1
[ -n "$controls" ] || { echo "check-flaws: no flaw has a control run" >&2; exit 1; }

status=0
bash "$runner" --tsan-bench build/tsan/src/kf-bench || status=1
# shellcheck disable=SC2086 # one flaw name per word
bash "$runner" --control $controls || status=1
exit "$status"
