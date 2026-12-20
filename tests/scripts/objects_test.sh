#!/usr/bin/env bash
# tests/scripts/objects_test.sh
#
# Tests scripts/check-objects.sh with two scratch binaries built by the C++ compiler: one that
# links nothing forbidden must pass, and one that links a library named like a forbidden one must
# fail. CXX selects the compiler and defaults to c++.
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$here/../.." && pwd)"
script="$repo_root/scripts/check-objects.sh"
cxx="${CXX:-c++}"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

failures=0

expect_status() { # <case> <expected status> <args>...
  local name=$1 expected=$2 status
  shift 2
  bash "$script" "$@" >/dev/null 2>&1
  status=$?
  if [ "$status" -ne "$expected" ]; then
    echo "FAIL: $name: expected exit $expected, got $status"
    failures=$((failures + 1))
  else
    echo "ok:   $name"
  fi
}

case "$(uname -s)" in
  Darwin) shared_ext=dylib ;;
  *) shared_ext=so ;;
esac

printf 'int blas_stub() { return 1; }\n' >"$work/stub.cc"
printf 'int blas_stub();\nint main() { return blas_stub() - 1; }\n' >"$work/clean_main.cc"
printf 'int main() { return 0; }\n' >"$work/plain.cc"

"$cxx" -shared -fPIC -o "$work/libopenblas.$shared_ext" "$work/stub.cc" || {
  echo "FAIL: cannot build the scratch library" >&2
  exit 1
}
"$cxx" -o "$work/plain" "$work/plain.cc" || exit 1
"$cxx" -o "$work/linked" "$work/clean_main.cc" -L"$work" -lopenblas -Wl,-rpath,"$work" || exit 1

expect_status "a binary with no forbidden library passes" 0 "$work/plain"
expect_status "a binary linking an openblas library fails" 1 "$work/linked"
expect_status "one bad file among good ones fails" 1 "$work/plain" "$work/linked"
# A kernel library must not create threads: --no-threads also fails on pthread_create.
printf '#include <pthread.h>\nstatic void* f(void*) { return nullptr; }\nint spawn() { pthread_t t; return pthread_create(&t, nullptr, f, nullptr); }\n' >"$work/spawn.cc"
printf 'int quiet_kernel() { return 0; }\n' >"$work/quiet.cc"
"$cxx" -shared -fPIC -o "$work/spawn.$shared_ext" "$work/spawn.cc" || exit 1
"$cxx" -shared -fPIC -o "$work/quiet.$shared_ext" "$work/quiet.cc" || exit 1
expect_status "a library that creates threads passes without --no-threads" 0 "$work/spawn.$shared_ext"
expect_status "a library that creates threads fails with --no-threads" 1 --no-threads "$work/spawn.$shared_ext"
expect_status "a library that creates none passes with --no-threads" 0 --no-threads "$work/quiet.$shared_ext"
expect_status "--no-threads alone is not checked" 2 --no-threads
expect_status "no argument is not checked" 2
expect_status "a missing file is not checked" 2 "$work/does-not-exist"

if [ "$failures" -ne 0 ]; then
  echo "objects_test: $failures case(s) failed" >&2
  exit 1
fi
echo "objects_test: all cases passed"
