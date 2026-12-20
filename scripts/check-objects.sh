#!/usr/bin/env bash
# scripts/check-objects.sh [--no-threads] <binary-or-library>...
#
# The compiled half of the "no BLAS, no vendor library" rule: kernelforge's kernels are what is
# measured, so no binary may link Accelerate, vecLib, OpenBLAS, MKL, oneDNN, XNNPACK or PyTorch.
# It lists the shared libraries of each given file (otool -L on macOS, ldd on Linux) and fails on
# a match. Static archives and libraries with no dynamic section are checked by their file name
# only, which is why the harness binaries and generated libraries are the usual arguments.
#
# With --no-threads it also fails on a file with an undefined reference to pthread_create (`nm -u`):
# a generated kernel library never creates threads; the pool it is handed does.
#
# The script fails closed. Exit status: 0 clean, 1 a violation or a failure of the listing tool, 2
# nothing to check (no argument, or an argument that is not a file), which would otherwise pass
# vacuously.
set -uo pipefail
export LC_ALL=C

no_threads=0
if [ "${1:-}" = "--no-threads" ]; then
  no_threads=1
  shift
fi

if [ "$#" -eq 0 ]; then
  echo "usage: check-objects.sh [--no-threads] <binary-or-library>..." >&2
  exit 2
fi

forbidden='Accelerate|vecLib|openblas|mkl|dnnl|xnnpack|torch'

case "$(uname -s)" in
  Darwin) lister=(otool -L) ;;
  *) lister=(ldd) ;;
esac

errfile="$(mktemp)"
trap 'rm -f "$errfile"' EXIT

violations=0
count=0
for file in "$@"; do
  if [ ! -f "$file" ]; then
    echo "check-objects: $file is not a file" >&2
    exit 2
  fi
  count=$((count + 1))
  listing="$("${lister[@]}" "$file" 2>"$errfile")"
  status=$?
  if [ "$status" -ne 0 ]; then
    # ldd exits 1 on a static binary ("not a dynamic executable"); that links nothing.
    if grep -q "not a dynamic" "$errfile" 2>/dev/null || grep -q 'not a dynamic' <<<"$listing"; then
      listing=""
    else
      echo "check-objects: ${lister[*]} failed with status $status on $file" >&2
      cat "$errfile" >&2
      exit 1
    fi
  fi
  hits="$(grep -Ei "$forbidden" <<<"$listing")"
  if [ -n "$hits" ]; then
    printf '%s\n' "$hits" | sed "s|^|$file: |" | head -n 5
    violations=$((violations + 1))
  fi
  if [ "$no_threads" -eq 1 ]; then
    undefined="$(nm -u "$file" 2>"$errfile")" || {
      echo "check-objects: nm -u failed on $file" >&2
      cat "$errfile" >&2
      exit 1
    }
    if grep -Eq '(^|[[:space:]])_?pthread_create($|@|[[:space:]])' <<<"$undefined"; then
      echo "$file: undefined reference to pthread_create"
      violations=$((violations + 1))
    fi
  fi
done

if [ "$violations" -ne 0 ]; then
  echo "check-objects: $violations file(s) break the rules (forbidden library or thread creation)" >&2
  exit 1
fi
echo "check-objects: ok ($count files)"
