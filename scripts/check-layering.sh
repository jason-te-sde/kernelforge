#!/usr/bin/env bash
# scripts/check-layering.sh [root]
#
# Enforces, on the #include lines and the code under include/ and src/:
#   1. include/kf/kernels/* includes only <arm_neon.h>, the C++ standard library, kf/abi.h and other
#      kf/kernels/* headers: the building blocks stay header-only and self-contained
#   2. include/ includes only kf/*
#   3. src/runtime never includes kf/kernels/*, and includes only itself and kf/abi.h
#   4. src/tools may include src/runtime and kf/*, and nothing else of src/
#   5. library code (include/ and src/runtime) does not write to stdout or stderr; only the
#      command-line mains under src/tools may
#   6. no BLAS, Accelerate, oneDNN, XNNPACK or PyTorch header anywhere: the kernels are what is
#      measured. The compiled half of this ban is scripts/check-objects.sh.
# `root` defaults to the repository root. A violation is printed as `path:line: message`.
#
# The script fails closed. Exit status: 0 clean, 1 violations, 2 nothing to check. A directory of
# src/ that is not in the table is itself a violation: a layer without a rule would be silently
# skipped otherwise.
set -uo pipefail
export LC_ALL=C

root="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$root" 2>/dev/null || {
  echo "check-layering: cannot enter $root" >&2
  exit 2
}
dirs=()
[ -d include ] && dirs+=(include)
[ -d src ] && dirs+=(src)
if [ "${#dirs[@]}" -eq 0 ]; then
  echo "check-layering: neither include/ nor src/ exists under $root" >&2
  exit 2
fi

violations=0
report() {
  printf '%s:%s: %s\n' "$1" "$2" "$3"
  violations=$((violations + 1))
}

errfile="$(mktemp)"
trap 'rm -f "$errfile"' EXIT

# grep_lines <grep options> <regex> <file>: leaves the numbered matching lines in $matches. Status 1
# is "no match"; anything above 1 is a failure of the check itself and ends it.
matches=""
grep_lines() {
  local status
  matches="$(grep "-n$1" -e "$2" -- "$3" 2>"$errfile")"
  status=$?
  if [ "$status" -gt 1 ]; then
    echo "check-layering: grep failed with status $status on $3" >&2
    cat "$errfile" >&2
    exit 1
  fi
}

include_re='^[[:space:]]*#[[:space:]]*include[[:space:]]*(["<])([^">]+)[">]'
banned_re='(^|/)(cblas|lapacke|Accelerate|vecLib|mkl|oneapi|dnnl|xnnpack|torch|ATen|pybind11)([./]|$)'

# layer_of <file>: the layer a file belongs to: kernels, public, or a directory of src/.
layer_of() {
  case "$1" in
    include/kf/kernels/*) echo kernels ;;
    include/*) echo public ;;
    src/*/*)
      local rest="${1#src/}"
      echo "${rest%%/*}"
      ;;
    *) echo unknown ;;
  esac
}

check_includes() {
  local file=$1 layer=$2 lineno text kind spec
  case "$layer" in
    kernels | public | runtime | tools) ;;
    *)
      report "$file" 1 "unknown layer '$layer': add it to scripts/check-layering.sh"
      return
      ;;
  esac
  grep_lines E '^[[:space:]]*#[[:space:]]*include' "$file"
  while IFS=: read -r lineno text; do
    [[ $text =~ $include_re ]] || continue
    kind="${BASH_REMATCH[1]}"
    spec="${BASH_REMATCH[2]}"
    if [[ $spec =~ $banned_re ]]; then
      report "$file" "$lineno" "<$spec> is banned: kernels never use BLAS, Accelerate or PyTorch"
      continue
    fi
    case "$spec" in
      *..*)
        report "$file" "$lineno" "\"$spec\" climbs out of its directory"
        continue
        ;;
    esac
    if [ "$kind" = '<' ]; then
      # A system include. Kernels may use the standard library and arm_neon.h only; a path such as
      # <sys/foo.h> or <pthread.h> is not on that list.
      if [ "$layer" = kernels ]; then
        case "$spec" in
          arm_neon.h) ;;
          */* | *.h)
            case "$spec" in
              stdint.h | stddef.h | math.h | string.h | stdlib.h | limits.h | float.h) ;;
              *) report "$file" "$lineno" "kernels may include only <arm_neon.h> and the standard library: found <$spec>" ;;
            esac
            ;;
        esac
      fi
      continue
    fi
    case "$spec" in
      */*) ;;
      *)
        # A header of the same directory.
        continue
        ;;
    esac
    case "$layer" in
      kernels)
        case "$spec" in
          kf/abi.h | kf/kernels/*) ;;
          *) report "$file" "$lineno" "include/kf/kernels may include only kf/abi.h and kf/kernels/*: found \"$spec\"" ;;
        esac
        ;;
      public)
        case "$spec" in
          kf/*) ;;
          *) report "$file" "$lineno" "include/ may include only kf/*: found \"$spec\"" ;;
        esac
        ;;
      runtime)
        case "$spec" in
          kf/abi.h | runtime/*) ;;
          kf/kernels/*) report "$file" "$lineno" "src/runtime never includes kf/kernels/*: found \"$spec\"" ;;
          *) report "$file" "$lineno" "src/runtime may include only runtime/* and kf/abi.h: found \"$spec\"" ;;
        esac
        ;;
      tools)
        case "$spec" in
          kf/* | runtime/* | tools/*) ;;
          *) report "$file" "$lineno" "src/tools may include only kf/*, runtime/* and tools/*: found \"$spec\"" ;;
        esac
        ;;
    esac
  done <<<"$matches"
}

# A line that is only a comment cannot run anything.
is_comment_line() {
  case "$1" in
    //*) return 0 ;;
    '/*'*) case "$1" in *'*/'*[!/]*) return 1 ;; *) return 0 ;; esac ;;
    '*' | '* '* | '*/') return 0 ;;
  esac
  return 1
}

trim() {
  local t="${1#"${1%%[![:space:]]*}"}"
  printf '%s' "${t%"${t##*[![:space:]]}"}"
}

# code_of <line>: the line without string literals, one-line block comments and // comments.
code_of() {
  sed -E -e 's/"([^"\\]|\\.)*"//g' -e 's,/\*([^*]|\*[^/])*\*/,,g' -e 's,//.*$,,' <<<"$1"
}

output_re='std::(cout|cerr|clog)([^[:alnum:]_]|$)|(^|[^[:alnum:]_])(printf|fprintf|puts|fputs)[[:space:]]*\('

check_output() {
  local file=$1 lineno text trimmed code
  grep_lines E "$output_re" "$file"
  while IFS=: read -r lineno text; do
    [ -n "$lineno" ] || continue
    trimmed="$(trim "$text")"
    is_comment_line "$trimmed" && continue
    code="$(code_of "$text")"
    [[ $code =~ $output_re ]] || continue
    report "$file" "$lineno" "library code must not write to stdout or stderr"
  done <<<"$matches"
}

files="$(find "${dirs[@]}" -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.cc' -o -name '*.cpp' \) | sort)" || {
  echo "check-layering: find failed under ${dirs[*]}" >&2
  exit 1
}

checked=0
while IFS= read -r file; do
  [ -n "$file" ] || continue
  checked=$((checked + 1))
  layer="$(layer_of "$file")"
  check_includes "$file" "$layer"
  case "$layer" in
    tools) ;;
    *) check_output "$file" ;;
  esac
done <<<"$files"

if [ "$checked" -eq 0 ]; then
  echo "check-layering: no C++ files under ${dirs[*]} in $root" >&2
  exit 2
fi
if [ "$violations" -ne 0 ]; then
  echo "check-layering: $violations violation(s) in $checked files" >&2
  exit 1
fi
echo "check-layering: ok ($checked files)"
