#!/usr/bin/env bash
# scripts/check-version.sh [--tag vX.Y.Z [--notes FILE]] [root]
#
# One version, three places: `project(VERSION)` in CMakeLists.txt, `version` in pyproject.toml, and
# the git tag. Without --tag, the CMake and pyproject versions must agree, where a pyproject
# version of the form X.Y.Z.devN counts as a development version of the CMake version X.Y.Z. With
# --tag the check is the release gate and has no such leeway: the tag must be `v` followed by
# exactly the CMake version and exactly the pyproject version, and CHANGELOG.md must have a
# `## [X.Y.Z] - YYYY-MM-DD` section. --notes FILE (with --tag) writes that section's body to FILE, which
# release.yml gives to the release. `root` defaults to the repository root.
#
# Exit status: 0 consistent, 1 a mismatch, 2 usage or a missing file.
set -uo pipefail
export LC_ALL=C

tag=""
notes=""
root=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --tag)
      [ "$#" -ge 2 ] || { echo "check-version: --tag needs a value" >&2; exit 2; }
      tag="$2"
      shift
      ;;
    --notes)
      [ "$#" -ge 2 ] || { echo "check-version: --notes needs a file" >&2; exit 2; }
      notes="$2"
      shift
      ;;
    -*)
      echo "check-version: unknown option $1" >&2
      exit 2
      ;;
    *)
      root="$1"
      ;;
  esac
  shift
done
[ -z "$notes" ] || [ -n "$tag" ] || { echo "check-version: --notes needs --tag" >&2; exit 2; }
root="${root:-$(cd "$(dirname "$0")/.." && pwd)}"
for file in CMakeLists.txt pyproject.toml; do
  [ -f "$root/$file" ] || { echo "check-version: no $file in $root" >&2; exit 2; }
done

# VERSION is the word after "VERSION" in the project( ... ) call, on its own line or not.
cmake_version="$(awk '/^project\(/ { inproject = 1 } inproject { for (i = 1; i < NF; i++) if ($i == "VERSION") { v = $(i + 1); sub(/\).*/, "", v); print v; exit } }' "$root/CMakeLists.txt")"
py_version="$(awk '/^\[project\]/ { inproject = 1; next } /^\[/ { inproject = 0 } inproject && $1 == "version" { gsub(/"/, "", $3); print $3; exit }' "$root/pyproject.toml")"
if [ -z "$cmake_version" ] || [ -z "$py_version" ]; then
  echo "check-version: cannot read the versions (CMake '${cmake_version}', pyproject '${py_version}')" >&2
  exit 2
fi

fail=0
if [ -z "$tag" ]; then
  dev_suffix="${py_version#"$cmake_version".dev}"
  if [ "$py_version" != "$cmake_version" ] && { [ "$dev_suffix" = "$py_version" ] || ! [[ $dev_suffix =~ ^[0-9]+$ ]]; }; then
    echo "check-version: CMake says $cmake_version and pyproject.toml says $py_version" >&2
    fail=1
  fi
else
  case "$tag" in
    v[0-9]*) ;;
    *)
      echo "check-version: the tag '$tag' is not v<version>" >&2
      exit 1
      ;;
  esac
  want="${tag#v}"
  if [ "$cmake_version" != "$want" ]; then
    echo "check-version: tag $tag but CMake says $cmake_version" >&2
    fail=1
  fi
  if [ "$py_version" != "$want" ]; then
    echo "check-version: tag $tag but pyproject.toml says $py_version" >&2
    fail=1
  fi
  changelog="$root/CHANGELOG.md"
  section=""
  if [ -f "$changelog" ]; then
    # The heading must be `## [X.Y.Z] - YYYY-MM-DD`: a release has a date, not "unreleased".
    dated="$(grep -cE "^## \[$(printf '%s' "$want" | sed 's/[.]/\\./g')\] - [0-9]{4}-[0-9]{2}-[0-9]{2}\$" "$changelog")"
    section="$(awk -v heading="## [$want]" '
      index($0, heading) == 1 { insection = 1; next }
      insection && /^## / { exit }
      insection { print }
    ' "$changelog" | awk 'NF { started = 1 } started { lines[++n] = $0 } END { while (n > 0 && lines[n] == "") n--; for (i = 1; i <= n; i++) print lines[i] }')"
  fi
  if [ -z "$section" ] || [ "${dated:-0}" -eq 0 ]; then
    echo "check-version: CHANGELOG.md has no non-empty, dated section '## [$want] - YYYY-MM-DD'" >&2
    fail=1
  elif [ -n "$notes" ]; then
    printf '%s\n' "$section" >"$notes"
  fi
fi

if [ "$fail" -eq 0 ]; then
  echo "check-version: ok (CMake $cmake_version, pyproject $py_version${tag:+, tag $tag})"
fi
exit "$fail"
