#!/usr/bin/env bash
# Run pytest on this checkout from any directory name (git worktrees included).
# `python/omxcore` is placed first on PYTHONPATH so `import omxcore` and `import omxcore.robot`
# resolve directly to this checkout without legacy root-package symlinks.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
# Test temp files (generated TPC-H data, pytest tmp_path) go to disk, not the RAM /tmp, which
# several agents' suites filled until tests failed with "Disk quota exceeded".
export TMPDIR="${MXFRAME_TEST_TMPDIR:-$HOME/.cache/mxframe-test-tmp}"
mkdir -p "$TMPDIR"
export PYTHONPATH="$root/python${PYTHONPATH:+:$PYTHONPATH}"
args=() paths=()
for a in "$@"; do
  case "$a" in
    -*) args+=("$a") ;;
    tests/*|./tests/*|"$root"/tests/*) paths+=("$root/${a#"$root"/}") ;;
    *) args+=("$a") ;;
  esac
done
[ ${#paths[@]} -eq 0 ] && paths=("$root/tests")
# a test stuck for 15 minutes dumps every thread's stack (a full-suite run hung once under load, F-070)
cd "$root" && exec pytest -o faulthandler_timeout=900 "${paths[@]}" ${args[@]+"${args[@]}"}
