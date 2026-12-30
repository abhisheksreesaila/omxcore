#!/usr/bin/env bash
# PASS or FAIL for each lesson notebook (docs/goals/lessons/GOAL.md): built from its source, small, and every claim of its text true against the local build.
# Usage: pixi run bash scripts/check_lessons.sh [number...]      e.g. `4 5 6`; none: all. One after another: some lessons measure time.
set -uo pipefail
cd "$(dirname "$0")/.."
python scripts/build_notebooks.py --check || { echo "FAIL  notebooks are not built from their sources"; exit 1; }
bad=0
for f in notebooks/src/*.py; do
  name=$(basename "$f" .py); no=$((10#${name%%_*}))
  [[ $# -eq 0 || " $* " == *" $no "* ]] || continue
  out=$(timeout 170 python -m pytest -q -x tests/test_notebooks.py -k "test_lesson_$no or (stay_small and $name)" --deselect nothing 2>&1); code=$?
  took=$(grep -oE 'in [0-9.]+s' <<<"$out" | tail -1)
  if [[ $code -ne 0 ]]; then echo "FAIL  $name"; grep -E "^E " <<<"$out" | head -5; bad=1
  elif grep -q skipped <<<"$out"; then echo "SKIP  $name  ($(grep -oE '[0-9]+ skipped' <<<"$out"))"; bad=1
  else echo "PASS  $name  $took"; fi
done
exit $bad
