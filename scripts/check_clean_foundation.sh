#!/usr/bin/env bash
# docs/goals/clean-foundation/GOAL.md: PASS or FAIL for each milestone. The full suites and the speed comparison are run apart (journal.md there).
# Usage: pixi run bash scripts/check_clean_foundation.sh [app checkout]
set -uo pipefail
cd "$(dirname "$0")/.."
app="${1:-/mnt/data/worktrees/omx-clean-engine}"
bash scripts/build_mojo_pkg.sh > /dev/null || { echo "FAIL the packages do not build"; exit 1; }
fail=0
say() { if [ "$1" -eq 0 ]; then echo "PASS $2"; else echo "FAIL $2"; fail=1; fi; }
! [ -e mojo/omxcore/robot ] && python3 scripts/check_robot_layers.py && python3 -m pytest -q tests/test_robot_packages.py tests/test_robot_layers.py > /dev/null
say $? "M1 the core builds and works without robotics; robotics uses only its public names; the old names still build"
python3 -m pytest -q tests/test_mojo_list_parquet.py > /dev/null
say $? "M2 the public Parquet functions answer as pyarrow"
python3 - "$app" <<'PY'
import re, sys
from pathlib import Path
bad = []
for d in ("mojoui", "examples", "hosts", "tests", "themes"):
    for p in (Path(sys.argv[1]) / d).rglob("*.mojo"):
        for m in re.finditer(r"^\s*(?:from|import) ((?:omxcore|mxframe)[\w.]*)(?: import (\([^)]*\)|[^\n]*))?", re.sub(r"#[^\n]*", "", p.read_text()), re.M):
            if re.search(r"(^|\.)_|^(omxcore|mxframe)\.robot", m[1]) or m[1].startswith("mxframe") or re.search(r"(?<!\w)_\w", m[2] or ""):
                bad.append(f"{p}: {m[0].strip()[:120]}")
print("\n".join(bad))
sys.exit(bool(bad))
PY
say $? "M3a Om Explorer uses only public engine names"
(cd "$app" && bin=build/f313/test_robot_import && [ -x "$bin" ] && [ "$bin" -nt vendor/omxcore_robot.mojoc ] && timeout 60 pixi run --manifest-path pixi.toml "$bin")  # (in the app's own environment: Flare finds its shims there)
say $? "M3b a program of Om Explorer's, on the new packages, searches the pool and opens a robot dataset"
exit $fail
