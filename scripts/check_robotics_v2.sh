#!/usr/bin/env bash
# Single-threaded milestone checker for Robotics v2 & GPU Unlock (docs/goals/robotics-gpu-v2/GOAL.md).
# Strictly obeys the unattended thermal/PSU guardrail: sequential checks, -n0 only, zero benchmarks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TARGET="${1:-all}"
FAILS=0

run_gate() {
    local name="$1"
    shift
    echo "=== Gate: $name ==="
    if "$@"; then
        echo "PASS: $name"
    else
        echo "FAIL: $name"
        FAILS=$((FAILS + 1))
    fi
}

check_static() {
    python3 scripts/check_list_lifetimes.py
    python3 scripts/check_robot_layers.py
    pixi run python scripts/check_robot_surface.py
    pixi run python scripts/build_robotics_docs.py --check
}

check_m1() {
    test -f tests/test_f251_loader.py
    pixi run pytest -n0 tests/test_robot_surface.py tests/test_robot_no_torch.py tests/test_f251_loader.py
    pixi run -e robotics pytest tests/test_robot_no_torch.py tests/test_f251_loader.py tests/test_robot_examples.py -k "loader or Batch or every_public_name or no_module or nothing_imports"
}

check_m2() {
    test -f tests/test_f252_serve.py
    pixi run pytest -n0 tests/test_f252_serve.py
}

check_m3() {
    test -f tests/test_f215_gpu_float.py
    pixi run pytest -n0 tests/test_f215_gpu_float.py
}

case "$TARGET" in
    static) run_gate "static" check_static ;;
    m1)     run_gate "static" check_static; run_gate "M1 (F-251)" check_m1 ;;
    m2)     run_gate "static" check_static; run_gate "M2 (F-252)" check_m2 ;;
    m3)     run_gate "static" check_static; run_gate "M3 (F-215 GPU float/regs)" check_m3 ;;
    all)
        run_gate "static" check_static
        run_gate "M1 (F-251)" check_m1
        run_gate "M2 (F-252)" check_m2
        run_gate "M3 (F-215 GPU float/regs)" check_m3
        ;;
    *)
        echo "usage: $0 [static|m1|m2|m3|all]" >&2
        exit 2
        ;;
esac

exit "$FAILS"
