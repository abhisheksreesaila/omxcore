#!/usr/bin/env bash
# Compatibility wrapper over `scripts/build_capi.sh` (V1-002): builds the unified `build/libomxcore.{so,dylib}`
# and keeps `build/libomxcore_robot.{so,dylib}` pointing to it so `-lomxcore_robot` and `OMXCORE_ROBOT_LIB`
# callers share the single in-process engine library without breaking.
#
# Usage:  pixi run bash scripts/build_robot_capi.sh [output.so]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ "$(uname)" = "Darwin" ]; then
  ext="dylib"
else
  ext="so"
fi

if [ $# -ge 1 ]; then
  exec bash "$root/scripts/build_capi.sh" "$1"
fi

bash "$root/scripts/build_capi.sh"
ln -sf "libomxcore.${ext}" "$root/build/libomxcore_robot.${ext}"
