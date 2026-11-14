#!/usr/bin/env bash
# F-230: build the robot C interface, build/libomxcore_robot.so (source mojo/capi/omxcore_robot.mojo, header
# include/omxcore_robot.h), against the Mojo package build/omxcore.mojoc.
#
# Usage:  pixi run bash scripts/build_robot_capi.sh [output.so]     (default: build/libomxcore_robot.so)
#
# Skipped when the library is newer than its sources and the package (the stamp holds their hash). The library is
# built in a private temporary file and published by rename, so a test or a program loading it never sees half a
# file. Then the relocatable RUNPATH (scripts/set_runpath.sh: $ORIGIN/../.pixi/envs/default/lib first, so
# build/ in a checkout finds the Mojo runtime of its own pixi env). Not committed: build/ is a build output.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:-$root/build/libomxcore_robot.so}"
export TMPDIR="${MXFRAME_TEST_TMPDIR:-$HOME/.cache/mxframe-test-tmp}"   # compiler temporaries off the shared /tmp
mkdir -p "$TMPDIR" "$root/build" "$(dirname "$out")"
bash "$root/scripts/build_mojo_pkg.sh" > "$root/build/pkg-build.log" 2>&1 \
  || { grep -E "error:" -A4 "$root/build/pkg-build.log" | head -40; exit 1; }
sha1() { if command -v sha1sum > /dev/null; then sha1sum; else shasum; fi; }
stamp="$( { mojo --version 2>/dev/null; cat "$root/mojo/capi/omxcore_robot.mojo" "$root/build/omxcore.mojoc.stamp" "$0"; } | sha1 | cut -c1-40)"
if [ -f "$out" ] && [ "$(cat "$out.stamp" 2>/dev/null)" = "$stamp" ]; then
  echo "$out is up to date"
  exit 0
fi
tmp="$(mktemp "$(dirname "$out")/.libomxcore_robot.XXXXXX")"
trap 'rm -f "$tmp"' EXIT
mojo build --disable-warnings "$root/mojo/capi/omxcore_robot.mojo" -I "$root/build" --emit shared-lib -o "$tmp"
if [ "$(uname)" = "Linux" ]; then
  bash "$root/scripts/set_runpath.sh" "$tmp" > /dev/null
fi
chmod 755 "$tmp"
mv -f "$tmp" "$out"
echo "$stamp" > "$out.stamp"
echo "built $out"
