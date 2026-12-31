#!/usr/bin/env bash
# Build one Mojo program against the packages (build/packages: omxcore, omxcore_robot), with the codec libraries linked.
# OMX_BUNDLE=1: against the old-name bundles instead (build/omxcore.mojoc with omxcore.robot in it, build/mxframe.mojoc).
# Usage: bash scripts/mojo_build.sh <source.mojo> <output binary> [--no-package]
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export TMPDIR="${MXFRAME_TEST_TMPDIR:-$HOME/.cache/mxframe-test-tmp}"   # compiler temporaries off the shared /tmp tmpfs
mkdir -p "$TMPDIR" "$root/build"
[ "${3:-}" = "--no-package" ] || bash "$root/scripts/build_mojo_pkg.sh" > "$root/build/pkg-build.log" 2>&1 \
  || { grep -E "error:" -A4 "$root/build/pkg-build.log" | head -40; exit 1; }
packages="$root/build/packages"; [ -z "${OMX_BUNDLE:-}" ] || packages="$root/build"
lib="$root/.pixi/envs/default/lib"
. "$root/scripts/gpu_target.sh"
mojo build --disable-warnings ${OMX_GPU_FLAG[@]+"${OMX_GPU_FLAG[@]}"} ${MXFRAME_BUILD_FLAGS:-} "$1" -I "$packages" -Xlinker -L"$lib" -Xlinker -lzstd -Xlinker -lsnappy \
  -Xlinker -rpath -Xlinker "$lib" -o "$2"
