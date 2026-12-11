#!/usr/bin/env bash
# Build mojo/tools/vector_probe.mojo against the package (default env): pixi run bash scripts/robotics/build_vector_probe.sh
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
export TMPDIR="${MXFRAME_TEST_TMPDIR:-$HOME/.cache/mxframe-test-tmp}"
mkdir -p "$TMPDIR"
bash "$root/scripts/build_mojo_pkg.sh" > "$root/build/pkg-build.log" 2>&1
lib="$root/.pixi/envs/default/lib"
. "$root/scripts/gpu_target.sh"
mojo build --disable-warnings ${OMX_GPU_FLAG[@]+"${OMX_GPU_FLAG[@]}"} "$root/mojo/tools/vector_probe.mojo" -I "$root/build" -Xlinker -L"$lib" -Xlinker -lzstd -Xlinker -lsnappy \
  -Xlinker -rpath -Xlinker "$lib" -o "$root/build/vector_probe"
