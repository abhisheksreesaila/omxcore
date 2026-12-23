#!/usr/bin/env bash
# Build the VideoToolbox decoder plugin (macOS): plugins/videotoolbox/build/libomx_videotoolbox.dylib, where a source checkout's registry
# finds it (plugins/*/build/; or put it in a folder of OMXCORE_PLUGIN_PATH). Needs Apple's command line tools (xcode-select --install).
# Usage: bash plugins/videotoolbox/build.sh [output.dylib]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
[ "$(uname)" = "Darwin" ] || { echo "plugins/videotoolbox: macOS only" >&2; exit 1; }
out="${1:-$here/build/libomx_videotoolbox.dylib}"
mkdir -p "$(dirname "$out")"
tmp="$out.tmp.$$"
/usr/bin/clang -std=c11 -O2 -dynamiclib -fvisibility=hidden -Wall -Wextra -Werror -I "$root/include" -install_name @rpath/libomx_videotoolbox.dylib \
  "$here/videotoolbox_plugin.c" -o "$tmp" -framework VideoToolbox -framework CoreMedia -framework CoreVideo -framework CoreFoundation
mv -f "$tmp" "$out"                       # published by rename: a scan never reads a half-written library
echo "built $out"
