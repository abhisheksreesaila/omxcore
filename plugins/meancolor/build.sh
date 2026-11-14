#!/usr/bin/env bash
# Build the meancolor embedder plugin: plugins/meancolor/build/libomx_meancolor.so (.dylib on macOS), where the engine's
# registry finds it in a source checkout (plugins/*/build/). Elsewhere, copy the library into a folder of OMXCORE_PLUGIN_PATH.
#
# Usage: bash plugins/meancolor/build.sh [output]      (needs a C compiler: cc, gcc or clang; no other dependency)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
ext=so; [ "$(uname)" = "Darwin" ] && ext=dylib
out="${1:-$here/build/libomx_meancolor.$ext}"
cc="${CC:-$(command -v cc || command -v gcc || command -v clang)}"
mkdir -p "$(dirname "$out")"
tmp="$(mktemp "$(dirname "$out")/.meancolor.XXXXXX")"     # built aside, published by rename: a scan never sees half a file
trap 'rm -f "$tmp"' EXIT
"$cc" -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC -I "$root/include" "$here/meancolor.c" -o "$tmp" -lm
mv -f "$tmp" "$out"
echo "built $out"
