#!/usr/bin/env bash
# Build the dav1d decoder plugin: plugins/dav1d/build/libomx_dav1d.so, where a source checkout's registry finds it
# (plugins/*/build/; or put it in a folder of OMXCORE_PLUGIN_PATH). Needs a C compiler and libdav1d's headers (dav1d/dav1d.h:
# the system's `dav1d` package, or DAV1D_CFLAGS="-I<dir>"); libdav1d itself is opened at run time (libdav1d.so.<API major>).
# Usage: bash plugins/dav1d/build.sh [output.so]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$here/build/libomx_dav1d.so}"
cc="${CC:-$(command -v cc || command -v gcc || command -v clang)}"
cflags="${DAV1D_CFLAGS:-$(pkg-config --cflags dav1d 2> /dev/null || true)}"
mkdir -p "$(dirname "$out")"
tmp="$out.tmp.$$"
"$cc" -std=c11 -D_GNU_SOURCE -O2 -fPIC -shared -fvisibility=hidden -Wall -Wextra -Werror $cflags -I "$root/include" \
  "$here/dav1d_plugin.c" -o "$tmp" -ldl -lpthread
mv -f "$tmp" "$out"                       # published by rename: a scan never reads a half-written library
echo "built $out"
