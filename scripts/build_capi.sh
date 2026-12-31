#!/usr/bin/env bash
# V1-002: build the unified C-ABI shared library (`build/libomxcore.so` on Linux, `build/libomxcore.dylib` +
# `build/libomxmetal.dylib` on macOS arm64) from the single export root `mojo/capi/libomxcore.mojo` + helpers
# (`_core_impl.mojo`, `_handles.mojo`), headers `include/omxcore.h` and `include/omxcore_robot.h`.
#
# Usage:  pixi run bash scripts/build_capi.sh [output_lib]
#
# Skipped when the library is newer than its sources and the packages (tracked by `<out>.stamp`).
# Published atomically via rename, then verified by `scripts/check_capi_symbols.py` (100% header-to-nm parity,
# zero Python linkage, and Mach-O minos <= 15.0 + __DATA_CONST.__const guard on macOS).
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
uname_s="$(uname)"
uname_m="$(uname -m)"
if [ "$uname_s" = "Darwin" ]; then
  default_out="$root/build/libomxcore.dylib"
else
  default_out="$root/build/libomxcore.so"
fi
out="${1:-$default_out}"
out_dir="$(dirname "$out")"

export TMPDIR="${MXFRAME_TEST_TMPDIR:-$HOME/.cache/mxframe-test-tmp}"
mkdir -p "$TMPDIR" "$root/build" "$out_dir"

bash "$root/scripts/build_mojo_pkg.sh" > "$root/build/pkg-build.log" 2>&1 \
  || { grep -E "error:" -A4 "$root/build/pkg-build.log" | head -40; exit 1; }
. "$root/scripts/gpu_target.sh"

TARGET_CPU_FLAGS=()
if [ "$uname_s" = "Linux" ] && [ "$uname_m" = "x86_64" ]; then
  TARGET_CPU_FLAGS=(--target-cpu "${OMX_TARGET_CPU:-x86-64-v3}")
fi

metal_tmp=""
tmp=""
trap 'rm -f "$metal_tmp" "$tmp"' EXIT

if [ "$uname_s" = "Darwin" ]; then
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
  if [ "$uname_m" = "arm64" ] && [ -f "$root/c/omx_metal_jit.m" ]; then
    metal_out="$out_dir/libomxmetal.dylib"
    if [ ! -f "$metal_out" ] || [ "$root/c/omx_metal_jit.m" -nt "$metal_out" ]; then
      metal_tmp="$(mktemp "$out_dir/.libomxmetal.XXXXXX")"
      clang -O3 -fobjc-arc -shared \
        -mmacosx-version-min="$MACOSX_DEPLOYMENT_TARGET" \
        -Wl,-headerpad_max_install_names \
        -install_name @rpath/libomxmetal.dylib \
        -framework Metal -framework Foundation \
        "$root/c/omx_metal_jit.m" -o "$metal_tmp"
      chmod 755 "$metal_tmp"
      mv -f "$metal_tmp" "$metal_out"
      metal_tmp=""
    fi
  fi
fi

sha1() { if command -v sha1sum > /dev/null; then sha1sum; else shasum; fi; }
stamp="$( { mojo --version 2>/dev/null; cat "$root"/mojo/capi/*.mojo "$root/build/packages/omxcore_robot.mojoc.stamp" "$0" "$root/scripts/gpu_target.sh"; echo "${OMX_GPU_FLAG[*]:-}|${TARGET_CPU_FLAGS[*]:-}|${MACOSX_DEPLOYMENT_TARGET:-}"; } | sha1 | cut -c1-40 )"

if [ -f "$out" ] && [ "$(cat "$out.stamp" 2>/dev/null)" = "$stamp" ]; then
  echo "$out is up to date"
else
  tmp="$(mktemp "$out_dir/.libomxcore.XXXXXX")"
  EXTRA_LINK_FLAGS=()
  if [ "$uname_s" = "Darwin" ]; then
    EXTRA_LINK_FLAGS=(-Xlinker -headerpad_max_install_names)
  fi
  # -D MXFRAME_NO_CODECS: Parquet decompression runs in Mojo (codec.mojo), so zero external libzstd/libsnappy deps
  # -j 1: Mojo 1.3.0 compiles a shared library in parallel pieces and can lose functions between them (2026-12-27: five
  # undefined omxcore:: symbols, and the link still succeeded). One piece loses nothing; the load below proves it.
  # Compile from $root with relative paths so build-host directories (/home/..., /Users/...) do not leak into the binary.
  (cd "$root" && mojo build --disable-warnings ${OMX_GPU_FLAG[@]+"${OMX_GPU_FLAG[@]}"} ${TARGET_CPU_FLAGS[@]+"${TARGET_CPU_FLAGS[@]}"} ${EXTRA_LINK_FLAGS[@]+"${EXTRA_LINK_FLAGS[@]}"} -D MXFRAME_NO_CODECS -j 1 mojo/capi/libomxcore.mojo -I build/packages --emit shared-lib -o "$tmp")
  if [ "$uname_s" = "Linux" ]; then
    patchelf --set-rpath '$ORIGIN/../.pixi/envs/default/lib:$ORIGIN' "$tmp"
  elif [ "$uname_s" = "Darwin" ]; then
    install_name_tool -id "@rpath/$(basename "$out")" "$tmp"
    existing_rpaths="$(otool -l "$tmp" | awk '/cmd LC_RPATH/{f=2} f>0{if($1=="path")print $2; f--}')"
    for rp in "@loader_path" "@loader_path/../.pixi/envs/default/lib"; do
      if ! printf '%s\n' "$existing_rpaths" | grep -Fxq "$rp"; then
        install_name_tool -add_rpath "$rp" "$tmp"
      fi
    done
  fi
  chmod 755 "$tmp"
  mv -f "$tmp" "$out"
  tmp=""
  echo "$stamp" > "$out.stamp"
  echo "built $out"
fi

# Verify 100% header/nm symbol parity, zero Python linkage, and macOS Mach-O minos / __DATA_CONST guard
if [ "$uname_s" = "Darwin" ]; then
  python3 "$root/scripts/check_capi_symbols.py" --check-macho "$out" "$root/include/omxcore.h" "$root/include/omxcore_robot.h"
else
  python3 "$root/scripts/check_capi_symbols.py" "$out" "$root/include/omxcore.h" "$root/include/omxcore_robot.h"
fi
