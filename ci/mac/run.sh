#!/usr/bin/env bash
# F-181: the Apple GPU check on a macos-26 runner (.github/workflows/apple-gpu.yml). Writes out/report.txt:
# the probe's PROBE lines, pyarrow's R lines and the engine's ENGINE / Q lines (scripts/check_apple_gpu.py reads them).
# The runner's GPU is virtual: MAX needs M1's Metal family named (--target-accelerator metal:1). Its timings mean nothing.
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
out="$root/out"; mkdir -p "$out" "$root/build"
cd "$root/ci/mac"
export OMX_GPU_TARGET="${OMX_ACCEL:-metal:1}"
. "$root/scripts/gpu_target.sh"          # the same flags as the wheel's build
accel=("${OMX_GPU_FLAG[@]}"); [ "$OMX_GPU_TARGET" = none ] && accel=()
{ sw_vers; sysctl -n machdep.cpu.brand_string; } > "$out/macos.txt" 2>&1
pixi run mojo --version > "$out/mojo-version.txt" 2>&1

echo "== probe"
pixi run mojo run --disable-warnings "${accel[@]}" probe_metal.mojo > "$out/probe.txt" 2>&1 || echo "PROBE EXIT: $?" >> "$out/probe.txt"
cat "$out/probe.txt"

echo "== package"   # precompile mojo/omxcore (including kernels/ and robot/ subpackages)
pixi run mojo precompile --disable-warnings "$root/mojo/omxcore" -o "$root/build/omxcore.mojoc" > "$out/package.txt" 2>&1 \
  && echo "PACKAGE: ok" >> "$out/package.txt" || echo "PACKAGE: failed" >> "$out/package.txt"
tail -3 "$out/package.txt"

echo "== data and pyarrow's answers"
pixi run python orders.py "$root/build/orders.csv" "${OMX_ROWS:-1000000}" > "$out/ref.txt" 2>&1
tail -3 "$out/ref.txt"

echo "== engine"
# the run-time GPU compiler, next to the program that opens it
clang -O3 -fobjc-arc -shared -install_name @rpath/libomxmetal.dylib -framework Metal -framework Foundation \
  "$root/c/omx_metal_jit.m" -o "$root/build/libomxmetal.dylib" || { echo "FAIL: libomxmetal did not build"; exit 1; }
if pixi run mojo build --disable-warnings "${accel[@]}" -I "$root/build" engine_check.mojo -o "$root/build/engine_check" > "$out/engine-build.txt" 2>&1; then
  "$root/build/engine_check" "$root/build/orders.csv" > "$out/engine.txt" 2>&1 || echo "ENGINE EXIT: $?" >> "$out/engine.txt"
else
  echo "ENGINE BUILD: failed" > "$out/engine.txt"; grep -E "error" -A3 "$out/engine-build.txt" | head -60 >> "$out/engine.txt"
fi
cat "$out/engine.txt"
cat "$out/probe.txt" "$out/package.txt" "$out/ref.txt" "$out/engine.txt" > "$out/report.txt"
mkdir -p "$out/crashes" && cp ~/Library/Logs/DiagnosticReports/*engine_check* "$out/crashes/" 2>/dev/null
# The report is written either way; the job fails unless the package built and the engine answered every query on the GPU.
grep -q "^PACKAGE: ok" "$out/package.txt" || { echo "FAIL: the package did not build"; exit 1; }
grep -qE "ENGINE (EXIT|BUILD: failed)" "$out/engine.txt" && { echo "FAIL: the engine check"; exit 1; }
python3 - "$root" "$out/report.txt" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/scripts")
import check_apple_gpu as c                      # the same checks as the goal's: probe, device, every answer equal pyarrow's
text = open(sys.argv[2], errors="replace").read()
bad = 0
for name in ("m1", "m3", "m4"):
    ok, why = getattr(c, name)(text)
    print("PASS" if ok else "FAIL", name, why); bad += not ok
sys.exit(bad)
PY
