#!/usr/bin/env bash
# Build a self-contained omxcore platform wheel (`py3-none-manylinux_2_35_x86_64` on Linux,
# `py3-none-macosx_15_0_arm64` on macOS arm64) bundling `libomxcore` + the 4 Modular Mojo runtime
# libraries (plus `libomxmetal.dylib` on macOS) into `omxcore/_libs/` without polluting git.
#
# Usage:
#   pixi run bash scripts/build_wheel.sh [--out-dir dist] [--skip-build]
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out_dir="$root/dist"
skip_build=0

while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir) out_dir="$2"; shift 2 ;;
    --skip-build) skip_build=1; shift ;;
    *) echo "Usage: $0 [--out-dir DIR] [--skip-build]" >&2; exit 2 ;;
  esac
done

os="$(uname -s)"
arch="$(uname -m)"

if [ "$os" = "Linux" ] && [ "$arch" = "x86_64" ]; then
  ext="so"
  plat_tag="manylinux_2_35_x86_64"
elif [ "$os" = "Darwin" ] && [ "$arch" = "arm64" ]; then
  ext="dylib"
  plat_tag="macosx_15_0_arm64"
else
  echo "build_wheel.sh: unsupported host platform ${os}/${arch} (expected Linux/x86_64 or Darwin/arm64)" >&2
  exit 1
fi

if [ "$skip_build" -eq 0 ]; then
  bash "$root/scripts/build_capi.sh"
fi

core_lib="$root/build/libomxcore.$ext"
if [ ! -f "$core_lib" ]; then
  echo "build_wheel.sh: missing $core_lib (run without --skip-build)" >&2
  exit 1
fi

# Locate the 4 Modular Mojo runtime libraries in the active conda/pixi environment.
rt_names=(
  "libKGENCompilerRTShared.$ext"
  "libAsyncRTMojoBindings.$ext"
  "libMSupportGlobals.$ext"
  "libAsyncRTRuntimeGlobals.$ext"
)

find_rt_dir() {
  local cand
  for cand in \
    "${CONDA_PREFIX:-}/lib" \
    "$root/.pixi/envs/default/lib" \
    "$(dirname "$(command -v mojo 2>/dev/null || echo /nonexistent)")/../lib"
  do
    if [ -n "$cand" ] && [ -f "$cand/${rt_names[0]}" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

rt_dir="$(find_rt_dir)" || {
  echo "build_wheel.sh: could not locate ${rt_names[0]} (run inside pixi env)" >&2
  exit 1
}

stage="$(mktemp -d "${TMPDIR:-/tmp}/omxcore-wheel.XXXXXX")"
trap 'rm -rf "$stage"' EXIT

mkdir -p "$stage/python/omxcore/_libs" "$out_dir"
cp "$root/pyproject.toml" "$root/setup.py" "$root/README.md" "$root/LICENSE" "$root/THIRD_PARTY_NOTICES.md" "$stage/"
[ -f "$root/CHANGELOG.md" ] && cp "$root/CHANGELOG.md" "$stage/"
cp -R "$root/python/omxcore/." "$stage/python/omxcore/"
find "$stage/python/omxcore" -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
find "$stage/python/omxcore" -name '*.pyc' -delete 2>/dev/null || true

libs_dir="$stage/python/omxcore/_libs"
cp -L "$core_lib" "$libs_dir/libomxcore.$ext"
for rt in "${rt_names[@]}"; do
  if [ ! -f "$rt_dir/$rt" ]; then
    echo "build_wheel.sh: missing runtime library $rt_dir/$rt" >&2
    exit 1
  fi
  cp -L "$rt_dir/$rt" "$libs_dir/$rt"
done

if [ "$os" = "Linux" ]; then
  if ! command -v patchelf >/dev/null 2>&1; then
    echo "build_wheel.sh: patchelf is required on Linux" >&2
    exit 1
  fi
  for f in "$libs_dir"/*.so; do
    chmod u+w "$f"
    patchelf --force-rpath --set-rpath '$ORIGIN' "$f"
  done
else
  metal_lib="$root/build/libomxmetal.dylib"
  if [ ! -f "$metal_lib" ]; then
    echo "build_wheel.sh: missing $metal_lib on macOS arm64" >&2
    exit 1
  fi
  cp -L "$metal_lib" "$libs_dir/libomxmetal.dylib"

  # Keep @rpath/<name> install names (same length or shorter than prebuilt Modular dylibs, avoiding
  # headerpad overflow), rewrite any absolute bundled dylib refs to @rpath/<name>, strip build-host
  # LC_RPATH entries, add @loader_path once, and ad-hoc re-sign every dylib.
  for f in "$libs_dir"/*.dylib; do
    chmod u+w "$f"
    bn="$(basename "$f")"
    cur_id="$(otool -D "$f" | tail -n +2 | head -n 1)"
    if [ "$cur_id" != "@rpath/$bn" ] && [ "$cur_id" != "@loader_path/$bn" ]; then
      install_name_tool -id "@rpath/$bn" "$f"
    fi
    deps="$(otool -L "$f" | tail -n +2 | awk '{print $1}')"
    while IFS= read -r dep; do
      [ -n "$dep" ] || continue
      dep_bn="$(basename "$dep")"
      if [ -f "$libs_dir/$dep_bn" ] && [ "$dep" != "@rpath/$dep_bn" ] && [ "$dep" != "@loader_path/$dep_bn" ]; then
        install_name_tool -change "$dep" "@rpath/$dep_bn" "$f"
      fi
    done <<< "$deps"
    rpaths="$(otool -l "$f" | awk '/cmd LC_RPATH/{f=1; next} f && /path /{sub(/^.*path /, ""); sub(/ \(offset .*\)$/, ""); print; f=0}')"
    while IFS= read -r rp; do
      [ -n "$rp" ] || continue
      install_name_tool -delete_rpath "$rp" "$f"
    done <<< "$rpaths"
    install_name_tool -add_rpath "@loader_path" "$f"
    codesign --force --sign - "$f"
  done
fi

# Build the wheel with Python stdlib + setuptools (no network isolation downloads) and retag to the exact target platform.
python3 - "$stage" "$out_dir" "$plat_tag" <<'PY'
import base64
import csv
import hashlib
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

stage = Path(sys.argv[1])
out_dir = Path(sys.argv[2]).resolve()
plat_tag = sys.argv[3]

wheel_stage = stage / "_whl_out"
wheel_stage.mkdir(parents=True, exist_ok=True)

# Build using setuptools via PEP 517 or setup.py bdist_wheel
res = subprocess.run(
    [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(wheel_stage), str(stage)],
    capture_output=True,
    text=True,
)
if res.returncode != 0:
    # Fallback when pip is absent in a minimal env: build directly via setuptools.build_meta
    res2 = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import os, setuptools.build_meta as bm; os.chdir({str(stage)!r}); print(bm.build_wheel({str(wheel_stage)!r}))",
        ],
        capture_output=True,
        text=True,
    )
    if res2.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr + res2.stdout + res2.stderr)
        sys.exit(1)

whls = sorted(wheel_stage.glob("omxcore-*.whl"))
if len(whls) != 1:
    raise SystemExit(f"Expected 1 built wheel, found {whls}")
src_whl = whls[0]

# Retag wheel cleanly to py3-none-<plat_tag> and rewrite WHEEL + RECORD with accurate SHA-256 digests.
parts = src_whl.stem.split("-")
name_ver = "-".join(parts[:2])
final_whl = out_dir / f"{name_ver}-py3-none-{plat_tag}.whl"
if final_whl.exists():
    final_whl.unlink()

with zipfile.ZipFile(src_whl, "r") as zin, zipfile.ZipFile(final_whl, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    dist_info = next(n.split("/")[0] for n in zin.namelist() if n.endswith(".dist-info/WHEEL"))
    records: list[tuple[str, str, str]] = []
    for info in zin.infolist():
        fname = info.filename
        if fname == f"{dist_info}/RECORD":
            continue
        data = zin.read(fname)
        if fname == f"{dist_info}/WHEEL":
            lines = [ln for ln in data.decode("utf-8").splitlines() if not ln.startswith("Tag:")]
            lines.append(f"Tag: py3-none-{plat_tag}")
            data = ("\n".join(lines) + "\n").encode("utf-8")
        # Preserve permissions for shared libraries
        new_info = zipfile.ZipInfo(fname, date_time=info.date_time)
        new_info.compress_type = zipfile.ZIP_DEFLATED
        new_info.external_attr = info.external_attr
        zout.writestr(new_info, data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        records.append((fname, f"sha256={digest}", str(len(data))))

    rec_name = f"{dist_info}/RECORD"
    records.append((rec_name, "", ""))
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerows(records)
    zout.writestr(rec_name, buf.getvalue().encode("utf-8"))

size_mb = final_whl.stat().st_size / (1024 * 1024)
print(f"Built {final_whl} ({size_mb:.2f} MiB)")
PY

pkg_ver="$(python3 -c 'import tomllib, pathlib; print(tomllib.loads(pathlib.Path("'"$root"'/pyproject.toml").read_text())["project"]["version"])')"
python3 "$root/scripts/verify_wheel.py" "$out_dir/omxcore-${pkg_ver}-py3-none-${plat_tag}.whl"
