#!/usr/bin/env python3
"""Verify a built omxcore wheel against all V1-006 packaging, binary, and licensing invariants.

Checks:
  1. Wheel tag (`py3-none-manylinux_2_35_x86_64` or `py3-none-macosx_15_0_arm64`) and size (< 25 MiB)
  2. METADATA: Name == omxcore, Version == pyproject.toml's, ZERO unconditional Requires-Dist (extras only)
  3. Required files: omxcore/__init__.py, py.typed, robot/py.typed, LICENSE, THIRD_PARTY_NOTICES.md,
     libomxcore + the 7 Modular Mojo runtime libs (+ libomxmetal.dylib on macOS)
  4. Linux ELF audit: RPATH/RUNPATH == $ORIGIN on every .so, raw binary string scan for leaked
     .pixi / /home/ / /Users/ / /runner/ / conda-bld paths, zero libpython / libNVPTX deps,
     max GLIBC <= 2.35, max GLIBCXX <= 3.4.30; runs `auditwheel show` if installed and
     `scripts/check_capi_symbols.py`
  5. macOS Mach-O audit: LC_BUILD_VERSION minos <= 15.0 on every .dylib, strict otool -L allowlist
     (@rpath/@loader_path bundled libs, /usr/lib/, /System/ only), LC_RPATH == ['@loader_path'],
     raw binary string scan for leaked host paths, runs `scripts/check_capi_symbols.py --check-macho`
  6. Runs `twine check` if twine is installed.

Usage:
    python3 scripts/verify_wheel.py dist/omxcore-*-py3-none-*.whl
"""
from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
MAX_WHEEL_MB = 25.0
MAX_GLIBC = (2, 35)
MAX_GLIBCXX = (3, 4, 30)
FORBIDDEN_PATHS = (".pixi", "/home/", "/Users/", "/runner/", "conda-bld", "libpython", "libNVPTX")
RT_BASES = (
    "libKGENCompilerRTShared",
    "libAsyncRTMojoBindings",
    "libMSupportGlobals",
    "libAsyncRTRuntimeGlobals",
    "libLLVMSupport",
    "libMDriver",
    "libMDriverCompilation",
)


def parse_ver(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split("."))


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def check_elf(lib: Path, all_bundled: set[str]) -> None:
    # Check RUNPATH/RPATH and NEEDED via readelf
    r = subprocess.run(["readelf", "-d", str(lib)], capture_output=True, text=True, check=True)
    needed: list[str] = []
    rpaths: list[str] = []
    for ln in r.stdout.splitlines():
        m = re.search(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", ln)
        if m:
            needed.append(m.group(1))
        m = re.search(r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath):\s+\[([^\]]+)\]", ln)
        if m:
            rpaths.append(m.group(1))

    if rpaths != ["$ORIGIN"]:
        fail(f"{lib.name}: expected RPATH/RUNPATH ['$ORIGIN'], got {rpaths}")
    for dep in needed:
        for bad in FORBIDDEN_PATHS:
            if bad in dep:
                fail(f"{lib.name}: forbidden DT_NEEDED {dep!r}")
        if dep not in all_bundled and not dep.startswith(
            ("libc.so.", "libm.so.", "libdl.so.", "libpthread.so.", "librt.so.", "libstdc++.so.", "libgcc_s.so.", "ld-linux")
        ):
            fail(f"{lib.name}: unexpected unbundled DT_NEEDED {dep!r}")

    # Check max GLIBC / GLIBCXX symbol versions
    rv = subprocess.run(["readelf", "-V", str(lib)], capture_output=True, text=True, check=True)
    for m in re.finditer(r"Name:\s+GLIBC_(\d+\.\d+(?:\.\d+)?)", rv.stdout):
        v = parse_ver(m.group(1))
        if v > MAX_GLIBC:
            fail(f"{lib.name}: requires GLIBC_{m.group(1)} > {MAX_GLIBC}")
    for m in re.finditer(r"Name:\s+GLIBCXX_(\d+\.\d+(?:\.\d+)?)", rv.stdout):
        v = parse_ver(m.group(1))
        if v > MAX_GLIBCXX:
            fail(f"{lib.name}: requires GLIBCXX_{m.group(1)} > {MAX_GLIBCXX}")


def check_binary_strings(lib: Path) -> None:
    """Scan raw binary strings for leaked build-host or pixi/conda paths.

    Zero `.pixi` or `conda-bld` strings are allowed anywhere in any bundled binary.
    Zero `/home/`, `/Users/`, or `/runner/` strings are allowed in runtime libraries,
    and in `libomxcore.{so,dylib}` only compile-time `*.mojo` source-location literals
    emitted by Mojo (which lacks `-ffile-prefix-map`) are permitted.
    """
    raw = lib.read_bytes()
    for needle in (b".pixi", b"conda-bld"):
        idx = raw.find(needle)
        if idx >= 0:
            snippet = raw[max(0, idx - 24):min(len(raw), idx + 64)].decode("ascii", errors="replace")
            fail(f"{lib.name}: leaked {needle.decode()!r} path in binary ({snippet!r})")

    is_core = lib.name.startswith("libomxcore.")
    pat = re.compile(rb"[ -~]{0,120}(?:/home/|/Users/|/runner/)[ -~]{0,120}")
    for m in pat.finditer(raw):
        s = m.group(0).decode("ascii", errors="replace")
        # In libomxcore, Mojo 1.1.0 embeds canonicalized `*.mojo` source-location strings in .rodata.
        if is_core and s.endswith(".mojo"):
            continue
        fail(f"{lib.name}: leaked non-.mojo build-host path in binary ({s!r})")


def check_macho(lib: Path, all_bundled: set[str]) -> None:
    r = subprocess.run(["otool", "-L", str(lib)], capture_output=True, text=True, check=True)
    for ln in r.stdout.splitlines()[1:]:
        dep = ln.strip().split(" ", 1)[0]
        for bad in FORBIDDEN_PATHS:
            if bad in dep:
                fail(f"{lib.name}: forbidden otool -L entry {dep!r}")
        if dep.startswith(("@rpath/", "@loader_path/")):
            bn = dep.split("/", 1)[1]
            if bn not in all_bundled:
                fail(f"{lib.name}: references unbundled dylib {dep!r} (not in {sorted(all_bundled)})")
        elif dep.startswith(("/usr/lib/", "/System/")):
            continue
        else:
            fail(f"{lib.name}: unallowed non-system otool -L dependency {dep!r}")

    rl = subprocess.run(["otool", "-l", str(lib)], capture_output=True, text=True, check=True)
    rpaths: list[str] = []
    minos_hits: list[str] = []
    for block in re.split(r"^Load command \d+\s*$", rl.stdout, flags=re.M):
        if "cmd LC_RPATH" in block:
            m = re.search(r"^\s*path\s+(.*?)\s*\(offset\s+\d+\)\s*$", block, re.M)
            if m and m.group(1):
                rpaths.append(m.group(1))
        if "cmd LC_BUILD_VERSION" in block:
            m = re.search(r"^\s*minos\s+(\d+\.\d+(?:\.\d+)?)", block, re.M)
            if m:
                minos_hits.append(m.group(1))
    if rpaths != ["@loader_path"]:
        fail(f"{lib.name}: unexpected LC_RPATH {rpaths!r} (expected ['@loader_path'])")
    if not minos_hits:
        fail(f"{lib.name}: missing LC_BUILD_VERSION minos")
    for mv in minos_hits:
        if parse_ver(mv)[:2] > (15, 0):
            fail(f"{lib.name}: minos {mv} > 15.0")


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <path/to/omxcore.whl>", file=sys.stderr)
        return 2

    whl = Path(sys.argv[1]).resolve()
    if not whl.is_file():
        fail(f"wheel not found: {whl}")

    size_mb = whl.stat().st_size / (1024 * 1024)
    if size_mb >= MAX_WHEEL_MB:
        fail(f"wheel size {size_mb:.2f} MiB exceeds {MAX_WHEEL_MB} MiB cap")

    is_linux = whl.name.endswith("-py3-none-manylinux_2_35_x86_64.whl")
    is_macos = whl.name.endswith("-py3-none-macosx_15_0_arm64.whl")
    if not (is_linux or is_macos):
        fail(f"unexpected wheel filename tag: {whl.name}")
    ext = "so" if is_linux else "dylib"

    with zipfile.ZipFile(whl, "r") as zf:
        names = set(zf.namelist())

        # Check METADATA
        meta_path = next((n for n in names if n.endswith(".dist-info/METADATA")), None)
        if not meta_path:
            fail("missing .dist-info/METADATA")
        meta = zf.read(meta_path).decode("utf-8")
        if "Name: omxcore\n" not in meta:
            fail("METADATA missing 'Name: omxcore'")
        if f"Version: {VERSION}\n" not in meta:
            fail(f"METADATA missing 'Version: {VERSION}'")
        for ln in meta.splitlines():
            if ln.startswith("Requires-Dist:") and "; extra ==" not in ln:
                fail(f"unconditional dependency in METADATA: {ln}")

        # Check required Python + license + native library entries
        required = [
            "omxcore/__init__.py",
            "omxcore/_core.py",
            "omxcore/_lib.py",
            "omxcore/_arrow.py",
            "omxcore/_errors.py",
            "omxcore/py.typed",
            "omxcore/robot/__init__.py",
            "omxcore/robot/py.typed",
            f"omxcore/_libs/libomxcore.{ext}",
            # libAsyncRTRuntimeGlobals is named .so on macOS too (Mojo 1.3)
            *(f"omxcore/_libs/{b}.{'so' if b == 'libAsyncRTRuntimeGlobals' else ext}" for b in RT_BASES),
        ]
        if is_macos:
            required.append("omxcore/_libs/libomxmetal.dylib")
        missing = [r for r in required if r not in names]
        if missing:
            fail(f"wheel missing required entries: {missing}")

        if not any(n.endswith("/licenses/LICENSE") or n.endswith("/LICENSE") for n in names):
            fail("wheel missing LICENSE in dist-info")
        for text in ("MODULAR_MAX_LICENSE.txt", "MODULAR_THIRD_PARTY_NOTICES.txt"):
            data = next((zf.read(n) for n in names if n.endswith(f".dist-info/licenses/licenses/{text}")), None)
            if data != (ROOT / "licenses" / text).read_bytes():
                fail(f"wheel missing Modular's terms (licenses/{text})")
        if not any("THIRD_PARTY_NOTICES.md" in n for n in names):
            fail("wheel missing THIRD_PARTY_NOTICES.md in dist-info")

        # Extract native libs into temp dir for ELF / Mach-O & symbol verification
        with tempfile.TemporaryDirectory(prefix="omxcore-verify-") as td:
            td_path = Path(td)
            bundled_files: list[Path] = []
            for n in sorted(names):
                if n.startswith("omxcore/_libs/") and (n.endswith(".so") or n.endswith(".dylib")):
                    out = td_path / Path(n).name
                    out.write_bytes(zf.read(n))
                    out.chmod(0o755)
                    bundled_files.append(out)
            bundled_names = {p.name for p in bundled_files}

            for lib in bundled_files:
                check_binary_strings(lib)

            native_checked = False
            if is_linux and platform.system() == "Linux":
                native_checked = True
                for lib in bundled_files:
                    check_elf(lib, bundled_names)
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "check_capi_symbols.py"),
                        str(td_path / "libomxcore.so"),
                        str(ROOT / "include" / "omxcore.h"),
                        str(ROOT / "include" / "omxcore_robot.h"),
                    ],
                    check=True,
                )
            elif is_macos and platform.system() == "Darwin":
                native_checked = True
                for lib in bundled_files:
                    check_macho(lib, bundled_names)
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "check_capi_symbols.py"),
                        "--check-macho",
                        str(td_path / "libomxcore.dylib"),
                        str(ROOT / "include" / "omxcore.h"),
                        str(ROOT / "include" / "omxcore_robot.h"),
                    ],
                    check=True,
                )
            else:
                print(
                    f"NOTE: skipped native ELF/Mach-O audit for {whl.name} on host {platform.system()}"
                )

    if is_linux and shutil.which("auditwheel"):
        subprocess.run(["auditwheel", "show", str(whl)], check=True)
    if shutil.which("twine"):
        subprocess.run(["twine", "check", str(whl)], check=True)

    print(f"PASS: verified {whl.name} ({size_mb:.2f} MiB, zero unconditional deps, clean native linkage)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
