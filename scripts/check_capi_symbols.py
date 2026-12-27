#!/usr/bin/env python3
"""Verify that a built libomxcore shared library exports every omx_* function declared in its C header(s),
links no Python symbols, and (on macOS with --check-macho) meets minos <= 15.0 with zero bad __DATA_CONST loads."""
from __future__ import annotations

import argparse
import platform
import re
import struct
import subprocess
import sys
from pathlib import Path


def declared_symbols(headers: list[Path]) -> list[str]:
    names: set[str] = set()
    for header in headers:
        text = header.read_text(encoding="utf-8")
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        text = re.sub(r"//[^\n]*", "", text)
        # Skip preprocessor lines (#define, #include, etc.)
        lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
        clean = "\n".join(lines)
        # Exclude struct function-pointer fields like `omx_status (*open)(...)`
        names.update(re.findall(r"\b(omx_\w+)\s*\((?!\*)", clean))
    return sorted(names)


def exported_symbols(lib: Path) -> list[str]:
    is_mac = platform.system() == "Darwin"
    cmd = ["nm", "-gU", str(lib)] if is_mac else ["nm", "-D", "--defined-only", str(lib)]
    out = subprocess.check_output(cmd, text=True)
    syms: set[str] = set()
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) < 3:
            continue
        sym_type, sym_name = parts[-2], parts[-1]
        if sym_type not in ("T", "W"):
            continue
        if is_mac and sym_name.startswith("_"):
            sym_name = sym_name[1:]
        if sym_name.startswith("omx_"):
            syms.add(sym_name)
    return sorted(syms)


def check_no_python(lib: Path) -> list[str]:
    errors: list[str] = []
    is_mac = platform.system() == "Darwin"
    deps_cmd = ["otool", "-L", str(lib)] if is_mac else ["ldd", str(lib)]
    deps = subprocess.check_output(deps_cmd, text=True)
    for ln in deps.splitlines()[1 if is_mac else 0 :]:
        dep_name = ln.strip().split()[0] if ln.strip() else ""
        if "python" in Path(dep_name).name.lower():
            errors.append(f"library links python dependency `{dep_name}`:\n{deps}")
            break
    if not is_mac and "not found" in deps:
        errors.append(f"unresolved shared library dependency:\n{deps}")

    nm_cmd = ["nm", "-g", str(lib)] if is_mac else ["nm", "-D", str(lib)]
    nm_out = subprocess.check_output(nm_cmd, text=True)
    if re.search(r"\b_?(Py[A-Z_]\w*|KGEN_CompilerRT_Python\w*)", nm_out):
        errors.append("library references Python C API / Mojo Python interop symbols")
    # Mojo 1.3.0 can lose functions when it compiles a shared library in parallel pieces, and the link still succeeds: they are
    # left as undefined Mojo symbols, and loading the library fails (build_capi.sh compiles with -j 1 for that).
    lost = re.findall(r"^\s*U\s+(\S*::.*)$", nm_out, flags=re.M)
    if lost:
        errors.append(f"{len(lost)} Mojo functions are missing from the library: " + "; ".join(x[:90] for x in lost[:5]))
    return errors


def _ver_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split("."))


def metal_functions(data: bytes) -> list[int]:
    """How many kernels each Metal library inside `data` holds (a metallib: "MTLB", its size at byte 16, at 24 where its function list
    starts, which begins with their count)."""
    counts = []
    i = data.find(b"MTLB")
    while i >= 0:
        if i + 32 <= len(data):
            size, functions = struct.unpack_from("<QQ", data, i + 16)
            if 32 <= functions and functions + 4 <= size <= len(data) - i:
                counts.append(struct.unpack_from("<I", data, i + functions)[0])
        i = data.find(b"MTLB", i + 4)
    return counts


def check_macho(lib: Path, max_minos: str = "15.0") -> list[str]:
    errors: list[str] = []
    otool_l = subprocess.check_output(["otool", "-l", str(lib)], text=True)

    # 1. Verify LC_BUILD_VERSION minos <= max_minos (tuple compare, not float, so 15.10 > 15.2)
    m = re.search(r"cmd LC_BUILD_VERSION.*?minos\s+(\d+(?:\.\d+)*)", otool_l, flags=re.S)
    if not m:
        errors.append("missing LC_BUILD_VERSION minos in Mach-O header")
    else:
        minos_s = m.group(1)
        if _ver_tuple(minos_s) > _ver_tuple(max_minos):
            errors.append(f"Mach-O minos {minos_s} exceeds floor {max_minos}")

    # 2. The Metal kernels are really there (F-253: a build without --target-accelerator wrote a Metal library of 0 functions)
    data = lib.read_bytes()
    kernels = metal_functions(data)
    if not kernels or 0 in kernels:
        errors.append("a Metal library inside holds no kernels: build with --target-accelerator (scripts/gpu_target.sh)")

    # The run-time GPU compiler is in there too (2026-12-27: built on a virtual Mac without --target-cpu it was not, and every
    # aggregate asked for on the GPU failed)
    if b"libomxmetal.dylib" not in data:
        errors.append("the run-time Metal compiler was left out: build with --target-cpu apple-m1 (scripts/gpu_target.sh)")

    # 3. Heuristic guard against Mojo 1.1.0 macOS arm64 duplicate LLVM switch.table bug (2026-12-16 lesson):
    #    no adrp into __DATA_CONST.__const (which holds ASLR pointer tables) followed shortly by ldrb/ldrh/ldrsb/ldrsh.
    dc_pages: set[int] = set()
    for blk in otool_l.split("Section\n")[1:]:
        kv = {}
        for ln in blk.splitlines()[:8]:
            parts = ln.strip().split()
            if len(parts) >= 2:
                kv[parts[0]] = parts[1]
        if kv.get("sectname") == "__const" and kv.get("segname") == "__DATA_CONST":
            addr = int(kv["addr"], 16)
            end = addr + int(kv["size"], 16)
            p = addr & ~0xFFF
            while p < end:
                dc_pages.add(p)
                p += 0x1000
    if dc_pages:
        dis = subprocess.check_output(["otool", "-tV", str(lib)], text=True).splitlines()
        bad_hits: list[str] = []
        adrp_re = re.compile(r"\badrp\s+(x\d+).*;\s*(0x[0-9a-fA-F]+)\s*$")
        narrow_ld_re = re.compile(r"\bldr(?:s?[bh])\s+w\d+,\s*\[(x\d+),")
        for i, ln in enumerate(dis):
            am = adrp_re.search(ln)
            if not am:
                continue
            reg = am.group(1)
            target_page = int(am.group(2), 16)
            if target_page not in dc_pages:
                continue
            for j in range(i + 1, min(len(dis), i + 5)):
                lm = narrow_ld_re.search(dis[j])
                if lm and lm.group(1) == reg:
                    bad_hits.append(" | ".join(x.strip() for x in dis[i : j + 1]))
                    break
        if bad_hits:
            errors.append(
                f"found {len(bad_hits)} narrow loads from __DATA_CONST.__const (Mojo switch.table bug):\n"
                + "\n".join(bad_hits[:5])
            )
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lib", type=Path, help="Path to libomxcore.so or libomxcore.dylib")
    ap.add_argument("headers", type=Path, nargs="+", help="C header file(s) declaring omx_* symbols")
    ap.add_argument("--check-macho", action="store_true", help="Also verify macOS minos <= 15.0 and __DATA_CONST guard")
    args = ap.parse_args()

    if not args.lib.exists():
        print(f"ERROR: library not found: {args.lib}", file=sys.stderr)
        return 1

    decl = declared_symbols(args.headers)
    exp = exported_symbols(args.lib)

    missing = sorted(set(decl) - set(exp))
    extra = sorted(set(exp) - set(decl))
    errors: list[str] = []
    if missing:
        errors.append(f"missing {len(missing)} header-declared symbol(s): {missing[:20]}")
    if extra:
        errors.append(f"unexpected {len(extra)} extra exported omx_* symbol(s): {extra[:20]}")
    errors.extend(check_no_python(args.lib))
    if args.check_macho or platform.system() == "Darwin":
        errors.extend(check_macho(args.lib))

    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    print(f"PASS: {len(exp)}/{len(decl)} omx_* symbols match, zero Python deps ({args.lib.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
