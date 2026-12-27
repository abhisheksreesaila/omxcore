#!/usr/bin/env python3
"""The licence gate for publishing wheels that carry Modular's runtime libraries.

Modular's MAX License of 21 October 2026, section 1.2, lets an application ship them in object form if a readable copy of
the terms goes with it. The terms of a release are the ones shipped inside that release: Mojo 1.1 and 1.2 carry older,
narrower terms, Mojo 1.3.0 / MAX 26.8.0 is the first with these. So this passes only when
  1. pixi.lock pins Mojo >= 1.3.0 everywhere,
  2. licenses/MODULAR_MAX_LICENSE.txt is that text, unedited (SHA-256), and
  3. in an environment with MAX installed (--env DIR, the build machine), it equals the copy that release ships.
The package metadata's licence field is not used: Modular still writes "LicenseRef-Modular-Proprietary" there in 1.3.0.

Usage: python3 scripts/check_runtime_license.py [--env .pixi/envs/default]
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "licenses" / "MODULAR_MAX_LICENSE.txt"
SHA = "5ee0ef8838bb7eb212daad69e88f0230f6af822c27d25570ef1eb331d3742ac4"
MIN_MOJO = (1, 3, 0)


def problems(lock: str, text: bytes, shipped: list[bytes]) -> list[str]:
    out = []
    pins = sorted(set(re.findall(r"/mojo-compiler-([^/\s]+)\.(?:conda|tar\.bz2)", lock)))
    if not pins:
        out.append("pixi.lock names no mojo-compiler")
    for pin in pins:                                  # every one, on every platform and in every environment
        v = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)-release", pin)
        if v is None or tuple(map(int, v.groups())) < MIN_MOJO:
            out.append(f"pixi.lock pins mojo-compiler {pin}; its terms are not the 21 October 2026 ones (needs a stable release >= 1.3.0)")
    if hashlib.sha256(text).hexdigest() != SHA:
        out.append(f"{TEXT.name} is not the MAX License text of 21 October 2026: read the new terms before publishing")
    if any(s.split() != text.split() for s in shipped):
        out.append("the installed MAX release ships different licence terms: read them before publishing")
    return out


def main() -> int:
    shipped = []
    if len(sys.argv) == 3 and sys.argv[1] == "--env":
        found = sorted(Path(sys.argv[2]).glob("lib/python3*/site-packages/max/_artifact/MAX_LICENSE.txt"))
        if not found:
            print("FAIL: no MAX_LICENSE.txt in that environment", file=sys.stderr)
            return 1
        shipped = [f.read_bytes() for f in found]
    bad = problems((ROOT / "pixi.lock").read_text(), TEXT.read_bytes(), shipped)
    for b in bad:
        print(f"FAIL: {b}", file=sys.stderr)
    if not bad:
        print("PASS: Mojo >= 1.3.0, MAX License of 21 October 2026")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
