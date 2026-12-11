"""F-256: the engine's big buffers are 2 MiB aligned but never marked MADV_HUGEPAGE. Under the common THP `defrag=madvise`, a marked
region's first touch compacts memory synchronously when free 2 MiB blocks are scarce: Q5's 134 MB star hash table took 30 to 612 ms to
build (100 to 200 compaction stalls a run) instead of 18 to 21 ms, and Q5 was 3.8x slower. Unmarked, the kernel still backs them with
huge pages when it has some (THP `enabled=always`). Linux has no madvise flag for "huge pages without compaction", so the engine makes
no madvise call at all except where it gives pages back (arrowc.mojo `_give_back`: MADV_DONTNEED / MADV_FREE_REUSABLE)."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"mojo/omxcore/arrowc.mojo": "_give_back"}           # the one site, and the function it must stay in
CALL = re.compile(r"""["'](posix_)?madvise["']""")             # the symbol named in an external_call, however its arguments are written


def _code_lines(text: str):
    """(line number, line) of the code: comments and docstrings dropped."""
    out, in_doc = [], False
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        quotes = s.count('"""') + s.count("'''")
        if in_doc:
            if quotes % 2:
                in_doc = False
            continue
        if s.startswith(('"""', "'''")):
            in_doc = quotes % 2 == 1
            continue
        code = line
        at = line.find("#")
        if at >= 0 and line[:at].count('"') % 2 == 0 and line[:at].count("'") % 2 == 0:
            code = line[:at]                                      # a trailing comment, not a '#' inside a string
        out.append((i, code))
    return out


def _enclosing_def(lines, at):
    for i, line in reversed(lines[:at]):
        m = re.match(r"\s*(?:def|fn)\s+(\w+)", line)
        if m:
            return m.group(1)
    return None


def test_the_engine_makes_no_madvise_call_but_giving_pages_back():
    bad = []
    for d in ("kernels_aot", "mojo"):
        for p in (ROOT / d).rglob("*.mojo"):
            rel = str(p.relative_to(ROOT))
            lines = _code_lines(p.read_text())
            for k, (i, line) in enumerate(lines):
                if CALL.search(line):
                    if ALLOWED.get(rel) != _enclosing_def(lines, k + 1):
                        bad.append(f"{rel}:{i}")
    assert not bad, f"madvise outside arrowc.mojo's _give_back (F-256: MADV_HUGEPAGE stalls on memory compaction): {bad}"


def test_the_allowed_site_only_gives_pages_back():
    text = (ROOT / "mojo/omxcore/arrowc.mojo").read_text()
    flags = re.findall(r'external_call\["madvise"[^\n]*Int32\((\d+)\)', text)
    assert flags and set(flags) <= {"4", "7"}, f"arrowc.mojo's madvise flags {flags}: only MADV_DONTNEED (4) and Darwin's MADV_FREE_REUSABLE (7)"


@pytest.mark.skipif(os.uname().sysname != "Linux" or not shutil.which("nm"), reason="ELF dynamic symbols: Linux with nm")
def test_no_shipped_kernel_library_imports_madvise():
    libs = sorted((ROOT / "kernels_aot").glob("*.so"))
    assert libs
    users = [p.name for p in libs if re.search(r"\bmadvise\b", subprocess.run(["nm", "-D", "--undefined-only", str(p)], capture_output=True, text=True).stdout)]
    assert not users, f"these libraries call madvise (F-256): {users}"
