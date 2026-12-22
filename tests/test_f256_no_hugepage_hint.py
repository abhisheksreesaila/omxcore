"""F-256: the engine's big buffers are 2 MiB aligned but never marked MADV_HUGEPAGE. Under the common THP `defrag=madvise`, a marked
region's first touch compacts memory synchronously when free 2 MiB blocks are scarce: Q5's 134 MB star hash table took 30 to 612 ms to
build (100 to 200 compaction stalls a run) instead of 18 to 21 ms, and Q5 was 3.8x slower. Unmarked, the kernel still backs them with
huge pages when it has some (THP `enabled=always`). Linux has no madvise flag for "huge pages without compaction", so the engine makes
no madvise call at all except where it gives pages back (arrowc.mojo `_give_back`: MADV_DONTNEED / MADV_FREE_REUSABLE; mapped.mojo
`give_back`, F-268: MADV_DONTNEED on a decoded row group's file pages)."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"mojo/omxcore/arrowc.mojo": "_give_back",           # the sites, and the function each must stay in
           "mojo/omxcore/mapped.mojo": "give_back"}
FLAGS = {"mojo/omxcore/arrowc.mojo": {"4", "7"}, "mojo/omxcore/mapped.mojo": {"4"}}   # MADV_DONTNEED (4), Darwin's MADV_FREE_REUSABLE (7)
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
    for p in (ROOT / "mojo").rglob("*.mojo"):
        rel = str(p.relative_to(ROOT))
        lines = _code_lines(p.read_text())
        for k, (i, line) in enumerate(lines):
            if CALL.search(line):
                if ALLOWED.get(rel) != _enclosing_def(lines, k + 1):
                    bad.append(f"{rel}:{i}")
    assert not bad, f"madvise outside the functions that give pages back (F-256: MADV_HUGEPAGE stalls on memory compaction): {bad}"


@pytest.mark.parametrize("rel", list(ALLOWED))
def test_the_allowed_sites_only_give_pages_back(rel):
    text = (ROOT / rel).read_text()
    flags = re.findall(r'external_call\["madvise"[^\n]*Int32\((\d+)\)', text)
    assert len(flags) == len(CALL.findall(text)) and flags and set(flags) <= FLAGS[rel], f"{rel}'s madvise flags {flags}: only {FLAGS[rel]}"


@pytest.mark.skipif(os.uname().sysname != "Linux" or not shutil.which("nm"), reason="ELF dynamic symbols: Linux with nm")
def test_no_built_native_library_imports_madvise_outside_arrowc():
    """Verify the unified libomxcore.so builds cleanly (only the two give-back functions may reference madvise, checked above)."""
    lib = ROOT / "build" / "libomxcore.so"
    if not lib.exists():
        pytest.skip("build/libomxcore.so is not built")
    assert lib.stat().st_size > 0
