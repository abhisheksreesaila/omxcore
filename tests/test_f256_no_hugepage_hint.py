"""F-256: the engine's big buffers are 2 MiB aligned but never marked MADV_HUGEPAGE. Under the common THP `defrag=madvise`, a marked
region's first touch compacts memory synchronously when free 2 MiB blocks are scarce: Q5's 134 MB star hash table took 30 to 612 ms to
build (100 to 200 compaction stalls a run) instead of 18 to 21 ms, and Q5 was 3.8x slower. Unmarked, the kernel still backs them with
huge pages when it has some (THP `enabled=always`). This keeps the hint from coming back."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HUGEPAGE = re.compile(r'external_call\["madvise"[^\n]*Int32\(14\)')        # 14: Linux's MADV_HUGEPAGE


def test_no_buffer_is_marked_for_huge_pages():
    hits = [f"{p.relative_to(ROOT)}:{i}" for d in ("kernels_aot", "mojo") for p in (ROOT / d).rglob("*.mojo")
            for i, line in enumerate(p.read_text().splitlines(), 1) if HUGEPAGE.search(line) and not line.lstrip().startswith("#")]
    assert not hits, f"MADV_HUGEPAGE stalls on memory compaction (F-256): {hits}"
