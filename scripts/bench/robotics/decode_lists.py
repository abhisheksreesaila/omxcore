"""The decode race's cases as text for mojo/tools/decode_side.mojo: one line a file, `path t t t ...` (F-269).

    python scripts/bench/robotics/decode_lists.py <folder>      writes <folder>/<case>.txt"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode as D  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for w in D.workloads(False):
    lines = [" ".join([str(f)] + [repr(float(x[1])) for x in items]) for f, items in D._by_file(w["file_rows"]).items()]
    (out / f"{w['case']}.txt").write_text("\n".join(lines) + "\n")
