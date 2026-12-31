#!/usr/bin/env python3
"""W6.1 guard: prevent new raw `.values` reads/writes outside `table.mojo` and the shrinking legacy allowlist.

Core execution paths (`exec.mojo`, `kargs.mojo`, `query.mojo`, `rows.mojo`, `jfront.mojo`, `sqlexec.mojo`,
`gpu.mojo`) read column buffers through `ColumnView` (`t.col_view(c)`) and `resolve_program_dtypes(t, p)` so
compact host storage (W6.3: UInt8 / Int32 / Int64) works without raw Int64 pointer assumptions.

Usage: python3 scripts/check_column_views.py [--strict]
"""
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from check_list_lifetimes import strip  # noqa: E402

PAT = re.compile(r"\.values\b")

# Exact per-file upper bounds on `.values` occurrences in `mojo/omxcore` and `mojo/omxcore_robot` (excluding `table.mojo`).
# Migrated files (`gpu.mojo`, `jfront.mojo`, `kargs.mojo`, `rows.mojo`, and any new file) must stay at 0.
# As W6.3 migrates legacy callers to `ColumnView` / builders, lower these caps — never raise them.
ALLOWLIST = {
    "mojo/omxcore/arrowc.mojo": 5,           # Arrow import unshared column builders
    "mojo/omxcore/asof.mojo": 8,             # unshared output builders
    "mojo/omxcore/asof_sql.mojo": 5,         # unshared row-id / joined output builders
    "mojo/omxcore/csv.mojo": 3,              # CSV reader unshared output builders
    "mojo/omxcore/csvscan.mojo": 1,          # CSV scan unshared output builder
    "mojo/omxcore/exec.mojo": 1,             # _fill_column unshared output builder
    "mojo/omxcore/joincore.mojo": 3,         # unshared output builders
    "mojo/omxcore/joinq.mojo": 2,            # unshared output builders
    "mojo/omxcore/parquet.mojo": 51,         # Parquet reader builders + _ChunkMeta/_Page `.values` fields
    "mojo/omxcore/post.mojo": 1,             # unshared output builder
    "mojo/omxcore/postwide.mojo": 3,         # unshared wide-result rank rewrite
    "mojo/omxcore/query.mojo": 4,            # QueryResult.values + unshared scratch builders
    "mojo/omxcore_robot/export.mojo": 5,     # unshared take_rows output rewrite
    "mojo/omxcore_robot/index.mojo": 1,      # unshared capacity reserve
    "mojo/omxcore_robot/loader.mojo": 2,     # unshared row-id builder
    "mojo/omxcore_robot/readers/mcap.mojo": 5,  # unshared take_rows output rewrite
    "mojo/omxcore/sqlexec.mojo": 1,          # unshared Table concat builder
    "mojo/omxcore/vecsql.mojo": 5,           # unshared output builders
    "mojo/omxcore/window.mojo": 2,           # unshared window output swap
    "mojo/omxcore/winsql.mojo": 5,           # unshared wide-window rank rewrite
}


def main() -> int:
    strict = "--strict" in sys.argv[1:]
    errors = []
    notes = []
    files = sorted(glob.glob(os.path.join(ROOT, "mojo/omxcore/**/*.mojo"), recursive=True)
                   + glob.glob(os.path.join(ROOT, "mojo/omxcore_robot/**/*.mojo"), recursive=True))
    for path in files:
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
        if rel == "mojo/omxcore/table.mojo":
            continue
        with open(path, "r", encoding="utf-8") as fh:
            code = strip(fh.readlines())
        hits = []
        for lineno, line in enumerate(code, 1):
            for _ in PAT.finditer(line):
                hits.append(lineno)
        cap = ALLOWLIST.get(rel, 0)
        if len(hits) > cap:
            errors.append(
                f"{rel}: found {len(hits)} `.values` access(es) (cap {cap}) at lines {hits}; "
                "use `col_view(c)` / `ColumnView` instead"
            )
        elif strict and len(hits) < cap:
            notes.append(f"{rel}: cap {cap} can be tightened to {len(hits)}")
    for rel in sorted(ALLOWLIST):
        if not os.path.exists(os.path.join(ROOT, rel)):
            errors.append(f"{rel}: listed in ALLOWLIST but file does not exist")
    for note in notes:
        print("NOTE:", note)
    for err in errors:
        print("FAIL:", err, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
