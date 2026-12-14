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

# Exact per-file upper bounds on `.values` occurrences in `mojo/omxcore/*.mojo` (excluding `table.mojo`).
# Migrated files (`gpu.mojo`, `jfront.mojo`, `kargs.mojo`, `rows.mojo`, and any new file) must stay at 0.
# As W6.3 migrates legacy callers to `ColumnView` / builders, lower these caps — never raise them.
ALLOWLIST = {
    "mojo/omxcore/arrowc.mojo": 8,
    "mojo/omxcore/asof.mojo": 17,
    "mojo/omxcore/asof_sql.mojo": 7,
    "mojo/omxcore/blocks.mojo": 3,
    "mojo/omxcore/csv.mojo": 3,
    "mojo/omxcore/csvscan.mojo": 1,
    "mojo/omxcore/exec.mojo": 1,      # _fill_column unshared output builder
    "mojo/omxcore/frame.mojo": 10,
    "mojo/omxcore/joincore.mojo": 19,
    "mojo/omxcore/joinq.mojo": 2,
    "mojo/omxcore/parquet.mojo": 60,
    "mojo/omxcore/post.mojo": 1,
    "mojo/omxcore/postwide.mojo": 3,
    "mojo/omxcore/query.mojo": 4,     # QueryResult.values + unshared scratch builders
    "mojo/omxcore/robot/export.mojo": 9,
    "mojo/omxcore/robot/index.mojo": 6,
    "mojo/omxcore/robot/loader.mojo": 4,
    "mojo/omxcore/robot/readers/lerobot.mojo": 10,
    "mojo/omxcore/robot/readers/mcap.mojo": 5,
    "mojo/omxcore/sqlexec.mojo": 2,   # unshared Table concat builder
    "mojo/omxcore/vecsql.mojo": 10,
    "mojo/omxcore/window.mojo": 6,
    "mojo/omxcore/winsql.mojo": 5,
}


def main() -> int:
    strict = "--strict" in sys.argv[1:]
    errors = []
    notes = []
    files = sorted(glob.glob(os.path.join(ROOT, "mojo/omxcore/**/*.mojo"), recursive=True))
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
