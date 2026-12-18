#!/usr/bin/env python3
"""Self-contained reproducible parity & latency benchmark for omxcore vs DuckDB.

Verifies exact 22/22 query parity against DuckDB across:
  - DuckDB (in-memory tables loaded from the same Parquet files)
  - omxcore CPU (`device="cpu"`)
  - omxcore Unpinned AUTO (`device="auto"`)
  - omxcore Pinned GPU/AUTO (`conn.pin(...)`, `device="auto"`) when a GPU is available

Usage:
    python reproduce.py --repo <ORG>/omxcore-benchmarks --scale sf1 --out results.json
    python reproduce.py --data-dir ~/.cache/omxcore-gate/tpch_sf1 --scale sf1 --out results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from decimal import Decimal
from pathlib import Path

TABLES = ("lineitem", "orders", "customer", "part", "partsupp", "supplier", "nation", "region")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(data_dir: Path, scale: str, sums_file: Path) -> None:
    expected: dict[str, str] = {}
    prefix = f"tpch-{scale}/"
    for line in sums_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split(None, 1)
        rel = rel.lstrip("*").strip()
        if rel.startswith(prefix):
            expected[rel[len(prefix):]] = digest
        elif "/" not in rel:
            expected[rel] = digest
    if not expected:
        return
    for name, want in sorted(expected.items()):
        p = data_dir / name
        if not p.exists():
            raise SystemExit(f"CHECKSUM ERROR: missing {p}")
        got = sha256_file(p)
        if got != want:
            raise SystemExit(f"CHECKSUM MISMATCH for {p}: got {got}, expected {want}")
    print(f"Verified SHA-256 checksums for {len(expected)} files.")


def resolve_data(args: argparse.Namespace) -> tuple[Path, Path | None]:
    if args.data_dir is not None:
        data_dir = args.data_dir.expanduser().resolve()
        sums = data_dir.parent / "SHA256SUMS"
        if not sums.exists():
            sums = data_dir / "SHA256SUMS"
        return data_dir, sums if sums.exists() else None

    if not args.repo:
        raise SystemExit("Provide either --repo <ORG>/omxcore-benchmarks or --data-dir <PATH>.")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub (`pip install huggingface_hub`) to download from --repo.") from exc

    allow = [f"tpch-{args.scale}/*.parquet", "queries.json", "SHA256SUMS"]
    local_root = Path(snapshot_download(repo_id=args.repo, repo_type="dataset", allow_patterns=allow))
    data_dir = local_root / f"tpch-{args.scale}"
    sums = local_root / "SHA256SUMS"
    return data_dir, sums if sums.exists() else None


def load_queries(data_dir: Path, ddb) -> dict[int, str]:
    candidates = [
        Path(__file__).resolve().parent / "queries.json",
        data_dir.parent / "queries.json",
        data_dir / "queries.json",
    ]
    for p in candidates:
        if p.is_file():
            raw = json.loads(p.read_text())
            return {int(k.lstrip("Qq")): v.strip().rstrip(";") for k, v in raw.items()}
    ddb.execute("INSTALL tpch; LOAD tpch")
    return {
        int(nr): q.strip().rstrip(";")
        for nr, q in ddb.execute("SELECT query_nr, query FROM tpch_queries() ORDER BY 1").fetchall()
    }


def rows_equal(got: list[tuple], want: list[tuple]) -> tuple[bool, str]:
    if len(got) != len(want):
        return False, f"row count {len(got)} != {len(want)}"
    for ri, (gr, wr) in enumerate(zip(got, want)):
        if len(gr) != len(wr):
            return False, f"r{ri} col count {len(gr)} != {len(wr)}"
        for ci, (gv, wv) in enumerate(zip(gr, wr)):
            if gv is None or wv is None:
                if gv is not None or wv is not None:
                    return False, f"r{ri} c{ci}: {gv!r} != {wv!r}"
            elif isinstance(gv, (float, Decimal)) or isinstance(wv, (float, Decimal)):
                if not math.isclose(float(gv), float(wv), rel_tol=1e-9, abs_tol=1e-6):
                    return False, f"r{ri} c{ci}: {gv!r} != {wv!r}"
            elif gv != wv:
                return False, f"r{ri} c{ci}: {gv!r} != {wv!r}"
    return True, ""


def host_metadata(omx, duckdb_mod, threads: int) -> dict[str, object]:
    ram_gb = None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        ram_gb = round((pages * psize) / (1024**3), 1)
    except Exception:
        pass
    return {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb,
        "python": platform.python_version(),
        "omxcore_version": getattr(omx, "__version__", "unknown"),
        "duckdb_version": getattr(duckdb_mod, "__version__", "unknown"),
        "duckdb_threads": threads,
        "gpu_available": omx.gpu_available(),
        "device_info": omx.device_info() or "CPU only",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce omxcore vs DuckDB 22-query parity & timings.")
    ap.add_argument("--repo", default="", help="Hugging Face dataset repo ID (e.g. omxlabs/omxcore-benchmarks)")
    ap.add_argument("--data-dir", type=Path, default=None, help="Local directory containing the 8 Parquet files")
    ap.add_argument("--scale", choices=("sf1", "sf10"), default="sf1")
    ap.add_argument("--queries", default="1-22", help="Query list/range, e.g. '1-22' or '1,3,6'")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--duckdb-threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--verify-sha256", action="store_true", help="Verify SHA256SUMS before running")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON path to save full results")
    args = ap.parse_args()

    import duckdb
    import omxcore as omx

    data_dir, sums_file = resolve_data(args)
    missing = [t for t in TABLES if not (data_dir / f"{t}.parquet").is_file()]
    if missing:
        raise SystemExit(f"Missing Parquet tables in {data_dir}: {missing}")
    if args.verify_sha256 and sums_file is not None:
        verify_checksums(data_dir, args.scale, sums_file)

    selected: list[int] = []
    for part in args.queries.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            selected.extend(range(int(lo), int(hi) + 1))
        elif part:
            selected.append(int(part))

    meta = host_metadata(omx, duckdb, args.duckdb_threads)
    print(f"Host: {meta['os']} ({meta['arch']}, {meta['cpu_count']} CPUs, {meta['ram_gb']} GiB RAM)")
    print(f"GPU:  {meta['device_info']} | omxcore {meta['omxcore_version']} | DuckDB {meta['duckdb_version']} ({args.duckdb_threads} threads)")
    print(f"Data: {data_dir} ({args.scale})\n")

    # Load DuckDB in-memory tables from the exact same Parquet files
    ddb = duckdb.connect(":memory:")
    ddb.execute(f"SET threads = {args.duckdb_threads}")
    t0 = time.perf_counter()
    for t in TABLES:
        ddb.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{data_dir / f'{t}.parquet'}')")
    ddb_load_ms = (time.perf_counter() - t0) * 1000.0
    qs = load_queries(data_dir, ddb)

    def time_duckdb(q: str) -> tuple[list[tuple], float]:
        for _ in range(args.warmup):
            ddb.sql(q).fetchall()
        times: list[float] = []
        last: list[tuple] = []
        for _ in range(args.runs):
            s = time.perf_counter()
            last = ddb.sql(q).fetchall()
            times.append((time.perf_counter() - s) * 1000.0)
        return last, min(times)

    def time_omx(conn: omx.Connection, q: str, device: str) -> tuple[list[tuple], str, float]:
        for _ in range(args.warmup):
            conn.sql(q, device=device).close()
        times: list[float] = []
        last: list[tuple] = []
        dev = ""
        for _ in range(args.runs):
            s = time.perf_counter()
            res = conn.sql(q, device=device)
            dev = res.device
            last = res.fetchall()
            res.close()
            times.append((time.perf_counter() - s) * 1000.0)
        return last, dev, min(times)

    has_gpu = bool(meta["gpu_available"])
    fails: list[str] = []
    rows_out: list[dict[str, object]] = []

    with omx.connect() as conn:
        t0 = time.perf_counter()
        for t in TABLES:
            conn.register(t, data_dir / f"{t}.parquet", pin=False)
        omx_reg_ms = (time.perf_counter() - t0) * 1000.0

        # Python + C-ABI + fetchall() round-trip overhead
        for _ in range(5):
            conn.sql("SELECT COUNT(*) FROM nation", device="cpu").fetchall()
        s = time.perf_counter()
        for _ in range(50):
            conn.sql("SELECT COUNT(*) FROM nation", device="cpu").fetchall()
        overhead_ms = (time.perf_counter() - s) * 1000.0 / 50.0

        wants: dict[int, list[tuple]] = {}
        ddb_ms: dict[int, float] = {}
        cpu_ms: dict[int, float] = {}
        unp_ms: dict[int, float] = {}
        for qnum in selected:
            want, ms_d = time_duckdb(qs[qnum])
            wants[qnum] = want
            ddb_ms[qnum] = ms_d

            got_c, _, ms_c = time_omx(conn, qs[qnum], "cpu")
            ok, msg = rows_equal(got_c, want)
            if not ok:
                fails.append(f"CPU Q{qnum:02d}: {msg}")
            cpu_ms[qnum] = ms_c

            got_u, _, ms_u = time_omx(conn, qs[qnum], "auto")
            ok, msg = rows_equal(got_u, want)
            if not ok:
                fails.append(f"UNPINNED Q{qnum:02d}: {msg}")
            unp_ms[qnum] = ms_u

        pin_load_ms = 0.0
        pin_ms: dict[int, float] = {}
        pin_dev: dict[int, str] = {}
        if has_gpu:
            t0 = time.perf_counter()
            for t in TABLES:
                conn.pin(t)
            pin_load_ms = (time.perf_counter() - t0) * 1000.0
            for qnum in selected:
                got_p, dev_p, ms_p = time_omx(conn, qs[qnum], "auto")
                ok, msg = rows_equal(got_p, wants[qnum])
                if not ok:
                    fails.append(f"PINNED Q{qnum:02d}: {msg}")
                pin_ms[qnum] = ms_p
                pin_dev[qnum] = dev_p

    print(f"DuckDB in-memory load: {ddb_load_ms:.1f} ms | omxcore register: {omx_reg_ms:.1f} ms | GPU pin: {pin_load_ms:.1f} ms")
    print(f"omxcore Python+C-ABI+fetchall overhead (SELECT COUNT(*) FROM nation): {overhead_ms:.3f} ms/call\n")

    print(f"{'Q':>3} | {'DuckDB ms':>10} | {'omx CPU':>9} | {'omx Unpin':>9} | {'omx Pin':>9} | {'Pin dev':>7}")
    print("-" * 62)
    for qnum in selected:
        p_str = f"{pin_ms[qnum]:9.2f}" if has_gpu else "      n/a"
        d_str = pin_dev[qnum] if has_gpu else "n/a"
        print(f"Q{qnum:02d} | {ddb_ms[qnum]:10.2f} | {cpu_ms[qnum]:9.2f} | {unp_ms[qnum]:9.2f} | {p_str} | {d_str:>7}")
        rows_out.append({
            "query": f"Q{qnum:02d}",
            "duckdb_ms": round(ddb_ms[qnum], 3),
            "omx_cpu_ms": round(cpu_ms[qnum], 3),
            "omx_unpinned_ms": round(unp_ms[qnum], 3),
            "omx_pinned_ms": round(pin_ms[qnum], 3) if has_gpu else None,
            "omx_pinned_device": pin_dev[qnum] if has_gpu else None,
        })
    print("-" * 62)
    p_sum = f"{sum(pin_ms.values()):9.2f}" if has_gpu else "      n/a"
    print(f"SUM | {sum(ddb_ms.values()):10.2f} | {sum(cpu_ms.values()):9.2f} | {sum(unp_ms.values()):9.2f} | {p_sum} |")
    print(f"\nTOTAL FAILS: {len(fails)}")
    for f in fails:
        print("  FAIL:", f)

    if args.out is not None:
        payload = {
            "meta": meta,
            "scale": args.scale,
            "warmup": args.warmup,
            "runs": args.runs,
            "duckdb_load_ms": round(ddb_load_ms, 2),
            "omx_register_ms": round(omx_reg_ms, 2),
            "omx_gpu_pin_ms": round(pin_load_ms, 2) if has_gpu else None,
            "omx_overhead_ms": round(overhead_ms, 4),
            "total_fails": len(fails),
            "fails": fails,
            "queries": rows_out,
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {args.out}")

    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
