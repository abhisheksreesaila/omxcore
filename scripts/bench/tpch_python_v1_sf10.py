#!/usr/bin/env python3
"""Reproducible TPC-H SF10 22/22 parity and latency benchmark for the `python/omxcore` front-end.

Verifies all 22 TPC-H queries against DuckDB on typed SF10 Parquet tables across:
  - CPU (`device="cpu"`)
  - Unpinned AUTO (`device="auto"`)
  - Pinned AUTO (`conn.pin(...)`, `device="auto"`) when a GPU is available

Also measures Python + C-ABI + `fetchall()` round-trip overhead (`SELECT COUNT(*) FROM nation`).

Usage:
    pixi run python scripts/bench/tpch_python_v1_sf10.py [--data ~/.cache/omxcore-gate/tpch_sf10]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import duckdb
import gate_common as gate
import omxcore as omx

TABLES = ["lineitem", "orders", "customer", "part", "partsupp", "supplier", "nation", "region"]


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path.home() / ".cache" / "omxcore-gate" / "tpch_sf10")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    sf_dir: Path = args.data.expanduser().resolve()
    if not (sf_dir / "lineitem.parquet").exists():
        print(f"ERROR: typed TPC-H Parquet directory not found: {sf_dir}", file=sys.stderr)
        return 2

    qs = gate.queries()
    ddb = duckdb.connect(":memory:")
    ddb.execute("SET threads = 4")
    for t in TABLES:
        ddb.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{sf_dir / f'{t}.parquet'}')")

    has_gpu = omx.gpu_available()
    print(f"Device: {omx.device_info() or 'CPU only'} | Data: {sf_dir}")

    def timed(conn: omx.Connection, q: str, device: str) -> tuple[list[tuple], str, float]:
        for _ in range(args.warmup):
            conn.sql(q, device=device).close()
        times_ms: list[float] = []
        last_rows: list[tuple] = []
        last_dev = ""
        for _ in range(args.runs):
            t0 = time.perf_counter()
            res = conn.sql(q, device=device)
            last_dev = res.device
            last_rows = res.fetchall()
            res.close()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return last_rows, last_dev, min(times_ms)

    fails = 0
    with omx.connect() as conn:
        for t in TABLES:
            conn.register(t, sf_dir / f"{t}.parquet", pin=False)

        # Python + C-ABI + fetchall() overhead on trivial query
        for _ in range(5):
            conn.sql("SELECT COUNT(*) FROM nation", device="cpu").fetchall()
        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            conn.sql("SELECT COUNT(*) FROM nation", device="cpu").fetchall()
        overhead_ms = (time.perf_counter() - t0) * 1000.0 / iters
        print(f"Python+C-ABI+fetchall overhead (SELECT COUNT(*) FROM nation): {overhead_ms:.3f} ms/call")

        wants: dict[int, list[tuple]] = {}
        cpu_ms: dict[int, float] = {}
        unp_ms: dict[int, float] = {}
        unp_dev: dict[int, str] = {}
        for qnum in range(1, 23):
            wants[qnum] = ddb.sql(qs[qnum]).fetchall()
            r_cpu, _, ms_cpu = timed(conn, qs[qnum], "cpu")
            ok, msg = rows_equal(r_cpu, wants[qnum])
            if not ok:
                fails += 1
                print(f"FAIL CPU Q{qnum:02d}: {msg}")
            cpu_ms[qnum] = ms_cpu

            r_unp, d_unp, ms_unp = timed(conn, qs[qnum], "auto")
            ok, msg = rows_equal(r_unp, wants[qnum])
            if not ok:
                fails += 1
                print(f"FAIL UNPINNED Q{qnum:02d}: {msg}")
            unp_ms[qnum] = ms_unp
            unp_dev[qnum] = d_unp

        pin_ms: dict[int, float] = {}
        pin_dev: dict[int, str] = {}
        pin_load_ms = 0.0
        if has_gpu:
            t0 = time.perf_counter()
            for t in TABLES:
                conn.pin(t)
            pin_load_ms = (time.perf_counter() - t0) * 1000.0
            print(f"Pinned all 8 SF10 tables to GPU in {pin_load_ms:.1f} ms")
            for qnum in range(1, 23):
                r_pin, d_pin, ms_pin = timed(conn, qs[qnum], "auto")
                ok, msg = rows_equal(r_pin, wants[qnum])
                if not ok:
                    fails += 1
                    print(f"FAIL PINNED Q{qnum:02d}: {msg}")
                pin_ms[qnum] = ms_pin
                pin_dev[qnum] = d_pin

    print(f"\n{'Q':>3} | {'CPU ms':>9} | {'Unpin ms':>9} | {'Pin ms':>9} | {'Pin dev':>7}")
    print("-" * 48)
    for qnum in range(1, 23):
        p_ms = f"{pin_ms[qnum]:9.2f}" if has_gpu else "      n/a"
        p_dv = pin_dev[qnum] if has_gpu else "n/a"
        print(f"Q{qnum:02d} | {cpu_ms[qnum]:9.2f} | {unp_ms[qnum]:9.2f} | {p_ms} | {p_dv:>7}")
    print("-" * 48)
    p_tot = f"{sum(pin_ms.values()):9.2f}" if has_gpu else "      n/a"
    print(f"SUM | {sum(cpu_ms.values()):9.2f} | {sum(unp_ms.values()):9.2f} | {p_tot} |")
    print(f"TOTAL FAILS: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
