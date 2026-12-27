#!/usr/bin/env python3
"""The installed omxcore wheel, on this machine's CPU and GPU: every query gives one answer on both.

    python scripts/smoke_wheel.py [--need-gpu]      run it with the Python the wheel is installed in, outside the checkout

A wheel can pass every static check and still fail on the GPU: on 2026-12-27 the Mac wheel had been
built without the run-time GPU compiler, and nothing before the first GPU query showed it. Needs pyarrow and numpy (omxcore[robot]).
"""
import platform
import sys

import numpy as np
import pyarrow as pa

import omxcore

N = 2_000_000
HASHED = "SELECT serial, SUM(v) AS s, COUNT(*) AS n FROM t GROUP BY serial ORDER BY serial"      # 50,000 far-apart keys: a hash table on the GPU
CPU_ONLY = "SELECT v FROM t ORDER BY v DESC LIMIT 5"      # a plain sort has no GPU version; every other query must run on the GPU
# GitHub's virtual Mac GPU is no Apple GPU family at all (not even the M1's) and its driver refuses to compile the hash table program
# ("PSO error: Compilation failed", 2026-12-27); omxcore answers on the CPU. The answer is still compared. Every real GPU must run it.
VIRTUAL = "Apple Paravirtual device"
QUERIES = [
    "SELECT SUM(v) AS s FROM t",
    "SELECT COUNT(*) AS n FROM t WHERE v > 100 AND k <> 3",
    "SELECT k, SUM(v) AS s, COUNT(*) AS n, MIN(v) AS lo, MAX(v) AS hi FROM t GROUP BY k ORDER BY k",
    "SELECT word, SUM(v * 2) AS s FROM t WHERE v < 1500000 GROUP BY word ORDER BY word",
    "SELECT d.name, SUM(t.v) AS s FROM t JOIN d ON t.k = d.k WHERE d.k < 5 GROUP BY d.name ORDER BY d.name",
    HASHED,
    CPU_ONLY,
]


def main() -> int:
    print(f"omxcore {omxcore.__version__} on {platform.platform()}: {omxcore.device_info()}")
    rng = np.random.default_rng(7)
    t = pa.table({"k": rng.integers(0, 7, N), "v": rng.permutation(N).astype("int64"), "serial": rng.integers(0, 50_000, N) * 1_000_003_019,
                  "word": pa.array(np.array(["cube", "box", "shirt"])[rng.integers(0, 3, N)])})
    d = pa.table({"k": np.arange(7), "name": [f"task {i}" for i in range(7)]})
    vec = rng.normal(size=(20_000, 16)).astype("float32")
    m = pa.table({"id": np.arange(len(vec)), "v": pa.FixedSizeListArray.from_arrays(pa.array(vec.reshape(-1)), 16)})
    gpu = omxcore.gpu_available()
    if not gpu and "--need-gpu" in sys.argv:
        print("FAIL: no GPU here")
        return 1
    conn = omxcore.connect()
    for name, table in (("t", t), ("d", d), ("m", m)):
        conn.register(name, table, pin=gpu)
    bad = 0
    for q, params in [(q, None) for q in QUERIES] + [("SELECT id FROM m ORDER BY dot(v, ?) DESC LIMIT 5", [vec[42]])]:
        want = conn.sql(q, params=params, device="cpu").fetchall()
        line = "cpu"
        if gpu:
            try:
                r = conn.sql(q, params=params, device="gpu")
                same = r.fetchall() == want
                line = f"{r.device}: same" if same else f"{r.device}: WRONG"
                may_leave = q == CPU_ONLY or (q == HASHED and VIRTUAL in str(omxcore.device_info()))
                if same and r.device != "gpu" and not may_leave:
                    line = f"FAIL: ran on the {r.device}"
            except omxcore.OmxError as e:
                line = "FAIL " + str(e)[:300]
        bad += "WRONG" in line or "FAIL" in line or not want
        print(f"{line:12} {q}")
    if gpu:                                            # device="auto" sends a pinned table to the GPU by itself
        r = conn.sql(QUERIES[2])
        print(f"auto: {r.device:6} {QUERIES[2]}")
        bad += r.device != "gpu" or r.fetchall() != conn.sql(QUERIES[2], device="cpu").fetchall()
    print("FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
