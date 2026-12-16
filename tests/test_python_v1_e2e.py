"""V1-004b: Parquet/DeviceTable Python API, `omxcore.robot` move & TPC-H parity tests.

Covers:
- `read_parquet()`, `scan_parquet()`, `write_parquet()`, `Table.write_parquet()`, `Scan`, `DeviceTable(table_or_scan)`;
- `import omxcore` never imports `omxcore.robot` (nor `numpy`/`pyarrow`/`pandas`/`polars`);
- importing both `omxcore` and `omxcore.robot` in one process maps ONLY ONE `libomxcore` shared library;
- `omxcore.robot` checkout-relative paths (`_lib.library_path()`, `plugins.CHECKOUT_PLUGINS`);
- real-world Polars (`utf8_view` + `pl.Categorical` + floats + dates + nulls) & Pandas float+string DataFrames;
- 22/22 TPC-H parity vs DuckDB across CPU, unpinned AUTO, and pinned GPU/AUTO.
"""
from __future__ import annotations

import datetime
import importlib
import math
import os
import platform
import subprocess
import sys
import textwrap
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = ROOT / "python"
LIB_EXT = "dylib" if platform.system() == "Darwin" else "so"
CORE_LIB = ROOT / "build" / f"libomxcore.{LIB_EXT}"


@pytest.fixture(scope="module")
def omx():
    assert CORE_LIB.exists(), f"missing {CORE_LIB}"
    saved = {k: v for k, v in sys.modules.items() if k == "omxcore" or k.startswith("omxcore.")}
    for k in list(saved):
        del sys.modules[k]
    sys.path.insert(0, str(PY_ROOT))
    try:
        mod = importlib.import_module("omxcore")
        assert Path(mod.__file__).resolve().parent == (PY_ROOT / "omxcore").resolve()
        yield mod
    finally:
        if sys.path and sys.path[0] == str(PY_ROOT):
            sys.path.pop(0)
        for k in [k for k in sys.modules if k == "omxcore" or k.startswith("omxcore.")]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_parquet_read_scan_write_and_devicetable_from_scan(omx, tmp_path):
    import pyarrow as pa

    # Error paths
    with pytest.raises(omx.FileError):
        omx.read_parquet(tmp_path / "missing.parquet")
    with pytest.raises(omx.FileError):
        omx.scan_parquet(tmp_path / "missing.parquet")
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"corrupt")
    with pytest.raises(omx.FormatError):
        omx.read_parquet(bad)
    with pytest.raises(omx.FormatError):
        omx.scan_parquet(bad)
    with pytest.raises(omx.ArgError):
        omx.write_parquet(12345, tmp_path / "x.parquet")

    # Write from Arrow PyCapsule directly via omx.write_parquet(), read back, and write via Table.write_parquet()
    src = pa.table({
        "id": pa.array([1, 2, 3, 4], type=pa.int64()),
        "name": pa.array(["a", "b", None, "a"], type=pa.string()),
        "val": pa.array([10.5, 20.25, 30.0, None], type=pa.float64()),
    })
    p1 = tmp_path / "t1.parquet"
    p2 = tmp_path / "t2.parquet"
    omx.write_parquet(src, p1)

    with omx.read_parquet(p1) as tbl:
        assert tbl.rows == 4
        assert tbl.columns == ["id", "name", "val"]
        assert tbl.fetchall() == [
            (1, "a", 10.5),
            (2, "b", 20.25),
            (3, None, 30.0),
            (4, "a", None),
        ]
        tbl.write_parquet(p2)

    # Scan handle lifecycle & SQL query
    with omx.scan_parquet(p2) as sc:
        assert sc.rows == 4 and len(sc) == 4
        assert sc.num_columns == 3
        assert sc.shape == (4, 3)
        with omx.connect() as conn:
            conn.register("s", sc)
            assert conn.sql("SELECT SUM(id) FROM s WHERE name = 'a'", device="cpu").fetchall() == [(5,)]
    assert sc.closed
    with pytest.raises(omx.ClosedError):
        _ = sc.rows

    # Scan -> DeviceTable(scan) / sc.pin() -> register -> free scan while pinned -> AUTO GPU
    if omx.gpu_available():
        import numpy as np

        n = 1_050_000
        v_np = np.arange(n, dtype=np.int64) % 50
        expected = int(v_np.sum())
        p_big = tmp_path / "big.parquet"
        omx.write_parquet(pa.table({"k": pa.array(np.arange(n, dtype=np.int64) % 5), "v": pa.array(v_np)}), p_big)

        sc_big = omx.scan_parquet(p_big)
        dt = sc_big.pin()
        assert dt.rows == n and dt.is_resident and dt.bytes > 0
        with omx.connect() as conn:
            conn.register("big_scan", dt)
            sc_big.close()
            dt.close()
            r = conn.sql("SELECT SUM(v) FROM big_scan", device="auto")
            assert r.fetchall() == [(expected,)]
            assert r.device == "gpu", r.notes


def test_import_isolation_and_single_shared_library_with_robot(omx):
    """Verify:
    1) `import omxcore` never imports `omxcore.robot`, `numpy`, `pyarrow`, `pandas`, or `polars`;
    2) importing `omxcore` + `omxcore.robot` in one process maps ONLY ONE `libomxcore` library;
    3) `omxcore.robot.plugins.CHECKOUT_PLUGINS` resolves to `<repo>/plugins`.
    """
    code = f"""
    import platform, sys
    from pathlib import Path

    import omxcore
    assert Path(omxcore.__file__).resolve().parent == Path({str((PY_ROOT / "omxcore").resolve())!r})
    for mod in ("omxcore.robot", "numpy", "pyarrow", "pandas", "polars"):
        assert mod not in sys.modules, f"{{mod}} eagerly imported by `import omxcore`"

    assert omxcore.sql("SELECT 2 + 2").fetchall() == [(4,)]
    assert "omxcore.robot" not in sys.modules

    # Now import omxcore.robot in the same process
    import omxcore.robot as robot
    from omxcore.robot import _lib as rlib, plugins as rplug

    assert Path(robot.__file__).resolve().parent == Path({str((PY_ROOT / "omxcore" / "robot").resolve())!r})
    assert rplug.CHECKOUT_PLUGINS.resolve() == Path({str((ROOT / "plugins").resolve())!r})
    assert rlib.library_path().resolve() == omxcore._lib.library_path().resolve()

    # Touch the C library from robot too
    _ = rlib.gpu_available()
    with robot.VectorIndex(4) as vi:
        assert vi.dim == 4

    if platform.system() == "Linux":
        maps = Path("/proc/self/maps").read_text()
        libs = sorted({{
            ln.split()[-1]
            for ln in maps.splitlines()
            if "libomxcore" in ln and ln.split()[-1].startswith("/")
        }})
        assert len(libs) == 1, f"expected 1 libomxcore mapping, got {{libs}}"
    print("SINGLE_LIB_OK")
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PY_ROOT)
    env.pop("OMXCORE_ROBOT_LIB", None)
    env.pop("OMXCORE_LIB", None)
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "SINGLE_LIB_OK" in r.stdout, r.stdout + r.stderr


def test_real_world_polars_and_pandas_float_string_dataframes(omx):
    import duckdb
    import pandas as pd
    import polars as pl

    pl_events = pl.DataFrame({
        "city": ["Austin", "Seattle", "Austin", "Boston", "Seattle", None, "Austin"],
        "tier": pl.Series(["pro", "free", "pro", "free", "pro", "free", None], dtype=pl.Categorical),
        "revenue": [12.5, 4.25, 19.75, 8.0, 15.5, 3.0, None],
        "qty": [2, 1, 3, 4, 2, 1, 5],
        "day": [
            datetime.date(2026, 3, 1),
            datetime.date(2026, 3, 2),
            datetime.date(2026, 3, 3),
            datetime.date(2026, 3, 4),
            datetime.date(2026, 3, 5),
            datetime.date(2026, 3, 6),
            None,
        ],
    })
    pd_rates = pd.DataFrame({
        "city": ["Austin", "Seattle", "Boston"],
        "tax_rate": [0.0825, 0.101, 0.0625],
    })

    query = (
        "SELECT e.city, e.tier, COUNT(*) AS n, SUM(e.qty) AS total_qty, "
        "SUM(e.revenue) AS rev, AVG(e.revenue * (1.0 + r.tax_rate)) AS avg_gross "
        "FROM events e JOIN rates r ON e.city = r.city "
        "WHERE e.tier IS NOT NULL "
        "GROUP BY e.city, e.tier "
        "ORDER BY e.city, e.tier"
    )
    with omx.connect() as conn:
        conn.register("events", pl_events)
        conn.register("rates", pd_rates)
        res = conn.sql(query, device="auto")
        # Float aggregates cleanly fall back to CPU in AUTO mode
        assert res.device == "cpu"
        got = res.fetchall()

    ddb = duckdb.connect(":memory:")
    ddb.register("events", pl_events)
    ddb.register("rates", pd_rates)
    want = ddb.sql(query).fetchall()

    assert len(got) == len(want)
    for gr, wr in zip(got, want):
        assert gr[:4] == wr[:4]
        assert math.isclose(gr[4], wr[4], rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(gr[5], wr[5], rel_tol=1e-9, abs_tol=1e-9)


def _rows_equal(got: list[tuple], want: list[tuple], qnum: int) -> None:
    assert len(got) == len(want), f"Q{qnum:02d}: row count {len(got)} != {len(want)}"
    for ri, (gr, wr) in enumerate(zip(got, want)):
        assert len(gr) == len(wr), f"Q{qnum:02d} row {ri}: col count mismatch"
        for ci, (gv, wv) in enumerate(zip(gr, wr)):
            if gv is None or wv is None:
                assert gv is None and wv is None, f"Q{qnum:02d} r{ri} c{ci}: {gv!r} vs {wv!r}"
            elif isinstance(gv, (float, Decimal)) or isinstance(wv, (float, Decimal)):
                assert math.isclose(float(gv), float(wv), rel_tol=1e-9, abs_tol=1e-6), (
                    f"Q{qnum:02d} r{ri} c{ci}: {gv!r} vs {wv!r}"
                )
            else:
                assert gv == wv, f"Q{qnum:02d} r{ri} c{ci}: {gv!r} vs {wv!r}"


def test_tpch_22_of_22_parity_vs_duckdb_sf1(omx):
    """Verify all 22 TPC-H queries match DuckDB on typed SF1 via python/omxcore across CPU, unpinned AUTO, and pinned AUTO."""
    sf1 = Path.home() / ".cache" / "omxcore-gate" / "tpch_sf1"
    if not (sf1 / "lineitem.parquet").exists():
        pytest.skip("~/.cache/omxcore-gate/tpch_sf1 not present")
    import duckdb
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import gate_common as gate
        qs = gate.queries()
    finally:
        sys.path.pop(0)

    tables = ["lineitem", "orders", "customer", "part", "partsupp", "supplier", "nation", "region"]
    ddb = duckdb.connect(":memory:")
    ddb.execute("SET threads = 1")
    for t in tables:
        ddb.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{sf1 / f'{t}.parquet'}')")

    with omx.connect() as conn:
        for t in tables:
            conn.register(t, sf1 / f"{t}.parquet", pin=False)
        for qnum in range(1, 23):
            want = ddb.sql(qs[qnum]).fetchall()
            got_cpu = conn.sql(qs[qnum], device="cpu").fetchall()
            _rows_equal(got_cpu, want, qnum)
            got_auto = conn.sql(qs[qnum], device="auto").fetchall()
            _rows_equal(got_auto, want, qnum)

        if omx.gpu_available():
            for t in tables:
                conn.pin(t)
            for qnum in range(1, 23):
                want = ddb.sql(qs[qnum]).fetchall()
                got_gpu = conn.sql(qs[qnum], device="auto").fetchall()
                _rows_equal(got_gpu, want, qnum)


def test_nul_byte_rejection_and_scan_truthiness(omx, tmp_path):
    """Embedded NUL bytes in paths, table names, or SQL queries raise ArgError instead of truncating in C."""
    import pyarrow as pa

    bad_path = str(tmp_path / "good.parquet") + "\x00evil"
    with pytest.raises(omx.ArgError):
        omx.read_parquet(bad_path)
    with pytest.raises(omx.ArgError):
        omx.scan_parquet(bad_path)
    t = omx.sql("SELECT 1 AS a", device="cpu")
    try:
        with pytest.raises(omx.ArgError):
            omx.write_parquet(t, bad_path)
        with omx.connect() as conn:
            with pytest.raises(omx.ArgError):
                conn.register("ok", bad_path)
            with pytest.raises(omx.ArgError):
                conn.register("bad\x00name", t)
            with pytest.raises(omx.ArgError):
                conn.pin("bad\x00name")
            with pytest.raises(omx.ArgError):
                conn.unpin("bad\x00name")
            with pytest.raises(omx.ArgError):
                conn.is_pinned("bad\x00name")
            with pytest.raises(omx.ArgError):
                conn.unregister("bad\x00name")
            with pytest.raises(omx.ArgError):
                conn.sql("SELECT 1\x00DROP", device="cpu")
        with pytest.raises(omx.ArgError):
            omx.sql("SELECT 1\x00DROP", device="cpu")
    finally:
        t.close()

    # Empty Parquet Scan has len == 0 but remains truthy as a live handle
    import pyarrow.parquet as pq
    empty_pq = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"x": pa.array([], type=pa.int64())}), empty_pq)
    with omx.scan_parquet(empty_pq) as sc:
        assert len(sc) == 0
        assert bool(sc) is True


def test_compact_probe_keys_sliced_hashed_join(omx):
    """Regression test for sqlexec._run_hashed row0 byte-stride bug on compact Int32/UInt8 probe keys
    under JobCtl chunk slicing (n > 2 * JOB_RANGE_ROWS = 4,194,304 rows): single-stage and 2-stage star join."""
    import numpy as np
    import pyarrow as pa

    n = 4_400_000  # > 2 * 2,097,152 so JobCtl exact slicing runs at least 3 chunks with row0 > 0
    idx = np.arange(n, dtype=np.int64)
    # Compact Int32 probe key (fk1) and small-domain UInt8-like Int32 key (fk2)
    fk1 = ((idx % 1000) + 1).astype(np.int32)
    fk2 = ((idx % 50) + 1).astype(np.int32)
    val = ((idx % 7) + 1).astype(np.int64)

    fact = pa.table({"fk1": fk1, "fk2": fk2, "val": val})
    d1_k = np.arange(1, 1001, dtype=np.int32)
    dim1 = pa.table({"k1": d1_k, "g1": (d1_k % 10).astype(np.int32), "w1": ((d1_k % 3) + 1).astype(np.int64)})
    d2_k = np.arange(1, 51, dtype=np.int32)
    dim2 = pa.table({"k2": d2_k, "g2": (d2_k % 5).astype(np.int32), "w2": ((d2_k % 4) + 1).astype(np.int64)})

    # Compute exact ground truth in numpy (no DuckDB dependency required)
    w1_arr = (fk1.astype(np.int64) % 3) + 1
    w2_arr = (fk2.astype(np.int64) % 4) + 1
    g1_arr = fk1 % 10
    g2_arr = fk2 % 5

    # Single-stage join: group by g1, sum(val * w1)
    want_1 = []
    for g in range(10):
        m = g1_arr == g
        want_1.append((g, int(np.sum(val[m] * w1_arr[m])), int(np.sum(m))))

    # Two-stage star join: group by (g1, g2), sum(val * w1 * w2)
    want_2 = []
    for g1 in range(10):
        for g2 in range(5):
            m = (g1_arr == g1) & (g2_arr == g2)
            cnt = int(np.sum(m))
            if cnt > 0:
                want_2.append((g1, g2, int(np.sum(val[m] * w1_arr[m] * w2_arr[m])), cnt))

    with omx.connect() as conn:
        conn.register("fact", fact)
        conn.register("dim1", dim1)
        conn.register("dim2", dim2)

        q1 = (
            "SELECT dim1.g1, SUM(fact.val * dim1.w1) AS s, COUNT(*) AS c "
            "FROM fact JOIN dim1 ON fact.fk1 = dim1.k1 "
            "GROUP BY dim1.g1 ORDER BY dim1.g1"
        )
        assert conn.sql(q1, device="cpu").fetchall() == want_1

        q2 = (
            "SELECT dim1.g1, dim2.g2, SUM(fact.val * dim1.w1 * dim2.w2) AS s, COUNT(*) AS c "
            "FROM fact JOIN dim1 ON fact.fk1 = dim1.k1 JOIN dim2 ON fact.fk2 = dim2.k2 "
            "GROUP BY dim1.g1, dim2.g2 ORDER BY dim1.g1, dim2.g2"
        )
        assert conn.sql(q2, device="cpu").fetchall() == want_2
