"""F-300: after aggregation, a CASE, COALESCE or IS DISTINCT FROM that mixes an INT or DECIMAL aggregate (or key) with a FLOAT one read the
integer's bits as a double: COALESCE(SUM(x), AVG(f)) was 1.5e-323 for a sum of 3. Every shape equals DuckDB, on the CPU and the GPU."""
import re
from decimal import Decimal as D

import pyarrow as pa
import pytest

import capi_common  # noqa: F401  (finds this checkout's library)
import omxcore

duckdb = pytest.importorskip("duckdb")
BIG = 2**62
T = pa.table({
    "g": pa.array([1, 1, 2, 3, 3, None], pa.int64()), "x": pa.array([1, 2, None, 7, -9, 4], pa.int64()),
    "e": pa.array([D("1.10"), None, D("3.30"), None, None, D("-0.05")], pa.decimal128(10, 2)), "f": pa.array([1.5, 2.5, 5.0, None, None, -2.0]),
    "b": pa.array([BIG, BIG, 5, BIG, BIG, None], pa.int64())})      # SUM(b) passes int64 in groups 1 and 3
VALUES = [
    "COALESCE(SUM(x), AVG(f))", "COALESCE(AVG(f), SUM(x))", "COALESCE(SUM(e), AVG(f))", "COALESCE(AVG(f), SUM(e), 0)", "COALESCE(AVG(f), g)", "COALESCE(g, AVG(f), -1)", "COALESCE(MIN(g), AVG(f), -1)",
    "CASE WHEN COUNT(*) > 1 THEN SUM(x) ELSE AVG(f) END", "CASE WHEN COUNT(*) > 1 THEN AVG(f) ELSE COUNT(*) END", "CASE WHEN COUNT(*) > 1 THEN AVG(f) ELSE SUM(e) END",
    "CASE WHEN COUNT(*) > 1 THEN SUM(x) + 1 ELSE AVG(f) END", "CASE WHEN COUNT(*) > 1 THEN 1 WHEN g = 2 THEN AVG(f) END", "CASE WHEN g = 1 THEN SUM(x) / 2 ELSE SUM(x) END",
    "CASE WHEN g = 2 THEN NULL WHEN g = 1 THEN AVG(f) ELSE SUM(e) END", "NULLIF(SUM(x), AVG(f))", "NULLIF(AVG(f), SUM(x))", "NULLIF(COUNT(*), AVG(f))",
    "SUM(x) IS DISTINCT FROM AVG(f)", "AVG(f) IS NOT DISTINCT FROM COUNT(*)", "AVG(f) IN (2, 5)", "SUM(x) IN (3, 2.5)", "AVG(f) BETWEEN COUNT(*) AND SUM(x)",
    "GREATEST(SUM(x), AVG(f))", "LEAST(SUM(e), AVG(f), 1)", "COALESCE(AVG(f), SUM(x)) + SUM(x)", "ROUND(COALESCE(AVG(f), SUM(x)))", "CAST(COALESCE(AVG(f), SUM(x)) AS INTEGER)",
    "COALESCE(SUM(b), AVG(f))", "COALESCE(AVG(f), SUM(b))", "CASE WHEN COUNT(*) > 1 THEN SUM(b) ELSE AVG(f) END", "COALESCE(SUM(b), SUM(x), AVG(f))",
    "CASE WHEN AVG(f) > 2 THEN COUNT(*) ELSE SUM(x) END", "COALESCE(CASE WHEN g = 1 THEN SUM(x) END, AVG(f))",
]


def _both(sql, device="cpu"):
    con = duckdb.connect()
    con.register("t", T)
    return omxcore.sql(sql, tables={"t": T}, device=device).fetchall(), con.execute(sql).fetchall()


@pytest.mark.parametrize("v", VALUES)
def test_select_having_and_order(v):
    ours, duck = _both(f"SELECT g, {v} AS v FROM t GROUP BY g ORDER BY g")
    assert ours == duck
    if not re.search(r"(?<!MIN\()\bg\b", v):                 # a query without GROUP BY can't name the key
        ours, duck = _both(f"SELECT {v} AS v FROM t")
        assert ours == duck
    ours, duck = _both(f"SELECT g FROM t GROUP BY g HAVING ({v}) IS NOT NULL ORDER BY {v}, g")
    assert ours == duck


@pytest.mark.parametrize("v", ["COALESCE(SUM(k), AVG(d))", "CASE WHEN g = 1 THEN AVG(d) ELSE SUM(d) END", "CASE WHEN g = 1 THEN SUM(k) / 2 ELSE COUNT(*) END"])
def test_on_the_gpu(v):
    if not omxcore.gpu_available():
        pytest.skip("no GPU here")
    n = 200_000
    t = pa.table({"g": pa.array([i % 5 for i in range(n)], pa.int64()), "k": pa.array(range(n), pa.int64()), "d": pa.array([D(i % 1000) / 100 for i in range(n)], pa.decimal128(10, 2))})
    con = duckdb.connect()
    con.register("t", t)
    q = f"SELECT g, {v} AS v FROM t GROUP BY g ORDER BY g"
    r = omxcore.sql(q, tables={"t": t}, device="gpu")
    assert r.device == "gpu"
    for (g, a), (h, b) in zip(r.fetchall(), con.execute(q).fetchall(), strict=True):
        assert g == h and a == pytest.approx(b, rel=1e-12)
