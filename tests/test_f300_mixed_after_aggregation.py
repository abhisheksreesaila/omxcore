"""F-300: after aggregation, a CASE, COALESCE or IS DISTINCT FROM that mixes an INT or DECIMAL aggregate (or key) with a FLOAT one read the
integer's bits as a double: COALESCE(SUM(x), AVG(f)) was 1.5e-323 for a sum of 3. Every shape equals DuckDB, on the CPU and the GPU."""
import re
from decimal import Decimal as D

import pyarrow as pa
import pytest

import capi_common  # noqa: F401  (finds this checkout's library)
import omxcore
from conftest import oracle_connection

pytest.importorskip("duckdb")
BIG = 2**62
T = pa.table({
    "g": pa.array([1, 1, 2, 3, 3, None], pa.int64()), "x": pa.array([1, 2, None, 7, -9, 4], pa.int64()),
    "e": pa.array([D("1.10"), None, D("3.30"), None, None, D("-0.05")], pa.decimal128(10, 2)), "f": pa.array([1.5, 2.5, 5.0, None, None, -2.0]),
    "b": pa.array([BIG + 123456789, BIG, 5, BIG, BIG, None], pa.int64()),      # SUM(b) passes int64 in groups 1 and 3
    "w": pa.array([D("90000000000000000.12")] * 2 + [D("3.75"), D("-90000000000000000.55"), D("-90000000000000000.55"), None], pa.decimal128(19, 2)),
    "m": pa.array([4 * 10**9, 7, 3, None, 5, 1], pa.int64()), "r": pa.array([1.1, 2.2, None, 3.3, 0.1, 5.5], pa.float32())})      # SUM(m) * SUM(m) passes it
VALUES = [
    "COALESCE(SUM(x), AVG(f))", "COALESCE(AVG(f), SUM(x))", "COALESCE(SUM(e), AVG(f))", "COALESCE(AVG(f), SUM(e), 0)", "COALESCE(AVG(f), g)", "COALESCE(g, AVG(f), -1)", "COALESCE(MIN(g), AVG(f), -1)",
    "CASE WHEN COUNT(*) > 1 THEN SUM(x) ELSE AVG(f) END", "CASE WHEN COUNT(*) > 1 THEN AVG(f) ELSE COUNT(*) END", "CASE WHEN COUNT(*) > 1 THEN AVG(f) ELSE SUM(e) END",
    "CASE WHEN COUNT(*) > 1 THEN SUM(x) + 1 ELSE AVG(f) END", "CASE WHEN COUNT(*) > 1 THEN 1 WHEN g = 2 THEN AVG(f) END", "CASE WHEN g = 1 THEN SUM(x) / 2 ELSE SUM(x) END",
    "CASE WHEN g = 2 THEN NULL WHEN g = 1 THEN AVG(f) ELSE SUM(e) END", "NULLIF(SUM(x), AVG(f))", "NULLIF(AVG(f), SUM(x))", "NULLIF(COUNT(*), AVG(f))",
    "SUM(x) IS DISTINCT FROM AVG(f)", "AVG(f) IS NOT DISTINCT FROM COUNT(*)", "AVG(f) IN (2, 5)", "SUM(x) IN (3, 2.5)", "AVG(f) BETWEEN COUNT(*) AND SUM(x)",
    "GREATEST(SUM(x), AVG(f))", "LEAST(SUM(e), AVG(f), 1)", "COALESCE(AVG(f), SUM(x)) + SUM(x)", "ROUND(COALESCE(AVG(f), SUM(x)))", "CAST(COALESCE(AVG(f), SUM(x)) AS INTEGER)",
    "COALESCE(SUM(b), AVG(f))", "COALESCE(AVG(f), SUM(b))", "CASE WHEN COUNT(*) > 1 THEN SUM(b) ELSE AVG(f) END", "COALESCE(SUM(b), SUM(x), AVG(f))",
    "SUM(b) IS DISTINCT FROM AVG(f)", "SUM(m) * SUM(m) + AVG(f)", "COALESCE(AVG(f), SUM(m) * SUM(m))", "COALESCE(SUM(w) * 10, AVG(f))", "COALESCE(AVG(f), SUM(w))",
    # a REAL is rounded to 32 bits, past int64 too, and when another column takes the stage to 128 bits
    "CAST(SUM(b) AS REAL)", "CAST(SUM(w) AS REAL)", "CAST(SUM(m) * SUM(m) AS REAL)", "CAST(SUM(x) + 16777216 AS REAL)", "CAST(SUM(e) AS REAL)",
    # a NULL that is a DOUBLE makes the whole a DOUBLE
    "COALESCE(CAST(NULL AS DOUBLE), SUM(e))", "COALESCE(CAST(NULL AS DOUBLE), SUM(b))", "CASE WHEN g = 1 THEN CAST(NULL AS DOUBLE) ELSE SUM(e) END",
    "GREATEST(SUM(e), CAST(NULL AS DOUBLE))", "COALESCE((SELECT AVG(f) FROM t WHERE 1 = 0), SUM(e))", "COALESCE(NULL + AVG(f), SUM(e))", "COALESCE(CAST(NULL AS DECIMAL(18, 4)), SUM(e))",
    "CASE WHEN AVG(f) > 2 THEN COUNT(*) ELSE SUM(x) END", "COALESCE(CASE WHEN g = 1 THEN SUM(x) END, AVG(f))",
]


def _family(t):
    return "float" if pa.types.is_floating(t) else "number"             # (a REAL comes back as a double holding the 32-bit value: docs/reference.md)


def _same(sql, device="cpu", t=T, rel=None):
    """The rows, and whether each column is a float or an exact number (3 == 3.0 in Python, so the rows alone don't tell)."""
    con = oracle_connection()
    con.register("t", t)
    ours, duck = omxcore.sql(sql, tables={"t": t}, device=device), con.execute(sql).to_arrow_table()
    assert ours.device == device
    got = ours.to_arrow()
    assert [_family(f.type) for f in got.schema] == [_family(f.type) for f in duck.schema]
    a, b = ([tuple(r.values()) for r in x.to_pylist()] for x in (got, duck))
    if rel is None:
        assert a == b
        return
    for x, y in zip(a, b, strict=True):
        assert [v is None for v in x] == [v is None for v in y]
        assert [float(v) for v in x if v is not None] == pytest.approx([float(v) for v in y if v is not None], rel=rel)


@pytest.mark.parametrize("v", VALUES)
def test_select_having_and_order(v):
    _same(f"SELECT g, {v} AS v FROM t GROUP BY g ORDER BY g")
    _same(f"SELECT g, SUM(b) AS b, {v} AS v FROM t GROUP BY g ORDER BY g")           # the same with the stage in 128 bits
    if not re.search(r"(?<!MIN\()\bg\b", v):                 # a query without GROUP BY can't name the key
        _same(f"SELECT {v} AS v FROM t")
    _same(f"SELECT g FROM t GROUP BY g HAVING ({v}) IS NOT NULL ORDER BY {v}, g")


@pytest.mark.parametrize("q", [
    "SELECT g, SUM(x) AS s, s + 1 AS s1, COALESCE(s, AVG(f)) AS c FROM t GROUP BY g ORDER BY g",
    "SELECT g, CAST(NULL AS INTEGER) AS n, COALESCE(n, AVG(f)) AS c FROM t GROUP BY g ORDER BY g",      # n stays an INTEGER
    "SELECT g, GREATEST(CAST(NULL AS DOUBLE), CAST(NULL AS INTEGER)) AS c FROM t", "SELECT CASE WHEN x > 1 THEN CAST(NULL AS DOUBLE) END AS c FROM t",
    "SELECT COALESCE(CAST(NULL AS DOUBLE), e) AS c, CASE WHEN x > 1 THEN CAST(NULL AS DOUBLE) ELSE x END AS d FROM t",
    "SELECT r AS v FROM t UNION ALL SELECT m AS v FROM t", "SELECT e AS v FROM t UNION ALL SELECT r AS v FROM t", "SELECT r AS v FROM t UNION ALL SELECT r AS v FROM t",
    "SELECT r AS v FROM t UNION ALL SELECT f AS v FROM t", "SELECT x AS v FROM t UNION ALL SELECT f AS v FROM t",
])
def test_aliases_rows_and_unions(q):
    _same(q)


@pytest.mark.parametrize("v", ["COALESCE(SUM(k), AVG(d))", "COALESCE(AVG(d), SUM(k))", "CASE WHEN g = 1 THEN AVG(d) ELSE SUM(d) END", "CASE WHEN g = 1 THEN SUM(k) / 2 ELSE COUNT(*) END",
                               "SUM(k) IS DISTINCT FROM AVG(d)", "COALESCE(AVG(d), SUM(big))", "CAST(SUM(big) AS REAL)", "COALESCE(CAST(NULL AS DOUBLE), SUM(d))"])
def test_on_the_gpu(v):
    if not omxcore.gpu_available():
        pytest.skip("no GPU here")
    n = 200_000
    t = pa.table({"g": pa.array([i % 5 for i in range(n)], pa.int64()), "k": pa.array([None if i % 5 == 2 else i for i in range(n)], pa.int64()),
                  "d": pa.array([None if i % 5 == 3 else D(i % 1000) / 100 for i in range(n)], pa.decimal128(10, 2)), "big": pa.array([2**50 + i for i in range(n)], pa.int64())})
    _same(f"SELECT g, {v} AS v FROM t GROUP BY g ORDER BY g", "gpu", t, 1e-12)
    _same(f"SELECT g FROM t GROUP BY g HAVING ({v}) IS NOT NULL ORDER BY {v}, g", "gpu", t, 1e-12)
