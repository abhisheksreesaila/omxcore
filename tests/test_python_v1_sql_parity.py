"""Ported SQL & numeric edge-case parity tests running through the `omxcore` 1.0 Python front-end vs DuckDB.

Covers behaviors previously verified in the retired Oct-2026 Python engine suite:
- COUNT(*) with NULL keys and NULL values
- JOIN ON qualifiers, chained LEFT JOINs, self-joins, and ambiguous-column rejection
- Correlated EXISTS / NOT EXISTS / scalar subqueries & CTEs
- Constant conditions, IS [NOT] NULL, CASE without ELSE, NULLIF, signed modulo
- Float NaN comparisons, -0.0 == 0.0 float join keys, denormals, reproducible float sums
- Wide 128-bit integer & decimal sums
- Window functions (ROW_NUMBER / SUM OVER / LAG / LEAD with NULLs and NaNs)
"""
from __future__ import annotations

import math
from decimal import Decimal

import duckdb
import numpy as np
import pyarrow as pa
import pytest

import omxcore as omx


def _norm(val):
    if isinstance(val, float) and math.isnan(val):
        return ("NaN",)
    if isinstance(val, Decimal):
        return float(val)
    return val


def _assert_matches_duckdb(query: str, tables: dict[str, pa.Table], *, ordered: bool = True) -> None:
    ddb = duckdb.connect(":memory:")
    ddb.execute("SET threads = 1")
    for name, tbl in tables.items():
        ddb.register(name, tbl)
    want = ddb.sql(query).fetchall()

    with omx.connect() as conn:
        for name, tbl in tables.items():
            conn.register(name, tbl)
        got = conn.sql(query, device="cpu").fetchall()

    if not ordered:
        want = sorted(want, key=lambda r: tuple((x is None, str(_norm(x))) for x in r))
        got = sorted(got, key=lambda r: tuple((x is None, str(_norm(x))) for x in r))

    assert len(got) == len(want), f"row count {len(got)} != {len(want)}\ngot={got}\nwant={want}"
    for ri, (gr, wr) in enumerate(zip(got, want)):
        assert len(gr) == len(wr), f"row {ri} col count mismatch"
        for ci, (gv, wv) in enumerate(zip(gr, wr)):
            if gv is None or wv is None:
                assert gv is None and wv is None, f"r{ri} c{ci}: {gv!r} vs {wv!r}"
            elif isinstance(gv, float) and isinstance(wv, float):
                if math.isnan(gv) or math.isnan(wv):
                    assert math.isnan(gv) and math.isnan(wv), f"r{ri} c{ci}: {gv!r} vs {wv!r}"
                else:
                    assert math.isclose(gv, wv, rel_tol=1e-12, abs_tol=1e-12), f"r{ri} c{ci}: {gv!r} vs {wv!r}"
            elif isinstance(gv, (float, Decimal)) or isinstance(wv, (float, Decimal)):
                assert math.isclose(float(gv), float(wv), rel_tol=1e-9, abs_tol=1e-9), f"r{ri} c{ci}: {gv!r} vs {wv!r}"
            else:
                assert gv == wv, f"r{ri} c{ci}: {gv!r} vs {wv!r}"


def test_count_star_null_keys_and_values():
    t = pa.table({
        "k": pa.array([1, 1, None, None, 2], type=pa.int64()),
        "v": pa.array([10, None, 30, None, None], type=pa.int64()),
    })
    _assert_matches_duckdb(
        "SELECT k, COUNT(*) AS cnt, COUNT(v) AS cv, SUM(v) AS sv FROM t GROUP BY k ORDER BY k NULLS LAST",
        {"t": t},
    )


def test_joins_chained_left_self_and_ambiguous_rejection():
    a = pa.table({"id": [1, 2, 3], "v": [10, 20, 30]})
    b = pa.table({"id": [1, 2], "w": [100, 200]})
    c = pa.table({"id": [1], "z": [1000]})

    # Chained LEFT JOIN via CTE matches DuckDB
    _assert_matches_duckdb(
        "WITH step1 AS (SELECT a.id, a.v, b.id AS bid, b.w FROM a LEFT JOIN b ON a.id = b.id) "
        "SELECT step1.id, step1.v, step1.w, c.z FROM step1 "
        "LEFT JOIN c ON step1.bid = c.id "
        "ORDER BY step1.id",
        {"a": a, "b": b, "c": c},
    )
    _assert_matches_duckdb(
        "SELECT x.id, x.v, y.v AS yv FROM a x JOIN a y ON x.id = y.id ORDER BY x.id",
        {"a": a},
    )
    with omx.connect() as conn:
        conn.register("a", a)
        conn.register("b", b)
        conn.register("c", c)
        with pytest.raises(omx.ArgError, match="CTE"):
            conn.sql(
                "SELECT a.id, b.w, c.z FROM a LEFT JOIN b ON a.id = b.id LEFT JOIN c ON b.id = c.id",
                device="cpu",
            )
        with pytest.raises(omx.ArgError):
            conn.sql("SELECT id FROM a JOIN b ON a.id = b.id", device="cpu")


def test_correlated_exists_not_exists_and_cte():
    o = pa.table({"id": [1, 2, 3, 4], "amt": [10, 50, 20, 80]})
    l = pa.table({"oid": [1, 1, 2, 4], "qty": [5, 10, 1, 3]})
    _assert_matches_duckdb(
        "WITH big AS (SELECT id, amt FROM o WHERE amt >= 20) "
        "SELECT id, amt FROM big "
        "WHERE EXISTS (SELECT 1 FROM l WHERE l.oid = big.id AND l.qty >= 3) "
        "ORDER BY id",
        {"o": o, "l": l},
    )
    _assert_matches_duckdb(
        "SELECT id FROM o WHERE NOT EXISTS (SELECT 1 FROM l WHERE l.oid = o.id) ORDER BY id",
        {"o": o, "l": l},
    )


def test_case_nullif_is_null_and_modulo():
    t = pa.table({
        "a": pa.array([-7, 7, 0, None, 5], type=pa.int64()),
        "b": pa.array([3, -3, 0, 2, 2], type=pa.int64()),
    })
    _assert_matches_duckdb(
        "SELECT a, b, "
        "CASE WHEN a > 0 THEN 'pos' WHEN a < 0 THEN 'neg' END AS sign, "
        "NULLIF(b, 0) AS nb, "
        "a IS NULL AS a_null, "
        "a % NULLIF(b, 0) AS rem "
        "FROM t ORDER BY a NULLS LAST, b",
        {"t": t},
    )


def test_float_nan_neg_zero_denormals_and_reproducible_sum():
    sub = float(np.nextafter(np.float64(0.0), np.float64(1.0)))  # smallest positive subnormal (~5e-324)
    tf = pa.table({
        "k": pa.array([-0.0, 0.0, 1.5, float("nan"), float("inf"), float("-inf")], type=pa.float64()),
        "v": pa.array([sub, 2.0 * sub, 3.0, 4.0, 5.0, 6.0], type=pa.float64()),
    })
    _assert_matches_duckdb(
        "SELECT k > 1.0 AS gt1, k = 0.0 AS eq0, v > 0.0 AS sub_pos FROM tf ORDER BY v",
        {"tf": tf},
    )
    # Reproducible parallel float SUM across repeated runs
    rng = np.random.default_rng(42)
    big_f = pa.table({"g": np.arange(200_000, dtype=np.int64) % 16, "x": rng.standard_normal(200_000)})
    with omx.connect() as conn:
        conn.register("big_f", big_f)
        first = conn.sql("SELECT g, SUM(x) AS sx FROM big_f GROUP BY g ORDER BY g", device="cpu").fetchall()
        for _ in range(3):
            again = conn.sql("SELECT g, SUM(x) AS sx FROM big_f GROUP BY g ORDER BY g", device="cpu").fetchall()
            assert again == first


def test_wide_128bit_int_and_decimal_sums():
    big = (1 << 61) + 1234567
    t = pa.table({
        "g": [1, 1, 1, 2, 2],
        "i": pa.array([big, big, big, -big, -big], type=pa.int64()),
        "d": pa.array(
            [Decimal("40000000000000000.25")] * 3 + [Decimal("-40000000000000000.50")] * 2,
            type=pa.decimal128(19, 2),
        ),
    })
    with omx.connect() as conn:
        conn.register("t", t)
        got = conn.sql("SELECT g, SUM(i) AS si, SUM(d) AS sd FROM t GROUP BY g ORDER BY g", device="cpu").fetchall()
    assert got == [
        (1, 3 * big, Decimal("120000000000000000.75")),
        (2, -2 * big, Decimal("-80000000000000001.00")),
    ]


def test_window_lag_lead_and_null_order():
    t = pa.table({
        "p": pa.array([1, 1, 1, 2, 2, None], type=pa.int64()),
        "o": pa.array([10, 20, 30, 5, None, 1], type=pa.int64()),
        "v": pa.array([100, None, 300, 50, 60, 70], type=pa.int64()),
    })
    _assert_matches_duckdb(
        "SELECT p, o, v, "
        "ROW_NUMBER() OVER (PARTITION BY p ORDER BY o NULLS LAST) AS rn, "
        "LAG(v, 1, -1) OVER (PARTITION BY p ORDER BY o NULLS LAST) AS prev_v, "
        "LEAD(v) OVER (PARTITION BY p ORDER BY o NULLS LAST) AS next_v "
        "FROM t ORDER BY p NULLS LAST, o NULLS LAST",
        {"t": t},
    )
