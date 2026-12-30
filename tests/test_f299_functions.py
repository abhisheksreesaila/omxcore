"""F-299: ROUND, FLOOR, CEIL, ABS, SQRT, GREATEST, LEAST and the time between two timestamps, equal to DuckDB: values (the sign of zero, NaN and the last bit of a
double included), result types, NULLs; in the select list, aggregates, WHERE, GROUP BY, HAVING and ORDER BY; from an Arrow table and a Parquet file; CPU and GPU.
What cannot be right is an error that says so."""
from __future__ import annotations

import datetime as dt
import random
import struct
from decimal import Decimal

import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import omxcore
from conftest import oracle_connection

N = 4000
FLOATS = [0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.49999999999999994, 1.005, -1.005, 2.675, 15.0, -25.0, 1e300, -1e300, 5e-324, 4503599627370497.5,
          9007199254740993.0, float("nan"), float("inf"), float("-inf"), 123.456, -0.2, 0.05, 1e22, 3e23]
INTS = [0, 1, -1, 4, 5, -5, 6, 14, 15, -15, 25, 149, 150, -150, 12345, -98765, 2**53 + 1, -(2**53) - 1, 10**15 + 5]
CENTS = [0, 1, -1, 4, 5, -5, 49, 50, -50, 51, 99, 100, 149, 150, -150, 250, -250, 1235, -1235, 999999999999, -999999999999]


def make_table(n=N, seed=1):
    rng = random.Random(seed)

    def col(special, other, every):
        return [None if i % every == 0 else special[i % len(special)] if i < 40 * len(special) else other() for i in range(n)]

    t0 = dt.datetime(2024, 1, 1)
    us = lambda: rng.randrange(-10**15, 10**15)
    a = [None if i % 17 == 0 else t0 + dt.timedelta(microseconds=us()) for i in range(n)]
    b = [None if i % 19 == 0 else t0 + dt.timedelta(microseconds=us() if i % 3 else rng.randrange(0, 7 * 10**9)) for i in range(n)]
    return pa.table({
        "k": pa.array(range(n), pa.int64()),
        "g": pa.array([i % 7 for i in range(n)], pa.int64()),
        "i": pa.array(col(INTS, lambda: rng.randrange(-10**6, 10**6), 11), pa.int64()),
        "j": pa.array(col(INTS[::-1], lambda: rng.randrange(-300, 300), 13), pa.int64()),
        "d": pa.array([None if v is None else Decimal(v).scaleb(-2) for v in col(CENTS, lambda: rng.randrange(-10**5, 10**5), 7)], pa.decimal128(12, 2)),
        "e": pa.array([Decimal(rng.randrange(-10**8, 10**8)).scaleb(-4) for _ in range(n)], pa.decimal128(18, 4)),
        "f": pa.array(col(FLOATS, lambda: rng.uniform(-1e4, 1e4), 9), pa.float64()),
        "h": pa.array([rng.randrange(-4000, 4000) / 8 for _ in range(n)], pa.float64()),
        "p": pa.array([None if i % 5 == 0 else rng.uniform(0, 1e6) for i in range(n)], pa.float64()),
        "r": pa.array([None if i % 6 == 0 else rng.uniform(-100, 100) for i in range(n)], pa.float32()),
        "a": pa.array(a, pa.timestamp("us")), "b": pa.array(b, pa.timestamp("us")),
        "day": pa.array([dt.date(2020, 1, 1) + dt.timedelta(days=i % 900) for i in range(n)], pa.date32()),
        "s": pa.array(["xy"[i % 2] for i in range(n)]),
    })


@pytest.fixture(scope="module", params=["arrow", "parquet"])
def both(request, tmp_path_factory):
    t = make_table()
    mx, dk = omxcore.connect(), oracle_connection()
    own_table(dk, "t", t)
    if request.param == "parquet":
        path = tmp_path_factory.mktemp("f299") / "t.parquet"
        pq.write_table(t, path, row_group_size=900)
        mx.register("t", str(path))
    else:
        mx.register("t", t)
    yield mx, dk
    mx.close()


def own_table(dk, name, t):
    """A table of DuckDB's own: over a registered Arrow table a filter runs inside Arrow, where NaN >= 0 is false (in DuckDB it is true)."""
    dk.register("arrow_" + name, t)
    dk.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM arrow_{name}")


def _plain(v):
    if isinstance(v, float):
        return "nan" if v != v else struct.pack("<d", v)          # bits: -0.0 is not 0.0
    return Decimal(v) if isinstance(v, int) and not isinstance(v, bool) else v


def _family(t):
    if pa.types.is_decimal(t):
        return f"decimal .{t.scale}"
    return "int" if pa.types.is_integer(t) else "float" if pa.types.is_floating(t) else "timestamp" if pa.types.is_timestamp(t) else str(t)


def _table(dk, q):
    out = dk.execute(q).arrow()
    return out.read_all() if hasattr(out, "read_all") else out


def same(both, q, types=True, **kw):
    mx, dk = both
    want = _table(dk, q)
    got = mx.sql(q, **kw).to_arrow()
    if types:
        assert [_family(f.type) for f in got.schema] == [_family(f.type) for f in want.schema], q
    a = [tuple(map(_plain, r)) for r in zip(*(c.to_pylist() for c in got.columns))]
    b = [tuple(map(_plain, r)) for r in zip(*(c.to_pylist() for c in want.columns))]
    assert len(a) == len(b), q
    for x, y in zip(a, b):
        assert x == y, q
    return got


ROUNDS = [f"ROUND({c})" for c in "idefhr"] + [f"ROUND({c}, {n})" for c in "idefhr" for n in (0, 1, 2, 3, 9, -1, -2, -3)] + ["ROUND(i, -20)", "ROUND(e, -20)", "ROUND(f, -20)"]
ROUNDS += [f"ROUND({c}, {n})" for c in "fhp" for n in (15, 22, 23, 210, 300, 308, 309, 400, -22, -23, -308, -309, -400)
           if sys.platform != "darwin" or abs(n) not in (23, 210)]      # DuckDB rounds with the system's pow, and macOS's is one unit off Linux's at these two
ROUNDS += ["ROUND(d, NULL) IS NULL", "ROUND(f, NULL)"]
UNARY = [f"{fn}({c})" for fn in ("FLOOR", "CEIL", "CEILING", "ABS") for c in "idefhr"]
SQRTS = ["SQRT(p)", "SQRT(ABS(i))", "SQRT(ABS(d))", "SQRT(ABS(e))", "SQRT(ABS(r))", "SQRT(ABS(f))", "SQRT(0.25)", "SQRT(-0.0e0)", "SQRT(NULL)"]
PICKS = [f"{fn}({args})" for fn in ("GREATEST", "LEAST") for args in
         ("i, j", "i, 3", "i, NULL", "NULL, i, j", "i, d", "d, e, g", "d, 1.555", "i, f", "f, h", "h, f", "f, -0.0e0", "-0.0e0, f", "f, p, h", "d, f", "r, r", "r, g", "r, f",
          "a, b", "day, DATE '2021-06-01'", "a, day", "i", "d, g, 7, e", "ABS(i), j * 2, -i")]
TIMES = ["EXTRACT(EPOCH FROM a - b)", "EXTRACT(EPOCH FROM (b - a))", "DATE_PART('epoch', a - b)", "EXTRACT(EPOCH FROM a - day)", "EXTRACT(EPOCH FROM day - a)",
         "EXTRACT(EPOCH FROM a - TIMESTAMP '2024-01-01 00:00:00')", "EXTRACT(EPOCH FROM a - b) / 60",
         "DATE_DIFF('minute', a, b)", "DATE_DIFF('hour', a, b)", "DATE_DIFF('second', b, a)", "ROUND(EXTRACT(EPOCH FROM b - a) / 60, 1)"]
NESTED = ["ROUND(d) + 1", "2 - FLOOR(d)", "ROUND(d) * 2", "FLOOR(ROUND(d) - i)", "GREATEST(CEIL(d), i)", "COALESCE(ROUND(d), 0)", "ROUND(ABS(d) * 1.5, 1)", "ROUND(d / 7, 2)", "FLOOR(i / 10)", "ABS(FLOOR(d))", "CASE WHEN f >= 0 THEN SQRT(f) END", "COALESCE(ROUND(d, 1), 0)", "CAST(ROUND(h) AS BIGINT)",
          "-ROUND(d)", "ROUND(i * 1.0, 0)", "ROUND(2.5)", "ROUND(-2.55, 1)", "FLOOR(-1.5)", "CEIL(-1.5)", "ABS(-5)", "ROUND(1250, -2)", "ROUND(2.5e0)", "ABS(-1.5)"]


@pytest.mark.parametrize("e", ROUNDS + UNARY + SQRTS + PICKS + TIMES + NESTED)
def test_the_select_list(both, e):
    same(both, f"SELECT k, {e} AS v FROM t ORDER BY k")


@pytest.mark.parametrize("q", [
    "SELECT g, SUM(ROUND(d, 1)) AS v, SUM(ABS(i)) AS w, MIN(FLOOR(d)) AS x, MAX(CEIL(e)) AS y, COUNT(ROUND(i, -1)) AS z FROM t GROUP BY g ORDER BY g",
    "SELECT SUM(GREATEST(d, 0)) AS v, SUM(LEAST(i, j)) AS w, MIN(ABS(d)) AS x, MAX(ABS(e)) AS y FROM t",
    "SELECT g, MIN(SQRT(p)) AS v, MAX(ROUND(f, 1)) AS w, MIN(GREATEST(h, 0)) AS x, MAX(EXTRACT(EPOCH FROM b - a)) AS y FROM t GROUP BY g ORDER BY g",
    "SELECT SUM(ROUND(h)) AS v, SUM(FLOOR(i)) AS w, SUM(DATE_DIFF('minute', a, b)) AS m FROM t WHERE i BETWEEN -1000000 AND 1000000",
    "SELECT COUNT(DISTINCT ROUND(d, -1)) AS v, COUNT(DISTINCT ABS(j)) AS w FROM t",
    # over aggregates
    "SELECT g, ROUND(AVG(h), 2) AS v, ROUND(SUM(d), 1) AS w, ROUND(SUM(j), -2) AS x, FLOOR(SUM(e)) AS y, CEIL(MIN(d)) AS z FROM t GROUP BY g ORDER BY g",
    "SELECT g, SQRT(SUM(ABS(e))) AS v, SQRT(COUNT(*)) AS w, ABS(MIN(j)) AS x, FLOOR(MIN(j)) AS y, ABS(AVG(h)) AS z FROM t GROUP BY g ORDER BY g",
    "SELECT g, GREATEST(MAX(j), 5, MIN(j)) AS v, LEAST(SUM(d), MAX(j)) AS w, GREATEST(AVG(h), MAX(j)) AS x, LEAST(1.5e0, COUNT(*), SUM(e)) AS y FROM t GROUP BY g ORDER BY g",
    "SELECT g, EXTRACT(EPOCH FROM MAX(a) - MIN(b)) AS v, EXTRACT(EPOCH FROM MAX(a) - MIN(b)) / 60 AS w, DATE_DIFF('minute', MIN(b), MAX(a)) AS x FROM t GROUP BY g ORDER BY g",
    "SELECT g, ROUND(MAX(r), 1) AS v, FLOOR(MIN(r)) AS w, ABS(MIN(r)) AS x, SQRT(MAX(r)) AS y FROM t GROUP BY g ORDER BY g",
    "SELECT ROUND(100.0 * SUM(CASE WHEN i > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct FROM t",
    # HAVING, ORDER BY
    "SELECT g, SUM(j) AS s FROM t GROUP BY g HAVING ABS(SUM(j)) > 100 AND ROUND(AVG(h)) < 1000 ORDER BY ABS(SUM(j)) DESC, g",
    "SELECT k, d FROM t WHERE d IS NOT NULL ORDER BY ABS(d) DESC, k LIMIT 50",
    "SELECT k, h FROM t ORDER BY ROUND(h, -1), k LIMIT 300 OFFSET 20",
    "SELECT k, ROUND(d, 1) AS v FROM t ORDER BY v DESC NULLS LAST, k LIMIT 60",
    "SELECT k, GREATEST(i, j) AS v FROM t ORDER BY 2 NULLS FIRST, 1",
    # WHERE
    "SELECT k FROM t WHERE ROUND(d) = 2 ORDER BY k",
    "SELECT k FROM t WHERE ABS(i) <= 5 AND FLOOR(d) < 10 ORDER BY k",
    "SELECT k FROM t WHERE f >= 0 AND SQRT(f) > 2 ORDER BY k",
    "SELECT k FROM t WHERE SQRT(p) BETWEEN 10 AND 200 OR CEIL(h) = -3 ORDER BY k",
    "SELECT k FROM t WHERE GREATEST(i, j) = LEAST(i, j) ORDER BY k",
    "SELECT k FROM t WHERE ROUND(f, 1) IS NULL OR ABS(f) > 1e200 ORDER BY k",
    "SELECT k FROM t WHERE ABS(j) IN (1, 5, 15, 200) ORDER BY k",
    "SELECT COUNT(*) AS n FROM t WHERE EXTRACT(EPOCH FROM b - a) > 3600 AND DATE_DIFF('minute', a, b) < 100000000",
    # GROUP BY: the expression, a number, an alias (F-288)
    "SELECT ROUND(d, -1) AS v, COUNT(*) AS n, SUM(d) AS s FROM t GROUP BY ROUND(d, -1) ORDER BY v NULLS FIRST",
    "SELECT FLOOR(d) AS v, COUNT(*) AS n FROM t GROUP BY 1 ORDER BY 1 NULLS LAST",
    "SELECT ABS(j) AS v, COUNT(*) AS n FROM t GROUP BY v ORDER BY v DESC NULLS LAST",
    'SELECT ABS(j) AS "My V", COUNT(*) AS n FROM t GROUP BY "My V" ORDER BY "My V" DESC NULLS LAST',
    "SELECT ROUND(h, -1) + 0.0e0 AS v, COUNT(*) AS n FROM t GROUP BY 1 ORDER BY n DESC, v",
    "SELECT FLOOR(j / 10) AS v, COUNT(*) AS n FROM t GROUP BY v ORDER BY v NULLS FIRST",
    "SELECT GREATEST(g, 3) AS v, LEAST(g, 2) AS w, COUNT(*) AS n FROM t GROUP BY 1, 2 ORDER BY 1, 2",
    "SELECT ROUND(i, -3) AS v, MIN(k) AS n FROM t GROUP BY v ORDER BY v NULLS FIRST",
    "SELECT DATE_DIFF('hour', a, b) AS v, COUNT(*) AS n FROM t GROUP BY v ORDER BY v NULLS FIRST",
    "SELECT DISTINCT ROUND(e, -2) AS v FROM t ORDER BY v",
    # an alias equal to a column: GROUP BY reads the column, ORDER BY the alias (DuckDB's rule)
    "SELECT ABS(j) AS j, k FROM t ORDER BY j NULLS FIRST, k",
    # joins, subqueries, windows
    "SELECT x.k, ROUND(x.d, 1) AS v, GREATEST(x.i, y.j) AS w FROM t x JOIN t y ON x.k = y.k WHERE ABS(y.j) < 100 ORDER BY x.k",
    "SELECT x.k, GREATEST(x.i, y.j) AS w, ABS(y.j) AS z FROM t x LEFT JOIN (SELECT k, j FROM t WHERE k < 100) y ON x.k = y.k ORDER BY x.k",
    "WITH q AS (SELECT k, ROUND(d) AS v FROM t) SELECT v, COUNT(*) AS n FROM q GROUP BY v ORDER BY v NULLS FIRST",
    "SELECT k, ROUND(SUM(j) OVER (ORDER BY k), -1) AS v, SUM(ABS(j)) OVER (PARTITION BY g ORDER BY k) AS w FROM t ORDER BY k",
    "SELECT k FROM t WHERE ABS(h) > (SELECT ROUND(AVG(ABS(h)), 1) FROM t) ORDER BY k",
])
def test_everywhere_else(both, q):
    same(both, q, types="SUM(" not in q and "sum(" not in q)          # (DuckDB's SUM of an INT is a HUGEINT, which Arrow has as decimal(38, 0))


def test_a_total_past_int64(both):
    q = ("SELECT ROUND(SUM(x), 2) AS a, FLOOR(SUM(x)) AS b, CEIL(-SUM(x)) AS c, ABS(-SUM(x)) AS d, GREATEST(SUM(x), 1) AS e, LEAST(NULL, -SUM(x), 1.5) AS f, "
         "ROUND(SUM(x), -3) AS g, SQRT(SUM(x)) AS h, ROUND(-SUM(x)) AS i FROM u")
    mx, dk = both
    u = pa.table({"x": pa.array([Decimal("99999999999999.5555")] * 3000, pa.decimal128(18, 4))})
    mx.register("u", u)
    dk.register("u", u)
    same(both, q)


def test_a_null_rounds_to_null_however_far(both):
    """(DuckDB answers 0 for ROUND(NULL::DECIMAL(12, 2), -20).)"""
    assert both[0].sql("SELECT ROUND(d, -20) AS v, COUNT(*) AS n FROM t GROUP BY 1 ORDER BY 1 NULLS FIRST").fetchall() == [(None, 572), (0, N - 572)]


def test_nanosecond_timestamps(both):
    mx, dk = both
    ns = [1000, 999, -1001, -999, 1704067200_123456789, 1704067200_123457000, None]
    t = pa.table({"a": pa.array(ns, pa.timestamp("ns")), "b": pa.array(ns[1:] + [5], pa.timestamp("ns"))})
    mx.register("ns", t)
    dk.register("ns", t)
    same(both, "SELECT EXTRACT(EPOCH FROM a - b) AS v FROM ns")


E = omxcore.OmxError


@pytest.mark.parametrize("e, says", [
    ("SQRT(i)", "square root of a negative number"),
    ("SQRT(d)", "square root of a negative number"),
    ("SQRT(f)", "square root of a negative number"),
    ("SQRT(-1)", "square root of a negative number"),
    ("ROUND(d, k)", "whole number constant"),
    ("ROUND(d, 1.5)", "whole number constant"),
    ("ROUND(d, 1, 2)", "round() takes a number and the decimal places to keep, found 3 arguments"),
    ("ROUND()", "round() takes a number and the decimal places to keep, found 0 arguments"),
    ("ABS(i, j)", "abs() takes one number, found 2 arguments"),
    ("ABS(s)", "abs() needs a number, found TEXT"),
    ("SQRT(day)", "sqrt() needs a number, found DATE"),
    ("FLOOR(k > 1)", "floor() needs a number, found BOOL"),
    ("GREATEST()", "greatest() needs at least one argument"),
    ("GREATEST(s, 'a')", "greatest() of TEXT is not supported"),
    ("LEAST(k > 1, k > 2)", "least() of BOOL is not supported"),
    ("GREATEST(i, s)", "greatest() mixes INT and TEXT"),
    ("a - b", "EXTRACT(EPOCH FROM a - b)"),
    ("EXTRACT(MINUTE FROM a - b)", "EXTRACT(EPOCH FROM a - b)"),
    ("EXTRACT(EPOCH FROM day - day)", "extract needs a DATE or TIMESTAMP, found INT"),
])
def test_what_cannot_be_right_says_so(both, e, says):
    with pytest.raises(E) as err:
        both[0].sql(f"SELECT {e} AS v FROM t")
    assert says.lower() in str(err.value).lower()


@pytest.mark.parametrize("e", ["ROUND(x, -1)", "ROUND(x, -19)", "ABS(y)", "ROUND(y, -1)", "SUM(ABS(y))"])
def test_past_int64_is_an_error(both, e):
    """DuckDB wraps ROUND(9223372036854775807, -1) to a negative number; here it is an error, as ABS of the lowest integer is in both."""
    both[0].register("m", pa.table({"x": pa.array([1, 2**63 - 1], pa.int64()), "y": pa.array([1, -(2**63)], pa.int64())}))
    with pytest.raises(E, match="int64"):
        both[0].sql(f"SELECT {e} AS v FROM m")


@pytest.fixture(scope="module")
def pinned():
    if not omxcore.gpu_available():
        pytest.skip("no GPU")
    t = make_table(400_000, 3)
    mx, dk = omxcore.connect(), oracle_connection()
    mx.register("t", t)
    own_table(dk, "t", t)
    mx.pin("t")
    yield mx, dk
    mx.close()


@pytest.mark.parametrize("q", [
    "SELECT g, SUM(ROUND(d, 1)) AS v, SUM(ABS(j)) AS w, MIN(FLOOR(d)) AS x, MAX(CEIL(e)) AS y, SUM(ROUND(i, -2)) AS z FROM t GROUP BY g ORDER BY g",
    "SELECT ROUND(g * 3, -1) AS v, COUNT(*) AS n, SUM(GREATEST(i, j, 0)) AS a, SUM(LEAST(d, 1.5)) AS b FROM t WHERE j BETWEEN -300 AND 300 GROUP BY 1 ORDER BY 1",
    "SELECT g, COUNT(*) AS n FROM t WHERE ABS(i) < 500000 AND ROUND(d) <> 3 AND GREATEST(i, j) > 0 GROUP BY g ORDER BY g",
    "SELECT g, SUM(DATE_DIFF('minute', a, b)) AS v FROM t GROUP BY g ORDER BY g",
    "SELECT g, ROUND(AVG(d), 2) AS v, SQRT(COUNT(*)) AS w FROM t GROUP BY g ORDER BY g",
])
def test_the_gpu_gives_the_same_answer(pinned, q):
    same(pinned, q, types=False, device="cpu")
    same(pinned, q, types=False, device="gpu")
    r = pinned[0].sql(q, device="gpu")
    assert r.device == "gpu" or sys.platform == "darwin", r.notes          # (an Apple GPU leaves some shapes to the CPU, and the notes say so)


@pytest.mark.parametrize("q", [
    "SELECT g, MAX(SQRT(p)) AS v FROM t GROUP BY g ORDER BY g",
    "SELECT g, COUNT(*) AS n FROM t WHERE SQRT(ABS(j)) > 3 GROUP BY g ORDER BY g",
    "SELECT g, MAX(ROUND(h, 1)) AS v, MIN(FLOOR(i)) AS w FROM t GROUP BY g ORDER BY g",
    "SELECT g, MAX(EXTRACT(EPOCH FROM b - a)) AS v FROM t GROUP BY g ORDER BY g",
])
def test_doubles_go_to_the_cpu_and_the_notes_say_why(pinned, q):
    same(pinned, q, types=False, device="gpu")
    r = pinned[0].sql(q, device="gpu")
    assert r.device == "cpu" and "float arithmetic runs on the CPU" in r.notes, r.notes


def test_rounding_huge_totals_away():
    """The review of F-299: 19 or more digits dropped from a total past int64, and from one that still fits."""
    n = 3000
    t = pa.table({"g": pa.array([i % 2 for i in range(n)], pa.int64()), "big": pa.array([(2**62 // 700) * (1 if i % 2 == 0 else -1) for i in range(n)], pa.int64()),
                  "fits": pa.array([(2**62 // 1000) * (1 if i % 2 == 0 else -1) for i in range(n)], pa.int64()),       # its sum is 6.9e18: only the rounding passes int64
                  "x": pa.array([Decimal("99999999999999.5555") * (1 if i % 2 == 0 else -1) for i in range(n)], pa.decimal128(18, 4))})
    mx, dk = omxcore.connect(), oracle_connection()
    mx.register("t", t)
    own_table(dk, "t", t)
    for e in [f"ROUND(SUM({c}), -{k})" for c in ("x", "big", "fits") for k in (1, 14, 15, 16, 17, 18, 19, 20, 21, 30, 38)] + ["FLOOR(SUM(x))", "CEIL(SUM(x))"]:
        q = f"SELECT g, {e} AS v FROM t GROUP BY g ORDER BY g"
        assert mx.sql(q).fetchall() == dk.execute(q).fetchall(), e


def test_rounding_near_the_ends_of_int64():
    """A rounded value that fits int64 is given, however close to the end its argument is (DuckDB wraps around here): Python's integers are the check."""
    M, m = 2**63 - 1, -(2**63)
    xs = [M, M - 1, M - 3, m, m + 1, m + 8, 9 * 10**18, 88 * 10**17, -88 * 10**17, 85 * 10**17, -85 * 10**17, 5 * 10**18 - 1, -(5 * 10**18) + 1, 5, -5, 4, 15, -15, 0, None]
    for places in range(1, 22):
        p = 10**places
        want = [None if x is None else (abs(x) + p // 2) // p * p * (1 if x >= 0 else -1) for x in xs]
        ok = [(x, w) for x, w in zip(xs, want) if w is None or m <= w <= M]
        t = pa.table({"x": pa.array([x for x, _ in ok], pa.int64())})
        assert [r[0] for r in omxcore.sql(f"SELECT ROUND(x, -{places}) AS v FROM t", tables={"t": t}).fetchall()] == [w for _, w in ok], places
        for x, w in zip(xs, want):
            if w is not None and not m <= w <= M:
                with pytest.raises(E, match="int64"):
                    omxcore.sql(f"SELECT ROUND(x, -{places}) AS v FROM t", tables={"t": pa.table({"x": pa.array([x], pa.int64())})})


@pytest.mark.parametrize("e", ["FLOOR({})", "CEIL({})", "ROUND({})", "ROUND({}, 1)", "ROUND({}, 5)", "ROUND({}, -1)", "ABS({})"])
def test_a_typed_null_has_the_results_decimals(both, e):
    same(both, f"SELECT {e.format('CAST(NULL AS DECIMAL(12, 2))')} AS v FROM t WHERE k = 0 UNION ALL SELECT {e.format('d')} AS v FROM t WHERE k = 3")


def test_the_prebuilt_gpu_kernels_too(pinned):
    q = "SELECT k % 5000 AS k, SUM(ROUND(d, 1)) AS v, SUM(ROUND(i, -2)) AS w, MIN(FLOOR(d)) AS x, MAX(GREATEST(i, j)) AS y, SUM(CAST(d AS DECIMAL(12, 1))) AS z FROM t GROUP BY 1 ORDER BY 1"
    same(pinned, q, types=False, device="gpu")
    assert pinned[0].sql(q, device="gpu").device == "gpu" or sys.platform == "darwin"


def test_float_constants_go_to_the_cpu_too(pinned):
    for q in ("SELECT g, COUNT(*) AS n FROM t WHERE GREATEST(1.5e0, 2.5e0) > 2.0e0 GROUP BY g ORDER BY g", "SELECT g, MAX(LEAST(1.5e0, 2.5e0)) AS v FROM t GROUP BY g ORDER BY g"):
        same(pinned, q, types=False, device="gpu")
        r = pinned[0].sql(q, device="gpu")
        assert r.device == "cpu" and "float arithmetic runs on the CPU" in r.notes, r.notes
