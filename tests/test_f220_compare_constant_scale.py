"""F-220: a number of scale s compared (<, <=, >, >=) with a constant of a larger scale t compares with that constant brought to scale s, rounded the way
the operator needs (`x > C` is `x > floor(C)` at scale s, `x >= C` is `x >= ceil(C)`, `x < C` is `x < ceil(C)`, `x <= C` is `x <= floor(C)`): exact, and the
constant then fits 64 bits.

TPC-H Q11 (2026-11-12): HAVING sum(...) > (the scalar subquery's total x 0.0001000000), a DECIMAL of scale 12 past int64, put the whole stage after the
aggregation on the 128-bit path: 35 ms over 304,774 groups at SF10 against 1.4 ms. `=` and `<>` are left alone (an inexact constant there would turn a NULL
into false in a select list).
"""
import duckdb
import pytest

from mx_oracle import check, mx_binary


@pytest.fixture(scope="module")
def mx():
    return mx_binary()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("f220")
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT i % 10 AS g, CAST(((i * 7919) % 100000 - 30000) / 100.0 AS DECIMAL(15,2)) AS price, i % 7 AS q, "
                "CASE WHEN i % 97 = 0 THEN NULL ELSE i % 11 END AS n FROM range(200000) r(i)")
    con.execute("CREATE TABLE e AS SELECT i - 2 AS x, CAST((i - 2) * 1.25 AS DECIMAL(10,2)) AS d, i % 2 AS g FROM range(5) r(i) "
                "UNION ALL SELECT 9223372036854775807, 1.00, 0 UNION ALL SELECT -9223372036854775808, -1.00, 1")
    files = {}
    for name in ("t", "e"):
        files[name] = d / f"{name}.parquet"
        con.execute(f"COPY {name} TO '{files[name]}' (FORMAT parquet)")
    return files, con


SUM = "SELECT g, sum(price * q) AS v FROM t GROUP BY g HAVING sum(price * q) {op} {c} ORDER BY g"


@pytest.mark.parametrize("op", [">", ">=", "<", "<="])
@pytest.mark.parametrize("c", ["1234.567000000000", "-1234.565000000001", "1234.56", "123456789012.345678901234", "0.000000000001"])
def test_having_against_a_finer_constant_stays_in_64_bits(mx, world, op, c):
    files, con = world
    res = check(mx, SUM.format(op=op, c=c), con, files=files, ordered=True, extra=("--device", "cpu"))
    assert not any("128 bits" in n for n in res["notes"]), "\n".join(res["notes"])


@pytest.mark.parametrize("op", [">", ">=", "<", "<="])
def test_the_constant_on_the_left(mx, world, op):
    files, con = world
    q = f"SELECT g, sum(price * q) AS v FROM t GROUP BY g HAVING 1234.567000000000 {op} sum(price * q) ORDER BY g"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert not any("128 bits" in n for n in res["notes"]), "\n".join(res["notes"])


@pytest.mark.parametrize("op", [">", ">=", "<", "<=", "=", "<>"])
def test_a_where_on_a_column_with_nulls(mx, world, op):
    files, con = world
    check(mx, f"SELECT count(*), sum(price) FROM t WHERE n {op} 4.500000000000000", con, files=files, extra=("--device", "cpu"))
    check(mx, f"SELECT g, n {op} 4.5000 AS b FROM t WHERE g < 30 ORDER BY g, b", con, files=files, ordered=True, extra=("--device", "cpu"))


PAST_INT64 = {"9223372036854775807.5", "-9223372036854775808.5"}
EDGE_CONSTANTS = ["9223372036854775807.5", "-9223372036854775808.5", "9223372036854775806.5", "0.001", "-0.001", "1.5", "-1.5", "2.000"]


@pytest.mark.parametrize("op", [">", ">=", "<", "<="])
@pytest.mark.parametrize("c", EDGE_CONSTANTS)
def test_an_int_column_against_a_finer_constant(mx, world, op, c):
    """Review: the rounding at the int64 edges (no wrap: those stay on the old path) and around zero, in WHERE and HAVING, either side."""
    files, con = world
    if c not in PAST_INT64:                              # (those stay on the old path: a WHERE refuses a number past int64 by name, HAVING runs it in 128 bits)
        check(mx, f"SELECT x FROM e WHERE x {op} {c} ORDER BY x", con, files=files, ordered=True, extra=("--device", "cpu"))
        check(mx, f"SELECT x FROM e WHERE {c} {op} x ORDER BY x", con, files=files, ordered=True, extra=("--device", "cpu"))
    check(mx, f"SELECT g, max(x) AS m FROM e GROUP BY g HAVING max(x) {op} {c} ORDER BY g", con, files=files, ordered=True, extra=("--device", "cpu"))


def test_a_wide_constant_the_select_list_also_reads(mx, world):
    """Review: an alias reuses the constant's node; the rewrite must leave it as it was."""
    files, con = world
    check(mx, "SELECT g, 12345678901.123456789 AS c, max(x) > c AS b FROM e GROUP BY g HAVING max(x) > c ORDER BY g", con, files=files, ordered=True,
          extra=("--device", "cpu"))


def test_a_wide_constant_between_two_aggregates(mx, world):
    """Review: BETWEEN compares the same node twice."""
    files, con = world
    check(mx, "SELECT g FROM e GROUP BY g HAVING 12345678901.123456789 BETWEEN min(x) AND max(x) ORDER BY g", con, files=files, ordered=True,
          extra=("--device", "cpu"))
    check(mx, "SELECT g FROM e GROUP BY g HAVING 1.5 BETWEEN min(d) AND max(d) ORDER BY g", con, files=files, ordered=True, extra=("--device", "cpu"))
