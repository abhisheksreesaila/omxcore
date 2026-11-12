"""F-218: the outer table a correlated subquery reads over several tables carries only the columns read after the outer filters ran.

TPC-H Q21 (2026-11-12 night run, the largest gap of the subquery queries): the outer tables (supplier, lineitem, orders, nation) were written as one table of
11 columns, among them `o_orderstatus`, `o_orderkey`, `s_nationkey` and `n_name`, which only the outer WHERE reads. Carrying an orders column turned the star's
orders dimension (7.3M rows) from a presence bitmap into a gathered table: the step took 812 ms at SF10, where the 3 columns the subqueries and the select list
read (s_name, l_orderkey, l_suppkey) take about 200 ms.
"""
import re

import duckdb
import pytest

from mx_oracle import check, mx_binary


@pytest.fixture(scope="module")
def mx():
    return mx_binary()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("f218")
    con = duckdb.connect()
    con.execute("CREATE TABLE nation AS SELECT i AS n_nationkey, 'n' || i AS n_name FROM range(5) r(i)")
    con.execute("CREATE TABLE supplier AS SELECT i AS s_suppkey, 'supp' || i AS s_name, i % 5 AS s_nationkey FROM range(40) r(i)")
    con.execute("CREATE TABLE orders AS SELECT i AS o_orderkey, CASE WHEN i % 3 = 0 THEN 'F' ELSE 'O' END AS o_orderstatus FROM range(500) r(i)")
    con.execute("CREATE TABLE lineitem AS SELECT i // 4 AS l_orderkey, (i * 7) % 40 AS l_suppkey, i % 11 AS l_commitdate, (i * 5) % 13 AS l_receiptdate "
                "FROM range(2000) r(i)")
    files = {}
    for t in ("nation", "supplier", "orders", "lineitem"):
        files[t] = d / f"{t}.parquet"
        con.execute(f"COPY {t} TO '{files[t]}' (FORMAT parquet)")
    return files, con


Q21 = """SELECT s_name, count(*) AS numwait FROM supplier, lineitem l1, orders, nation
WHERE s_suppkey = l1.l_suppkey AND o_orderkey = l1.l_orderkey AND o_orderstatus = 'F' AND l1.l_receiptdate > l1.l_commitdate
  AND EXISTS (SELECT * FROM lineitem l2 WHERE l2.l_orderkey = l1.l_orderkey AND l2.l_suppkey <> l1.l_suppkey)
  AND NOT EXISTS (SELECT * FROM lineitem l3 WHERE l3.l_orderkey = l1.l_orderkey AND l3.l_suppkey <> l1.l_suppkey AND l3.l_receiptdate > l3.l_commitdate)
  AND s_nationkey = n_nationkey AND n_name = 'n2'
GROUP BY s_name ORDER BY numwait DESC, s_name"""


def outer_columns(res):
    note = next(n for n in res["notes"] if n.startswith("step: outer tables read by a subquery"))
    return int(re.search(r"(\d+) columns", note).group(1)), note


def test_q21_shape_carries_only_what_the_subqueries_and_select_read(mx, world):
    files, con = world
    res = check(mx, Q21, con, files=files, ordered=True)
    n, note = outer_columns(res)
    assert n == 3, note                                  # s_name, l1.l_orderkey, l1.l_suppkey


def test_a_filtered_column_the_select_list_reads_is_kept(mx, world):
    files, con = world
    q = Q21.replace("SELECT s_name, count(*)", "SELECT s_name, o_orderstatus, count(*)").replace("GROUP BY s_name", "GROUP BY s_name, o_orderstatus")
    res = check(mx, q, con, files=files, ordered=True)
    n, note = outer_columns(res)
    assert n == 4, note


def test_a_filtered_column_a_subquery_reads_is_kept(mx, world):
    files, con = world
    q = Q21.replace("l2.l_suppkey <> l1.l_suppkey)", "l2.l_suppkey <> l1.l_suppkey AND l2.l_commitdate = l1.l_receiptdate)")
    res = check(mx, q, con, files=files, ordered=True)
    n, note = outer_columns(res)
    assert n == 4, note                                  # l1.l_receiptdate too: the outer filter reads it, and so does the EXISTS


def test_no_outer_filter_reads_a_column(mx, world):
    """Only join conditions in the outer WHERE: the join keys are dropped too, the rows are the same."""
    files, con = world
    q = """SELECT s_name, count(*) AS c FROM supplier, lineitem l1 WHERE s_suppkey = l1.l_suppkey
           AND EXISTS (SELECT * FROM lineitem l2 WHERE l2.l_orderkey = l1.l_orderkey AND l2.l_suppkey <> l1.l_suppkey)
           GROUP BY s_name ORDER BY s_name"""
    res = check(mx, q, con, files=files, ordered=True)
    n, note = outer_columns(res)
    assert n == 3, note                                  # s_name, l1.l_orderkey, l1.l_suppkey (the subquery reads the suppkey)


def test_a_function_or_cast_in_an_outer_filter_skips_only_its_own_nodes(mx, world):
    """Review of F-218: the consumed filters' nodes are found by the parser's own child slots. A call's `a` (0 or 1 for `(*)`) and a CAST's precision and
    scale are numbers, not expressions: walking them as children skipped expression 0 (the qualified first select item) and a subquery's outer reference."""
    files, con = world
    q = """SELECT s.s_name, n.n_name FROM supplier s, nation n WHERE s.s_nationkey = n.n_nationkey AND length(s.s_name) > 5
           AND CAST(s.s_suppkey AS DECIMAL(15,2)) > 3
           AND EXISTS (SELECT * FROM lineitem l WHERE l.l_suppkey = s.s_suppkey AND l.l_orderkey > 400) ORDER BY s.s_name"""
    res = check(mx, q, con, files=files, ordered=True)
    n, note = outer_columns(res)
    assert n == 3, note                                  # s_name, n_name, s_suppkey (the EXISTS reads it)
