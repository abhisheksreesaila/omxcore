"""F-219: an inner join's output rows have equal keys on both sides, so a read of the build side's key column reads the probe side's key instead, and a
build side that is then read for nothing else is a bitmap of its keys (no hash table, no gathered column).

TPC-H Q17 (2026-11-12): its correlated subquery reads `p_partkey`, so the outer join of lineitem and part carried part's key: part's 2,044 filtered rows
became a hash table with a gathered column, 147 ms over lineitem's 60M rows at SF10, where reading `l_partkey` keeps the presence bitmap: 63 ms.
Only integer-like keys of one kind and scale: TEXT codes belong to each table's dictionary, FLOAT has -0.0 and NaN. A LEFT join keeps its NULLs.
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
    d = tmp_path_factory.mktemp("f219")
    con = duckdb.connect()
    con.execute("CREATE TABLE p AS SELECT i % 1000 AS sk, (i * 7919) % 1000 AS v, CAST((i % 1000) AS DECIMAL(9,2)) AS dk, 'k' || (i % 1000) AS tk FROM range(200000) r(i)")
    con.execute("CREATE TABLE s AS SELECT i AS sk, i % 25 AS nk, CAST(i AS DECIMAL(9,2)) AS dk, 'k' || i AS tk FROM range(1000) r(i)")
    con.execute("CREATE TABLE w AS SELECT (i * 37) % 1000000 AS sk, i % 100 AS v FROM range(400000) r(i)")
    files = {}
    for t in ("p", "s", "w"):
        files[t] = d / f"{t}.parquet"
        con.execute(f"COPY {t} TO '{files[t]}' (FORMAT parquet)")
    return files, con


def build_note(res):
    return next(n for n in res["notes"] if n.startswith("join build side"))


def test_the_build_key_is_read_from_the_probe_side(mx, world):
    files, con = world
    q = "SELECT s.sk, sum(p.v) AS t FROM p JOIN s ON p.sk = s.sk WHERE s.nk = 3 GROUP BY s.sk ORDER BY s.sk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert "presence bitmap" in build_note(res), "\n".join(res["notes"])


def test_a_decimal_key_of_one_scale(mx, world):
    files, con = world
    q = "SELECT s.dk, count(*) AS c FROM p JOIN s ON p.dk = s.dk WHERE s.nk = 3 GROUP BY s.dk ORDER BY s.dk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert "presence bitmap" in build_note(res), "\n".join(res["notes"])


def test_a_text_key_still_reads_its_own_side(mx, world):
    """TEXT keys keep their own dictionary: the answer is DuckDB's either way, and the build side still gathers its key."""
    files, con = world
    q = "SELECT s.tk, count(*) AS c FROM p JOIN s ON p.tk = s.tk WHERE s.nk = 3 GROUP BY s.tk ORDER BY s.tk"
    check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))


def test_a_left_join_keeps_the_nulls_of_the_build_key(mx, world):
    files, con = world
    q = "SELECT p.sk, s.sk AS ssk, count(*) AS c FROM p LEFT JOIN s ON p.sk = s.sk AND s.nk = 3 GROUP BY p.sk, s.sk ORDER BY p.sk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert any(r[1] is None for r in res["rows"]), "the unmatched rows lost their NULL build key"


def test_rows_out_select_the_build_key(mx, world):
    files, con = world
    q = "SELECT p.v, s.sk FROM p JOIN s ON p.sk = s.sk WHERE s.nk = 3 AND p.v < 5 ORDER BY p.v, s.sk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert "presence bitmap" in build_note(res), "\n".join(res["notes"])


def test_a_group_on_the_build_key_keeps_the_build_sides_range(mx, world):
    """Review of F-219: the build key read from the probe side must not take the probe column's range (here 0 .. 999,999) for the group table: on an inner
    join every row's key is one of the build side's (40 keys in 3 .. 978), so the dense domain is at most the build's range."""
    files, con = world
    q = "SELECT s.sk, sum(w.v) AS t FROM w JOIN s ON w.sk = s.sk WHERE s.nk = 3 GROUP BY s.sk ORDER BY s.sk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    note = next(n for n in res["notes"] if n.startswith("group: "))
    m = re.search(r"([\d,]+) slots", note)
    assert m and int(m.group(1).replace(",", "")) <= 1000, note
