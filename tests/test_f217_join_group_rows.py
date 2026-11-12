"""F-217: a GROUP BY over a join sizes its group table by the rows the join is estimated to give, not by the probe table's rows.

TPC-H Q11 (2026-11-12 night run, the worst ratio on both machines): partsupp's 8,000,000 rows join supplier and nation = 'GERMANY', so about 320,000 rows reach
GROUP BY ps_partkey. The planner compared the key's 2,000,000-slot domain with the 8,000,000 probe rows ("no more than 4x the rows") and built a dense
table per worker: 87 ms of kernel against 16 ms with hashed groups. Here the same shape at a test's size: 400,000 fact rows, 4% of them pass the join.
"""
import duckdb
import pytest

from mx_oracle import check, mx_binary


@pytest.fixture(scope="module")
def mx():
    return mx_binary()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("f217")
    con = duckdb.connect()
    con.execute("CREATE TABLE p AS SELECT i % 100000 AS pk, i % 1000 AS sk, (i * 7919) % 1000 AS v FROM range(400000) r(i)")
    con.execute("CREATE TABLE s AS SELECT i AS sk, i % 25 AS nk FROM range(1000) r(i)")
    con.execute("CREATE TABLE n AS SELECT i AS nk, 'n' || i AS name FROM range(25) r(i)")
    files = {}
    for t in ("p", "s", "n"):
        files[t] = d / f"{t}.parquet"
        con.execute(f"COPY {t} TO '{files[t]}' (FORMAT parquet)")
    return files, con


def group_note(res):
    return next(n for n in res["notes"] if n.startswith("group: "))


def test_a_three_table_join_groups_by_the_rows_it_gives(mx, world):
    files, con = world
    q = "SELECT pk, sum(v) AS s FROM p, s, n WHERE p.sk = s.sk AND s.nk = n.nk AND n.name = 'n3' GROUP BY pk ORDER BY pk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert group_note(res).startswith("group: hashed"), "\n".join(res["notes"])


def test_a_selective_probe_filter_groups_by_the_rows_that_pass(mx, world):
    files, con = world
    q = "SELECT pk, sum(v) AS s FROM p JOIN s ON p.sk = s.sk WHERE v < 20 GROUP BY pk ORDER BY pk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert group_note(res).startswith("group: hashed"), "\n".join(res["notes"])


def test_a_join_that_keeps_most_rows_stays_dense(mx, world):
    """Most rows pass: the dense table is still the right one (the rule only changes which row count it reads)."""
    files, con = world
    q = "SELECT pk, sum(v) AS s FROM p JOIN s ON p.sk = s.sk WHERE v < 900 GROUP BY pk ORDER BY pk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert group_note(res).startswith("group: dense"), "\n".join(res["notes"])


def test_a_left_join_over_a_selective_probe_filter(mx, world):
    """Review: a LEFT join keeps every probe row that passes its filter (unique build keys: one each), so the counted probe rows are its rows out."""
    files, con = world
    q = "SELECT pk, sum(v) AS s, count(nk) AS c FROM p LEFT JOIN s ON p.sk = s.sk WHERE v < 20 GROUP BY pk ORDER BY pk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert group_note(res).startswith("group: hashed"), "\n".join(res["notes"])


def test_a_semi_join_over_a_selective_probe_filter(mx, world):
    files, con = world
    q = "SELECT pk, sum(v) AS s FROM p WHERE v < 20 AND sk IN (SELECT sk FROM s WHERE nk < 20) GROUP BY pk ORDER BY pk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert group_note(res).startswith("group: hashed"), "\n".join(res["notes"])


def test_the_note_names_the_rows_it_compared(mx, world):
    files, con = world
    q = "SELECT pk, sum(v) AS s FROM p, s, n WHERE p.sk = s.sk AND s.nk = n.nk AND n.name = 'n3' GROUP BY pk ORDER BY pk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert "of 400,000 probe rows)" in group_note(res), group_note(res)


def test_a_semi_join_on_sparse_build_keys_groups_by_the_rows_it_keeps(mx, world):
    """TPC-H Q17's correlated average (`l_partkey IN` the 2,044 parts of one brand and container, spread over 2,000,000 keys): no filter on the probe side,
    the build side's keys are few for their range, so few probe rows can match. The estimate is the probe rows times keys / range."""
    files, con = world
    q = "SELECT pk, sum(v) AS s FROM p WHERE sk IN (SELECT sk FROM s WHERE nk = 3) GROUP BY pk ORDER BY pk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert group_note(res).startswith("group: hashed"), "\n".join(res["notes"])


def test_an_inner_join_on_sparse_unique_build_keys(mx, world):
    files, con = world
    q = "SELECT pk, sum(v) AS s FROM p JOIN s ON p.sk = s.sk WHERE s.nk = 3 GROUP BY pk ORDER BY pk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert group_note(res).startswith("group: hashed"), "\n".join(res["notes"])


def test_dense_build_keys_change_nothing(mx, world):
    """The build's keys fill their range (sk < 900: 900 keys in 900 values), so the estimate is every probe row and the dense table stays."""
    files, con = world
    q = "SELECT pk, sum(v) AS s FROM p WHERE sk IN (SELECT sk FROM s WHERE sk < 900) GROUP BY pk ORDER BY pk"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert group_note(res).startswith("group: dense"), "\n".join(res["notes"])
