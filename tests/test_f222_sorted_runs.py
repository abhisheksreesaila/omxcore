"""F-222: a GROUP BY on a key the rows are already ordered by groups them run by run, with no hash table.

TPC-H Q18's IN (2026-11-12): `SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300`, 60M rows into 15M groups, 455 ms in the
hashed kernel at SF10 (IPC 0.5: waiting on memory). lineitem is stored in l_orderkey order, as most id- and time-ordered data is. The planner knows a column
is in order from the same pass that finds its range; the kernel checks the order as it goes and the hashed kernel answers when it is broken, so an answer
never depends on the fact. `--group runs` forces the mode (the kernel's check then decides).
"""
import duckdb
import pytest

from mx_oracle import check, mx_binary


@pytest.fixture(scope="module")
def mx():
    return mx_binary()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("f222")
    con = duckdb.connect()
    # sorted keys: ~4 rows a key (Q18's shape), long runs that cross the kernel's 65,536-row morsels, a sorted DATE, a sorted DECIMAL, a shuffled copy,
    # one row out of order deep inside, and a sorted key with NULLs
    # (keys spread wide, as Q18's l_orderkey is: a narrow range would be grouped densely, which beats both)
    con.execute("CREATE TABLE s AS SELECT (i // 4) * 1009 AS k, (i // 150000) * 1000000007 AS big, "
                "CAST((i // 7) * 1013 AS DECIMAL(18,2)) AS dk, (i * 7919) % 50 AS q, CAST((i * 31) % 997 AS DECIMAL(10,2)) AS price FROM range(1000000) r(i)")
    con.execute("CREATE TABLE u AS SELECT * FROM s ORDER BY hash(k, q)")
    con.execute("CREATE TABLE b AS SELECT CASE WHEN i = 600000 THEN 5 ELSE (i // 4) * 1009 END AS k, (i * 7919) % 50 AS q FROM range(1000000) r(i)")
    # review: a key out of order exactly at a morsel's first row (the check between morsels), and negative keys
    con.execute("CREATE TABLE y AS SELECT CASE WHEN i = 65536 THEN 3 ELSE i * 10 END AS k, (i * 7919) % 50 AS q FROM range(300000) r(i)")
    con.execute("CREATE TABLE ng AS SELECT ((i // 3) - 200000) * 1009 AS k, (i * 7919) % 50 AS q FROM range(600000) r(i)")
    con.execute("CREATE TABLE nl AS SELECT CASE WHEN i < 1000 THEN NULL ELSE (i // 4) * 1009 END AS k, (i * 7919) % 50 AS q FROM range(300000) r(i)")
    files = {}
    for t in ("s", "u", "b", "y", "ng", "nl"):
        files[t] = d / f"{t}.parquet"
        con.execute(f"COPY {t} TO '{files[t]}' (FORMAT parquet)")
    return files, con


def group_note(res):
    return next(n for n in res["notes"] if n.startswith("group: "))


RUNS = "rows in key order"


@pytest.mark.parametrize("q", [
    "SELECT k FROM s GROUP BY k HAVING sum(q) > 150 ORDER BY k",
    "SELECT k, count(*) AS c, sum(q) AS t, min(q) AS lo, max(q) AS hi, avg(price) AS ap FROM s GROUP BY k ORDER BY k",
    "SELECT big, count(*) AS c, sum(q) AS t, max(price) AS mp FROM s GROUP BY big ORDER BY big",
    "SELECT dk, count(*) AS c, sum(price) AS t FROM s GROUP BY dk ORDER BY dk",
    "SELECT k, sum(q) AS t FROM s WHERE q > 40 GROUP BY k ORDER BY k",
    "SELECT k, sum(q) AS t FROM s WHERE q > 1000 GROUP BY k ORDER BY k",
])
def test_ordered_keys_group_by_runs(mx, world, q):
    files, con = world
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert RUNS in group_note(res), "\n".join(res["notes"])


def test_shuffled_keys_take_the_hashed_kernel(mx, world):
    files, con = world
    res = check(mx, "SELECT k, sum(q) AS t FROM u GROUP BY k ORDER BY k", con, files=files, ordered=True, extra=("--device", "cpu"))
    assert RUNS not in group_note(res), "\n".join(res["notes"])


def test_one_row_out_of_order_is_not_called_ordered(mx, world):
    files, con = world
    res = check(mx, "SELECT k, sum(q) AS t FROM b GROUP BY k ORDER BY k", con, files=files, ordered=True, extra=("--device", "cpu"))
    assert RUNS not in group_note(res), "\n".join(res["notes"])


@pytest.mark.parametrize("t", ["u", "b", "y"])
def test_forced_runs_over_unordered_rows_fall_back_with_the_same_answer(mx, world, t):
    """The kernel finds the order broken (inside a morsel: u, b; between two morsels: y) and the hashed kernel answers."""
    files, con = world
    res = check(mx, f"SELECT k, sum(q) AS t, count(*) AS c FROM {t} GROUP BY k ORDER BY k", con, files=files, ordered=True,
                extra=("--device", "cpu", "--group", "runs"))
    assert any("not in key order" in n for n in res["notes"]), "\n".join(res["notes"])


def test_a_nullable_key_is_not_grouped_by_runs(mx, world):
    files, con = world
    res = check(mx, "SELECT k, sum(q) AS t FROM nl GROUP BY k ORDER BY k NULLS FIRST", con, files=files, ordered=True, extra=("--device", "cpu"))
    assert RUNS not in group_note(res), "\n".join(res["notes"])


@pytest.mark.parametrize("threads", ["1", "3", "16"])
def test_any_thread_count(mx, world, threads):
    files, con = world
    res = check(mx, "SELECT big, count(*) AS c, sum(q) AS t FROM s WHERE k % 3 = 1 GROUP BY big ORDER BY big",
                con, files=files, ordered=True, extra=("--device", "cpu", "--threads", threads))
    check(mx, "SELECT k, sum(q) AS t FROM s GROUP BY k HAVING sum(q) > 150 ORDER BY k", con, files=files, ordered=True,
          extra=("--device", "cpu", "--threads", threads))


@pytest.mark.parametrize("q", [
    "SELECT k, count(*) AS c FROM s GROUP BY k ORDER BY k",
    "SELECT k, sum(q) AS t FROM ng GROUP BY k ORDER BY k",
    "SELECT k, sum(q) AS t FROM s GROUP BY k ORDER BY t DESC, k LIMIT 7",
    "SELECT k, count(*) AS c FROM s GROUP BY k HAVING count(*) > 3 ORDER BY k LIMIT 5",
    "SELECT big % 1 AS z, count(*) AS c FROM s GROUP BY big % 1 ORDER BY z",
])
def test_review_shapes(mx, world, q):
    """Review: no aggregate value (count only), negative keys, ORDER BY an aggregate LIMIT and HAVING with LIMIT on the slots, forced and automatic."""
    files, con = world
    check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu", "--group", "runs"))


def test_one_key_through_every_morsel(mx, world):
    files, con = world
    res = check(mx, "SELECT k % 1 AS z, count(*) AS c, sum(q) AS t FROM s GROUP BY k % 1 ORDER BY z", con, files=files, ordered=True,
                extra=("--device", "cpu", "--group", "runs"))
    assert not any("not in key order" in n for n in res["notes"]), "\n".join(res["notes"])


def test_forced_runs_over_row_groups(mx, world):
    """A Parquet file read in row groups: each group is a chunk of its own, merged by key as hashed chunks are."""
    files, con = world
    check(mx, "SELECT k, sum(q) AS t FROM s GROUP BY k ORDER BY k", con, files=files, ordered=True,
          extra=("--device", "cpu", "--group", "runs", "--stream", "always"))
