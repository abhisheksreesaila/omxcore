"""F-304: everyday queries that were slow on one core. A top-N reads its first sort key alone for DOUBLE keys and keys with NULLs too; EXTRACT(HOUR ...) and the like
group into an array (their range does not depend on the column's); a day, month or year of a TIMESTAMP is looked up per day; a division by one constant is a
multiplication. Every answer is DuckDB's, and the plan says which way ran."""
import datetime as dt
import math

import duckdb
import pyarrow as pa
import pytest

import omxcore

N = 60_000
FRONT = "top-N front"
DAY = 86_400_000_000_000


def key(rows):
    """Rows as comparable text: NaN equals NaN, -0.0 equals 0.0."""
    def one(v):
        if isinstance(v, float):
            return "nan" if math.isnan(v) else repr(v + 0.0)
        return repr(v.replace(tzinfo=None).isoformat()) if isinstance(v, dt.datetime) else repr(v)
    return [tuple(one(v) for v in r) for r in rows]


@pytest.fixture(scope="module")
def world():
    inf, nan = math.inf, math.nan
    odd = [nan, -nan, inf, -inf, -0.0, 0.0, 5e-324, 1e-310, 2e-310, -5e-324, 1.7e308, -1.7e308]
    f = [((i * 7919) % 5003) / 4 - 600 for i in range(N)]
    for i, v in enumerate(odd * 3):
        f[(i * 1601 + 2100) % N] = v
    lo, hi = -(2**63) + 1, 2**63 - 1
    ts = [((i * 104729 * 7_000_000_007) % (900 * DAY)) + 19_500 * DAY for i in range(N)]
    old = [((i * 1_000_003 * 9_000_000_011) % (40_000 * DAY)) - 30_000 * DAY for i in range(N)]
    old = [v - v % 1000 for v in old]                           # DuckDB rounds what is finer than a microsecond toward zero before 1970
    old[5], old[6], old[7] = -1000, 0, -DAY
    edge = [(lo + i * 997_000 + 10**12) if i % 3 == 0 else (hi - i * 991_000 - 10**12) if i % 3 == 1 else i * DAY for i in range(N)]
    edge = [v - v % 1000 for v in edge]
    big = [((i * 6_700_417 * 2**31 + i) % 2**61) * (-1 if i % 2 else 1) for i in range(N)]
    cols = {
        "id": pa.array(range(N), pa.int64()),
        "f": pa.array(f, pa.float64()),
        "fn": pa.array([None if i % 13 == 0 or i < 20 else v for i, v in enumerate(f)], pa.float64()),
        "f3": pa.array([float(i % 3) for i in range(N)], pa.float64()),
        "r": pa.array([v if abs(v) < 1e30 else 1.5 for v in f], pa.float32()),
        "i": pa.array([(i * 7919) % 50021 for i in range(N)], pa.int64()),
        "i3": pa.array([None if i % 7 == 0 else i % 3 for i in range(N)], pa.int32()),
        "up": pa.array([None if i % 1000 == 3 else i for i in range(N)], pa.int64()),
        "none": pa.array([None] * N, pa.float64()),
        "big": pa.array(big, pa.int64()),
        "ts": pa.array(ts, pa.timestamp("ns")),
        "tn": pa.array([None if i % 11 == 0 else v for i, v in enumerate(ts)], pa.timestamp("ns")),
        "old": pa.array(old, pa.timestamp("ns")),
        "edge": pa.array(edge, pa.timestamp("ns")),
    }
    t = pa.table(cols)
    o = omxcore.connect()
    o.register("t", t)
    d = duckdb.connect()
    d.execute("set timezone='UTC'")
    d.register("tv", t)
    d.execute("create table t as select * from tv")
    return o, d


def ask(world, sql, ordered=True, duck=None):
    o, d = world
    got = [tuple(c[i] for c in cols) for cols in [[c.to_pylist() for c in o.sql(sql, device="cpu").to_arrow().columns]] for i in range(len(cols[0]))]
    want = d.execute(duck or sql).fetchall()
    g, w = key(got), key(want)
    if not ordered:
        g, w = sorted(g), sorted(w)
    assert g == w, sql
    return got


def plan(world, sql):
    return "\n".join(" ".join(map(str, r)) for r in world[0].sql("EXPLAIN ANALYZE " + sql, device="cpu").fetchall())


@pytest.mark.parametrize("way", ["", "desc", "nulls first", "nulls last", "desc nulls first", "desc nulls last"])
@pytest.mark.parametrize("col", ["f", "fn", "f3", "r", "i", "i3", "up", "none", "big", "ts", "tn"])
@pytest.mark.parametrize("limit", [1, 10, 700])
def test_top_n_is_duckdbs(world, col, way, limit):
    if "nulls" not in way:
        way += " nulls last"
    c = f"epoch_ns({col})" if col in ("ts", "tn") else col
    # the row number breaks ties: DuckDB promises no order for them
    ask(world, f"select id, {col} from t order by {col} {way}, id limit {limit}".replace(f", {col} from", f", {col} is null from" if c != col else f", {col} from"))
    ask(world, f"select id from t where i % 5 <> 2 order by {col} {way}, i3 desc nulls first, id limit {limit} offset 3")


@pytest.mark.parametrize("col", ["f", "f3", "i", "i3", "up", "fn"])
def test_ties_go_to_the_earlier_row(world, col):
    """With one sort key a tie is dropped early only when its row comes later: the answer is the stable sort's."""
    ask(world, f"select id from t order by {col} desc nulls last limit 25", duck=f"select id from t order by {col} desc nulls last, id limit 25")
    ask(world, f"select id from t order by {col} nulls first limit 25", duck=f"select id from t order by {col} nulls first, id limit 25")


@pytest.mark.parametrize("col", ["f", "fn", "r", "i", "i3", "ts", "tn"])
def test_top_n_reads_its_key_alone(world, col):
    assert FRONT in plan(world, f"select id from t where i > 5 order by {col} desc nulls last limit 10")


@pytest.fixture(scope="module")
def long():
    """Rows enough for the look at both ends (64 Ki), in time order but for a few, with the odd values where that look falls and where it does not."""
    n = 200_000
    nan = math.nan
    up = [i * 10**9 + 1_700_000_000 * 10**9 for i in range(n)]
    up[777], up[100_000] = up[-1] + 5, up[-1] + 7
    f = [float(i % 90_001) for i in range(n)]
    f[5], f[n - 9], f[90_000], f[n - 3], f[60_000] = nan, nan, math.inf, -math.inf, -math.inf
    t = pa.table({
        "id": pa.array(range(n), pa.int64()), "up": pa.array(up, pa.timestamp("ns")), "down": pa.array([-v for v in range(n)], pa.int32()),
        "f": pa.array(f, pa.float64()), "fn": pa.array([None if i % 5 == 0 else v for i, v in enumerate(f)], pa.float64()),
        "ends": pa.array([None if i < 2000 or i > n - 2000 else i % 977 for i in range(n)], pa.int64()),       # nothing to see at either end
        "few": pa.array([i if i in (3, 4, n - 2) else None for i in range(n)], pa.int64()),
    })
    o, d = omxcore.connect(), duckdb.connect()
    o.register("t", t)
    d.register("tv", t)
    d.execute("create table t as select * from tv")
    return o, d


@pytest.mark.parametrize("col", ["up", "down", "f", "fn", "ends", "few"])
@pytest.mark.parametrize("way", ["asc nulls last", "desc nulls last", "asc nulls first", "desc nulls first"])
@pytest.mark.parametrize("limit", [1, 10, 512, 513, 3000])
def test_top_n_of_a_long_table(long, col, way, limit):
    ask(long, f"select id from t order by {col} {way}, id desc limit {limit}")
    ask(long, f"select id from t order by {col} {way} limit {limit}", duck=f"select id from t order by {col} {way}, id limit {limit}")
    ask(long, f"select id from t where id % 3 = 1 order by {col} {way}, id limit {limit}")


@pytest.mark.parametrize("limit", [1, 40])
def test_top_n_of_an_expression(world, limit):
    ask(world, f"select id, f / 3 as x from t order by x desc, id limit {limit}")
    ask(world, f"select id, i * 2 - 7 as x from t where f3 > 0 order by x, id limit {limit}")
    ask(world, f"select id, case when i % 3 = 0 then null else i end as x from t order by x desc nulls last, id limit {limit}")


BOUNDED = ["hour", "minute", "second", "month", "day", "dow", "isodow", "doy", "quarter", "week"]


@pytest.mark.parametrize("col", ["ts", "tn", "old", "edge"])
@pytest.mark.parametrize("part", BOUNDED + ["year", "isoyear", "decade", "century"])
def test_parts_of_a_time(world, part, col):
    # DuckDB reads nanoseconds through microseconds: the same part
    ask(world, f"select extract({part} from {col}) as k, count(*) as n, sum(i) as s from t group by k order by k nulls last",
        duck=f"select extract({part} from {col}::timestamp) as k, count(*) as n, sum(i) as s from t group by k order by k nulls last")
    ask(world, f"select count(*) as n from t where extract({part} from {col}) = 3", duck=f"select count(*) as n from t where extract({part} from {col}::timestamp) = 3")


@pytest.mark.parametrize("part", BOUNDED)
def test_a_bounded_part_needs_no_hash_table(world, part):
    for col in ("ts", "tn", "edge"):
        text = plan(world, f"select extract({part} from {col}) as k, count(*) as n from t group by k")
        assert "group: dense" in text and "hashed" not in text, text


def test_two_parts_are_one_array(world):
    q = "select extract(dow from tn) as d, extract(hour from tn) as h, count(*) as n, avg(f3) as a from t group by d, h order by d nulls last, h nulls last"
    ask(world, q, duck=q.replace("from tn", "from tn::timestamp"))
    assert "hashed" not in plan(world, q)


@pytest.mark.parametrize("col", ["ts", "tn", "old"])
@pytest.mark.parametrize("part", ["day", "week", "month", "quarter", "year", "hour"])
def test_date_trunc_of_a_time(world, part, col):
    ask(world, f"select date_trunc('{part}', {col}) as k, count(*) as n from t group by k order by k nulls last",
        duck=f"select date_trunc('{part}', {col}::timestamp) as k, count(*) as n from t group by k order by k nulls last")


@pytest.mark.parametrize("col", ["ts", "tn", "old", "edge"])
def test_cast_to_a_date(world, col):
    ask(world, f"select cast({col} as date) as k, count(*) as n from t group by k order by k nulls last limit 500")
    ask(world, f"select extract(month from cast({col} as date)) as k, count(*) as n from t group by k order by k nulls last")


def test_a_changed_file_range_is_checked(world, tmp_path):
    """A Parquet file's own statistics answer the same, streamed."""
    import pyarrow.parquet as pq
    o, d = world
    p = tmp_path / "t.parquet"
    pq.write_table(o.sql("select id, i, ts, tn, fn from t").to_arrow(), p, row_group_size=7000)
    for part in ("month", "hour", "year"):
        ask(world, f"select extract({part} from tn) as k, count(*) as n from '{p}' group by k order by k nulls last",
            duck=f"select extract({part} from tn::timestamp) as k, count(*) as n from t group by k order by k nulls last")
    ask(world, f"select id, fn from '{p}' order by fn desc nulls last, id limit 20", duck="select id, fn from t order by fn desc nulls last, id limit 20")


@pytest.mark.parametrize("d", [1, 2, 3, 7, 10, 64, 1000, 86_399, 3_600_000_000_000, 86_400_000_000_000, 2**31, 2**32 + 1, 2**62 - 1, 2**62, 2**62 + 1, 2**63 - 1, -1, -3, -1000])
def test_dividing_by_a_constant(world, d):
    ask(world, f"select id, big // {d} as q, big % {d} as m from t order by id")
    ask(world, f"select big % {d} as m, count(*) as n from t group by m", ordered=False)


def test_dividing_by_a_column(world):
    ask(world, "select id, big // (i % 5) as q, big % (i % 5) as m from t order by id")
    ask(world, "select id, big // (id - id + 7) as q from t order by id")


@pytest.mark.parametrize("col", ["ts", "tn", "old", "edge"])
def test_epoch_of_a_time(world, col):
    """F-314: the seconds since 1970 of any timestamp (past 2^53 nanoseconds, April 1970, it was an error)."""
    ask(world, f"select id, extract(epoch from {col}) as s from t order by id")
    ask(world, f"select extract(epoch from date_trunc('month', {col})) as s, count(*) as n from t where extract(epoch from {col}) > 0 group by s order by s limit 50")


@pytest.mark.parametrize("v", ["2024-05-01 09:05:07.123456", "2024-05-01 09:05:07.000001", "1960-02-29 23:59:59.5", "1969-12-31 23:59:59.999999", "2200-01-01 00:00:00.7"])
def test_epoch_of_a_constant(world, v):
    ask(world, f"select extract(epoch from timestamp '{v}') as s")


@pytest.mark.skipif(not omxcore.gpu_available(), reason="no GPU")
@pytest.mark.parametrize("col", ["ts", "tn", "old", "edge"])
def test_the_gpu_answers_the_same(world, col):
    o, _ = world
    for part in BOUNDED + ["year"]:
        for q in (f"select extract({part} from {col}) as k, count(*) as n, sum(i) as s, min(i3) as m from t group by k order by k nulls last",
                  f"select count(*) as n, sum(i) as s from t where extract({part} from {col}) = 3"):
            assert o.sql(q, device="gpu").fetchall() == o.sql(q, device="cpu").fetchall(), q
    q = f"select cast({col} as date) as k, count(*) as n from t group by k order by k nulls last"
    assert o.sql(q, device="gpu").fetchall() == o.sql(q, device="cpu").fetchall()
