"""F-255: a row query's selected rows are copied out on every thread (the compaction of the kernel's blocks and the gather of the plain columns), not on
one. The answer must not depend on the thread count: the same rows in the same order at 1 thread and at many, and equal to DuckDB. The table is big enough
that the copy splits into many parts, with every kind the gather and the compaction meet: NULLs, NaN (one NaN), decimals, TEXT, dates, computed values,
and filters that keep nothing, a few rows, half, and everything."""
import math
import random
from datetime import date, timedelta
from decimal import Decimal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import oracle_connection
from mx_oracle import check, mx_binary, run_mx

ROWS = 300_000
GROUP = 70_000


@pytest.fixture(scope="module")
def mx():
    return mx_binary()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    rnd = random.Random(255)
    ids = list(range(ROWS))
    a = [rnd.randrange(0, 1000) if rnd.random() > 0.03 else None for _ in ids]
    f = [(math.nan if rnd.random() < 0.01 else rnd.random() * 100) if rnd.random() > 0.03 else None for _ in ids]
    d = [Decimal(rnd.randrange(0, 10**6)).scaleb(-2) if rnd.random() > 0.03 else None for _ in ids]
    s = ["w%05d" % rnd.randrange(0, 20000) if rnd.random() > 0.03 else None for _ in ids]
    dt = [date(1992, 1, 1) + timedelta(days=rnd.randrange(0, 2500)) for _ in ids]
    # NULLs only in the first row group (a column that has flags, then a chunk without a validity bitmap) and only in the last
    # (no flags yet, then a chunk with them): the appends onto rows already collected, streamed one row group at a time
    early = [i if i >= GROUP or i % 7 else None for i in ids]
    late = [i if i < ROWS - GROUP or i % 7 else None for i in ids]
    t = pa.table({"id": pa.array(ids, pa.int64()), "a": pa.array(a, pa.int64()), "f": pa.array(f, pa.float64()),
                  "d": pa.array(d, pa.decimal128(12, 2)), "s": pa.array(s, pa.string()), "dt": pa.array(dt, pa.date32()),
                  "early": pa.array(early, pa.int64()), "late": pa.array(late, pa.int64())})
    path = tmp_path_factory.mktemp("f255") / "t.parquet"
    pq.write_table(t, path, row_group_size=GROUP)              # several row groups, each over one copy part (65,536 rows)
    con = oracle_connection()
    con.execute(f"create table t as select * from read_parquet('{path}')")
    return {"files": {"t": str(path)}, "con": con}


QUERIES = [
    "select id, a, f, d, s, dt from t where a < 500",                         # about half, every kind gathered
    "select id, a, f, d, s, dt from t",                                       # everything
    "select id, s from t where a = 7",                                        # a few rows
    "select id, a from t where a > 100000",                                   # nothing
    "select id, a * 2 + 1, f + 1, d * 3 from t where dt < date '1995-03-15'",  # computed values (the compaction) next to gathered ones
    "select id, f from t where f > 50 or f is null",                          # NULLs kept by the filter
    "select s, dt, id from t where s like 'w1%'",                              # TEXT first
    "select id, id * 2 + 1, early, late from t",                              # a computed column without NULLs; NULLs in one row group only
    "select id, early + 1, late * 2 from t where id % 3 = 0",                 # computed columns whose NULLs come from one row group
]
MODES = [(), ("--stream", "always")]                                          # the table whole (one chunk), and one row group per chunk


@pytest.mark.parametrize("sql", QUERIES)
@pytest.mark.parametrize("mode", MODES)
def test_rows_equal_duckdb_on_every_thread_count(mx, world, sql, mode):
    for th in ("1", "24"):
        check(mx, sql + " order by id", world["con"], world["files"], ordered=True, extra=("--threads", th, *mode))


@pytest.mark.parametrize("sql", QUERIES)
@pytest.mark.parametrize("mode", MODES)
def test_row_order_does_not_depend_on_threads(mx, world, sql, mode):
    one = run_mx(mx, ["sql", "--max-rows", "0", "--threads", "1", *mode, sql], world["files"])
    many = run_mx(mx, ["sql", "--max-rows", "0", "--threads", "24", *mode, sql], world["files"])
    assert one["rows"] == many["rows"] if "rows" in one else one == many
