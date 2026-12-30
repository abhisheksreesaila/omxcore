"""F-305: a date with a time in a CSV file keeps its time, whichever way the file is read. DuckDB is the oracle."""
from __future__ import annotations

import datetime as dt

import duckdb
import pyarrow as pa
import pytest

import omxcore

FORMS = {
    "space": "2026-05-01 09:05:07", "T": "2026-05-01T09:05:07", "minutes": "2026-05-01 09:05", "fraction": "2026-05-01 09:05:07.123456",
    "before_1970": "1960-02-29 23:59:59.5", "Z": "2026-05-01T09:05:07Z", "zone": "2026-05-01 23:05:07+02:00", "short_zone": "2026-05-01 23:05:07-0530",
}
ASK = ("SELECT id, t, EXTRACT(YEAR FROM t) AS y, EXTRACT(DAY FROM t) AS d, EXTRACT(HOUR FROM t) AS h, EXTRACT(MINUTE FROM t) AS m, "
       "EXTRACT(EPOCH FROM u - t) AS s FROM {src} ORDER BY id")


@pytest.fixture(scope="module")
def duck():
    con = duckdb.connect()
    con.sql("SET TimeZone = 'UTC'")
    return con


def rows_of(result):
    """DuckDB's rows by way of Arrow (its own `fetchall` needs pytz for a time with a zone)."""
    table = result.to_arrow_table()
    return list(zip(*(c.to_pylist() for c in table.columns)))


def plain(rows):
    """An aware time as its UTC wall clock, a number as a float: the two engines hand these over as different Python types."""
    def one(v):
        if isinstance(v, dt.datetime):
            return v.astimezone(dt.timezone.utc).replace(tzinfo=None) if v.tzinfo else v
        return v if v is None or isinstance(v, (str, dt.date)) else float(v)
    return [tuple(one(v) for v in r) for r in rows]


def ways(path):
    """Every way into a CSV: (name, connection, what to put after FROM)."""
    con = omxcore.connect()
    yield "from", con, f"'{path}'"
    con.register("f", str(path))
    yield "register", con, "f"


@pytest.mark.parametrize("form", FORMS)
def test_every_form_equals_duckdb(form, tmp_path, duck):
    path = tmp_path / "f.csv"
    path.write_text(f"id,t,u\n1,{FORMS[form]},{FORMS[form]}\n2,,{FORMS[form]}\n3,{FORMS[form].replace('09:', '00:').replace('-05-', '-12-').replace('02-29 23', '03-01 04')},{FORMS[form]}\n")
    want = plain(rows_of(duck.sql(ASK.format(src=f"'{path}'"))))
    assert any(r[4] for r in want) and want[2][6] != 0
    for name, con, src in ways(path):
        assert plain(con.sql(ASK.format(src=src)).fetchall()) == want, name
        kind = pa.table(con.sql(f"SELECT t FROM {src}")).schema.field("t").type
        assert kind == pa.timestamp("ns", "UTC" if form in ("Z", "zone", "short_zone") else None), (name, kind)


def test_types_a_program_sees(tmp_path):
    path = tmp_path / "f.csv"
    path.write_text("day,naive,utc,mixed\n2026-05-01,2026-05-01 09:05:00,2026-05-01T09:05:00Z,2026-05-01\n2026-05-02,2026-05-02 00:00:00,2026-05-01T09:05:00Z,2026-05-01 10:00:00\n")
    got = pa.table(omxcore.sql(f"SELECT * FROM '{path}'")).schema
    assert [got.field(n).type for n in ("day", "naive", "mixed")] == [pa.date32(), pa.timestamp("ns"), pa.timestamp("ns")]
    assert got.field("utc").type == pa.timestamp("ns", "UTC")


@pytest.mark.parametrize("late,kind", [(" 17:45:00", "TIMESTAMP"), ("T17:45:00-02:00", "TIMESTAMPTZ")])
def test_a_time_after_the_first_100_000_rows(tmp_path, duck, late, kind):
    """The kinds come from the first rows; a time after them turns the whole column into timestamps."""
    path = tmp_path / "late.csv"
    n = 100_500
    with open(path, "w") as f:
        f.write("id,t\n")
        for i in range(n):
            f.write(f"{i},{dt.date(2020, 1, 1) + dt.timedelta(days=i % 900)}{late if i == n - 3 else ''}\n")
    duck.sql(f"CREATE OR REPLACE TABLE late AS SELECT * FROM read_csv('{path}', header = true, columns = {{'id': 'BIGINT', 't': '{kind}'}})")
    ask = "SELECT EXTRACT(HOUR FROM t) AS h, COUNT(*) AS n, MIN(t) AS lo, MAX(t) AS hi FROM {} GROUP BY 1 ORDER BY 1"
    want = plain(rows_of(duck.sql(ask.format("late"))))
    assert [r[0] for r in want] == [0.0, 17.0 if kind == "TIMESTAMP" else 19.0]
    for name, con, src in ways(path):
        assert plain(con.sql(ask.format(src)).fetchall()) == want, name


def test_filters_groups_and_joins_on_a_csv_time(tmp_path, duck):
    path = tmp_path / "f.csv"
    base = dt.datetime(2026, 5, 1)
    with open(path, "w") as f:
        f.write("id,t\n")
        for i in range(5000):
            f.write(f"{i},{base + dt.timedelta(minutes=37 * (i % 700))}\n")
    for ask in ("SELECT COUNT(*) FROM {0} WHERE t >= TIMESTAMP '2026-05-05 12:00:00' AND t < TIMESTAMP '2026-05-06 06:30:00'",
                "SELECT DATE_TRUNC('hour', t) AS h, COUNT(*) AS n FROM {0} GROUP BY 1 ORDER BY 1",
                "SELECT t, COUNT(*) AS n FROM {0} GROUP BY t ORDER BY t",
                "SELECT COUNT(*) FROM {0} a JOIN {0} b ON a.t = b.t WHERE a.id < 50",
                "SELECT CAST(t AS DATE) AS d, MIN(t) AS lo, MAX(t) AS hi FROM {0} GROUP BY 1 ORDER BY 1"):
        want = plain(rows_of(duck.sql(ask.format(f"'{path}'"))))
        for name, con, src in ways(path):
            assert plain(con.sql(ask.format(src)).fetchall()) == want, (name, ask)
