"""F-293: a query on a file decodes only the columns whose names occur in the statement, and COUNT(*) decodes none.

How a test sees what was decoded: it overwrites the pages of the other columns with garbage. A query that never reads them answers;
one that does fails. Answers are compared with the same tables registered whole, or with DuckDB."""
from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.compute
import pyarrow.parquet as pq
import pytest

from conftest import oracle_connection
from mx_oracle import mx_binary, run_mx

ROOT = Path(__file__).resolve().parent.parent
N = 5000


@pytest.fixture(scope="module")
def omx():
    import omxcore
    return omxcore


@pytest.fixture(scope="module")
def trips():
    return pa.table({
        "id": pa.array(range(N), pa.int64()),
        "Fare": pa.array([Decimal(i % 97) / 4 if i % 11 else None for i in range(N)], pa.decimal128(12, 2)),
        "zone": [f"zone {i % 13}" for i in range(N)],
        "tip": [i / 8 for i in range(N)],
        "odd name": pa.array([i % 5 for i in range(N)], pa.int32()),
        "END": pa.array([i % 3 for i in range(N)], pa.int32()),
    })


def write(path, table, garbage=()):
    """`table` as Parquet with 4 row groups; the pages of the `garbage` columns are overwritten."""
    pq.write_table(table, path, row_group_size=max(table.num_rows // 4, 1), compression="snappy")
    meta = pq.ParquetFile(path).metadata
    raw = bytearray(Path(path).read_bytes())
    for g in range(meta.num_row_groups):
        for c in range(meta.num_columns):
            col = meta.row_group(g).column(c)
            if col.path_in_schema.split(".")[0] in garbage:
                at = col.data_page_offset if not col.has_dictionary_page else min(col.dictionary_page_offset, col.data_page_offset)
                raw[at:at + col.total_compressed_size] = b"\xff" * col.total_compressed_size
    Path(path).write_bytes(raw)
    return str(path)


@pytest.fixture(scope="module")
def files(trips, tmp_path_factory):
    d = tmp_path_factory.mktemp("f293")
    every = set(trips.column_names)
    return {
        "whole": write(d / "whole.parquet", trips),
        "none": write(d / "none.parquet", trips, every),
        "fare_zone": write(d / "fare_zone.parquet", trips, every - {"Fare", "zone"}),
        "odd": write(d / "odd.parquet", trips, every - {"odd name"}),
    }


@pytest.fixture(params=["omxcore.sql", "conn.sql", "mx sql"])
def ask(request, omx):
    """Runs a statement one of the three ways a file is named; returns its rows."""
    def run(q):
        if request.param == "omxcore.sql":
            return omx.sql(q, device="cpu").fetchall()
        if request.param == "conn.sql":
            with omx.connect() as c:
                return c.sql(q, device="cpu").fetchall()
        return [tuple(r) for r in run_mx(mx_binary(), ["sql", q])["rows"]]
    return run


# ---- what is decoded ------------------------------------------------------------------------------------------------------------------

def test_count_star_decodes_no_column(ask, files):
    assert ask(f"SELECT COUNT(*) FROM '{files['none']}'") == [(N,)]


def test_the_garbage_is_seen_when_its_column_is_named(omx, files):
    with pytest.raises(omx.OmxError):
        omx.sql(f"SELECT SUM(tip) FROM '{files['none']}'")
    with pytest.raises(omx.OmxError):
        omx.sql(f"SELECT * FROM '{files['fare_zone']}'")


def test_only_the_named_columns_are_decoded(ask, files):
    got = ask(f"SELECT ZONE, SUM(fare) AS total FROM '{files['fare_zone']}' GROUP BY zone ORDER BY zone LIMIT 2")
    want = oracle_connection().execute(f"SELECT zone, SUM(\"Fare\") FROM '{files['whole']}' GROUP BY zone ORDER BY zone LIMIT 2").fetchall()
    assert got == want


@pytest.mark.parametrize("q", [
    "SELECT 2 * SUM(Fare) AS d FROM '{f}'",
    "SELECT COUNT( * ), COUNT(*) * 2, SUM(Fare) * COUNT(*) FROM '{f}'",
    "SELECT zone FROM '{f}' WHERE Fare > 3 ORDER BY Fare DESC, zone LIMIT 3",
    "SELECT zone, rank() OVER (ORDER BY zone) AS r FROM '{f}' WHERE Fare = 1 ORDER BY r, zone LIMIT 3",
    "WITH a AS (SELECT zone AS z, Fare AS f FROM '{f}') SELECT z, MAX(f) FROM a GROUP BY z ORDER BY z",
    "SELECT COUNT(*) FROM '{f}' WHERE zone IN (SELECT zone FROM '{f}' WHERE Fare > 20)",
])
def test_a_star_that_is_not_every_column_reads_no_more(omx, files, q):
    assert omx.sql(q.format(f=files["fare_zone"])).fetchall() == oracle_connection().execute(q.format(f=files["whole"])).fetchall()


def test_a_quoted_name_is_a_name(ask, files):
    assert ask(f"SELECT SUM(\"odd name\") FROM '{files['odd']}'") == [(2 * N,)]


# ---- the answers ----------------------------------------------------------------------------------------------------------------------

QUERIES = [
    "SELECT * FROM {t} ORDER BY id LIMIT 7",
    "SELECT t.* FROM {t} AS t ORDER BY id DESC LIMIT 3",
    "SELECT COUNT(*) FROM {t}",
    "SELECT COUNT(*) FROM (SELECT * FROM {t} WHERE tip > 4) s",
    "SELECT 1 AS one FROM {t} LIMIT 4",
    "SELECT COUNT(Fare), COUNT(*) FROM {t}",
    "SELECT \"END\" * 2 AS e, COUNT(*) FROM {t} GROUP BY e ORDER BY e",
    "SELECT * FROM (SELECT id, zone FROM {t}) AS s(a, b) ORDER BY a LIMIT 3",
    "WITH c(a, b) AS (SELECT * FROM (SELECT id, tip FROM {t}) x) SELECT SUM(a), MAX(b) FROM c",
    "WITH c(a, b) AS (SELECT id, tip FROM {t}) SELECT SUM(a), MAX(b) FROM c",
    "SELECT a.zone, COUNT(*) FROM {t} a JOIN {t} b ON a.id = b.id AND b.tip > 9 GROUP BY a.zone ORDER BY a.zone",
    "SELECT COUNT(*) FROM {t} a JOIN {t} b USING (id)",
    "SELECT COUNT(*) FROM {t} a WHERE EXISTS (SELECT 1 FROM {t} b WHERE b.id = a.id AND b.tip > 100)",
    "SELECT id FROM {t} WHERE tip = (SELECT MAX(tip) FROM {t})",
    "SELECT zone FROM {t} WHERE id < 3 UNION SELECT zone FROM {t} WHERE id > 4997 ORDER BY zone",
    "SELECT id FROM {t} WHERE id < 5 UNION ALL SELECT COUNT(*) FROM {t} ORDER BY id",
    "SELECT id, SUM(tip) OVER (PARTITION BY zone ORDER BY id) AS run FROM {t} ORDER BY id LIMIT 20",
    "SELECT zone, COUNT(DISTINCT \"odd name\") FROM {t} GROUP BY 1 ORDER BY 1",
    "SELECT CASE WHEN tip > 5 THEN 1 ELSE 0 END * 3 AS c, COUNT(*) FROM {t} GROUP BY c ORDER BY c",
]


@pytest.mark.parametrize("q", QUERIES)
def test_a_file_answers_as_the_registered_table(omx, files, trips, q):
    with omx.connect() as c:
        c.register("t", trips)
        want = c.sql(q.format(t="t"), device="cpu").to_pydict()
    file = q.format(t=f"'{files['whole']}'")
    assert omx.sql(file, device="cpu").to_pydict() == want
    assert oracle_connection().execute(file.replace("t.*", "*")).fetchall() == [tuple(r) for r in zip(*want.values())]
    if omx.gpu_available():
        assert omx.sql(file, device="auto").to_pydict() == want


def test_the_gpu_uploads_a_table_with_undecoded_columns(omx, files):
    if not omx.gpu_available():
        pytest.skip("no GPU")
    r = omx.sql(f"SELECT zone, COUNT(*), SUM(Fare) FROM '{files['fare_zone']}' GROUP BY zone ORDER BY zone", device="gpu")
    assert r.device == "gpu"
    assert r.fetchall() == oracle_connection().execute(f"SELECT zone, COUNT(*), SUM(\"Fare\") FROM '{files['whole']}' GROUP BY zone ORDER BY zone").fetchall()
    assert omx.sql(f"SELECT COUNT(*) FROM '{files['none']}'", device="gpu").fetchall() == [(N,)]


def test_a_csv_joined_to_a_parquet_file(ask, files, tmp_path):
    z = tmp_path / "zones.csv"
    z.write_text("zone,borough\nzone 1,North\nzone 2,South\n")
    q = f"SELECT z.borough, COUNT(*) AS n FROM '{files['fare_zone']}' f JOIN '{z}' z ON f.zone = z.zone GROUP BY z.borough ORDER BY z.borough"
    assert ask(q) == [("North", 385), ("South", 385)]


def test_lists_vectors_and_empty_files(omx, tmp_path):
    t = pa.table({"id": pa.array(range(6), pa.int64()), "v": pa.array([[float(i), 1.0] for i in range(6)], pa.list_(pa.float32(), 2)), "w": range(6)})
    p = write(tmp_path / "v.parquet", t)
    assert omx.sql(f"SELECT COUNT(*) FROM '{p}'").fetchall() == [(6,)]
    assert omx.sql(f"SELECT SUM(id) FROM '{p}'").fetchall() == [(15,)]
    assert omx.sql(f"SELECT id FROM '{p}' ORDER BY dot(v, ?) DESC LIMIT 2", params=[[1.0, 0.0]]).fetchall() == [(5,), (4,)]
    only = write(tmp_path / "only.parquet", t.select(["v"]))
    assert omx.sql(f"SELECT COUNT(*) FROM '{only}'").fetchall() == [(6,)]
    empty = write(tmp_path / "empty.parquet", t.select(["id", "w"]).slice(0, 0))
    assert omx.sql(f"SELECT COUNT(*) FROM '{empty}'").fetchall() == [(0,)]
    assert omx.sql(f"SELECT SUM(id) FROM '{empty}'").fetchall() == [(None,)]


def test_an_asof_join_of_two_files(omx, tmp_path):
    left = write(tmp_path / "l.parquet", pa.table({"t": [10, 20, 30], "a": [1, 2, 3], "unused": [7, 7, 7]}))
    right = write(tmp_path / "r.parquet", pa.table({"t": [5, 19, 29], "b": [50, 190, 290], "unused2": [7, 7, 7]}))
    assert omx.sql(f"SELECT l.a, r.b FROM '{left}' l ASOF JOIN '{right}' r ON l.t >= r.t ORDER BY l.a").fetchall() == [(1, 50), (2, 190), (3, 290)]


def test_an_unknown_column_is_still_named_in_the_error(omx, files):
    with pytest.raises(omx.OmxError, match="did you mean `zone`"):
        omx.sql(f"SELECT zonee FROM '{files['whole']}'")


@pytest.fixture(scope="module")
def tpch():
    sf1 = Path.home() / ".cache" / "omxcore-gate" / "tpch_sf1"
    if not (sf1 / "lineitem.parquet").exists():
        pytest.skip("~/.cache/omxcore-gate/tpch_sf1 not present")
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import gate_common as gate
    finally:
        sys.path.pop(0)
    return {p.stem: p for p in sorted(sf1.glob("*.parquet"))}, gate.queries()


TAXI = Path.home() / ".cache" / "omxcore-learn"
NOTEBOOK = {                                             # notebooks/src/01_start_here.py: the taxi queries
    "count": "SELECT COUNT(*) AS rides FROM {taxi} AS taxi",
    "hour": "SELECT EXTRACT(HOUR FROM tpep_pickup_datetime) AS hour, COUNT(*) AS rides FROM {taxi} AS taxi GROUP BY hour ORDER BY hour",
    "zones": "SELECT zones.Zone AS neighbourhood, COUNT(*) AS rides FROM {taxi} AS taxi JOIN {zones} AS zones ON taxi.PULocationID = zones.LocationID "
             "GROUP BY zones.Zone ORDER BY rides DESC LIMIT 5",
    "tips": "SELECT CAST(trip_distance AS INTEGER) AS miles, AVG(tip_amount) AS average_tip FROM {taxi} AS taxi "
            "WHERE payment_type = 1 AND trip_distance < 20 GROUP BY miles ORDER BY miles",
}


@pytest.mark.parametrize("name", NOTEBOOK)
def test_the_notebooks_queries_over_files_equal_the_registered_tables(omx, name):
    taxi, zones = TAXI / "yellow_tripdata_2024-01.parquet", TAXI / "taxi_zone_lookup.csv"
    if not (taxi.exists() and zones.exists()):
        pytest.skip("~/.cache/omxcore-learn not present")
    with omx.connect() as c:
        c.register("t", taxi)
        c.register("z", zones)
        want = c.sql(NOTEBOOK[name].format(taxi="t", zones="z"), device="cpu")
        got = omx.sql(NOTEBOOK[name].format(taxi=f"'{taxi}'", zones=f"'{zones}'"), device="cpu")
        assert got.to_pydict() == want.to_pydict() and len(got) > 0


def test_a_join_that_samples_a_big_files_filter(omx, tmp_path):
    """A filtered side of 4 million rows or more is counted over a sample of its blocks, which copied the first column whether it was decoded or not."""
    n = 4_200_000
    first = pa.array(range(n), pa.int64())
    k = pa.compute.bit_wise_and(first, 3)
    big = str(tmp_path / "big.parquet")
    pq.write_table(pa.table({"unread": first, "k": k, "v": pa.compute.bit_wise_and(first, 15)}), big)
    small = str(tmp_path / "small.parquet")
    pq.write_table(pa.table({"unread": range(4), "k": range(4), "name": ["a", "b", "c", "d"]}), small)
    q = "SELECT s.name, SUM(b.v) AS total FROM {} AS b JOIN {} AS s ON b.k = s.k WHERE b.v < 9 AND s.name <> 'd' GROUP BY s.name ORDER BY s.name"
    want = oracle_connection().execute(q.format(f"'{big}'", f"'{small}'")).fetchall()
    assert omx.sql(q.format(f"'{big}'", f"'{small}'"), device="cpu").fetchall() == [(name, int(total)) for name, total in want]


def test_the_22_tpch_queries_over_files_equal_the_registered_tables(omx, tpch):
    from f293_files import over_files
    paths, qs = tpch
    with omx.connect() as c:
        for name, p in paths.items():
            c.register(name, p)
        for n in range(1, 23):
            want = c.sql(qs[n], device="cpu")
            got = omx.sql(over_files(qs[n], paths), device="cpu")
            assert got.to_pydict() == want.to_pydict(), f"Q{n}"
            assert len(got) > 0, f"Q{n}"


# ---- conn.register(name, "file.csv") --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, sep", [("orders.csv", ","), ("orders.TSV", "\t")])
def test_register_takes_a_csv_or_tsv_file(omx, tmp_path, name, sep):
    f = tmp_path / name
    f.write_text("\n".join(sep.join(r) for r in [("region", "qty"), ("West", "3"), ("East", "1"), ("West", "5")]) + "\n")
    with omx.connect() as c:
        c.register("orders", f)
        assert c.sql("SELECT region, SUM(qty) AS q FROM orders GROUP BY region ORDER BY region").fetchall() == [("East", 1), ("West", 8)]


def test_register_of_a_missing_csv_or_an_unnamed_format(omx, tmp_path):
    odd = tmp_path / "data.bin"
    odd.write_bytes(b"corrupt")
    with omx.connect() as c:
        with pytest.raises(omx.FileError):
            c.register("t", tmp_path / "missing.csv")
        with pytest.raises(omx.FormatError, match="not a Parquet file"):
            c.register("t", odd)
