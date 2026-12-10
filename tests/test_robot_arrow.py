"""F-235: tables out of the engine through the Arrow C Data Interface (omx_result_arrow_stream, omx_dataset_table_arrow_stream).

- every column kind (INT, FLOAT, TEXT, DATE, BOOL, DECIMAL, VECTOR, NULLs, a total past int64) equals the column-by-column copy
  (`to_arrow(copy=True)`, ABI 2's path), and the frames table equals pyarrow reading the dataset's own Parquet files;
- zero copy: the Arrow buffers of INT, FLOAT, TEXT codes and VECTOR rows are the engine's (`omx_result_column_data`);
- the tables outlive the result and the dataset handles; many are alive at once; streams in chunks equal one batch;
- Polars and DuckDB read a result directly (`__arrow_c_stream__`).
Runs in the default environment on the Hugging Face cache's LeRobot datasets (skipped when none is cached).
"""
import gc
import glob
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from capi_common import HUB, build_lib, so100_root
from conftest import oracle_connection
from omxcore.robot.errors import ArgError

CACHED = ["svla_so100_pickplace", "svla_so100_sorting", "svla_so100_stacking", "libero"]


@pytest.fixture(scope="module")
def native():
    build_lib()
    from omxcore.robot import _lib as native
    assert native.has_arrow()
    return native


def _root(name):
    snaps = sorted(glob.glob(str(HUB / f"datasets--lerobot--{name}" / "snapshots" / "*")))
    return Path(snaps[-1]) if snaps and (Path(snaps[-1]) / "meta" / "info.json").exists() else None


@pytest.fixture(scope="module")
def so100(native):
    root = so100_root()
    if root is None:
        pytest.skip("lerobot/svla_so100_pickplace is not in the Hugging Face cache")
    ds = native.Dataset(root)
    yield ds
    ds.close()


def plain(t: pa.Table) -> pa.Table:
    """Dictionary columns decoded to their value type (the copy path returns TEXT as strings)."""
    cols = [c.cast(c.type.value_type) if pa.types.is_dictionary(c.type) else c for c in t.columns]
    return pa.table(cols, names=t.column_names)


def same(got: pa.Table, want: pa.Table):
    got.validate(full=True)                                       # offsets, dictionary indices, bitmaps: Arrow's own checks
    assert got.column_names == want.column_names
    g, w = plain(got).combine_chunks(), want.combine_chunks()
    for name in want.column_names:
        a, b = g.column(name), w.column(name)
        assert a.type == b.type, (name, a.type, b.type)
        if pa.types.is_floating(b.type):                           # bit for bit: -0.0 and NaN payloads too
            assert a.null_count == b.null_count, name
            av = np.asarray(a.combine_chunks().fill_null(0.0)).view(np.int64)
            bv = np.asarray(b.combine_chunks().fill_null(0.0)).view(np.int64)
            assert (av == bv).all() and a.is_null().equals(b.is_null()), name
        else:
            assert a.equals(b), name


KINDS = ("SELECT episode_index, length, seconds, task, robot, length > 400 AS long_one, CAST('2024-01-02' AS DATE) AS day, "
         "CAST(length AS DECIMAL(10, 2)) AS money, CASE WHEN episode_index % 3 = 0 THEN NULL ELSE length END AS maybe_int, "
         "CASE WHEN episode_index % 4 = 1 THEN NULL ELSE seconds END AS maybe_float, "
         "CASE WHEN episode_index % 5 = 2 THEN NULL ELSE task END AS maybe_text, "
         "CASE WHEN episode_index % 2 = 0 THEN NULL ELSE length > 300 END AS maybe_bool, "
         "CASE WHEN episode_index % 7 = 3 THEN NULL ELSE CAST(length AS DECIMAL(12, 3)) END AS maybe_money "
         "FROM episodes ORDER BY episode_index")


def test_every_kind_equals_the_copy_path(so100):
    with so100.result(KINDS) as r:
        got, want = r.to_arrow(), r.to_arrow(copy=True)
    assert got.schema.field("task").type == pa.dictionary(pa.int64(), pa.string())
    assert [got.schema.field(n).type for n in ("long_one", "day", "money", "maybe_money")] == [
        pa.bool_(), pa.date32(), pa.decimal128(19, 2), pa.decimal128(19, 3)]
    assert got.column("maybe_int").null_count == 17 and got.column("maybe_text").null_count == 10
    same(got, want)


def test_vectors_from_sql(so100):
    """SQL reads a VECTOR only as nearest-k; its rows come back as fixed_size_list<float32, 6> (NULL vector rows: mojo/tests/test_arrowc.mojo)."""
    q = 'SELECT "index", "observation.state" AS s, action FROM frames ORDER BY dot("observation.state", ?) DESC LIMIT 25'
    with so100.result(q, [np.ones(6, np.float32)]) as r:
        got = r.to_arrow()
        same(got, r.to_arrow(copy=True))
    assert got.schema.field("s").type == pa.list_(pa.float32(), 6)


@pytest.mark.parametrize("sign", [1, -1])
def test_a_decimal_with_19_digits(so100, sign):
    """F-235 review: a DECIMAL that is not wide is an int64, which holds 19 digits; it was exported as decimal128(18, s), so a value of
    19 digits made an array pyarrow's full validation refuses, handed to consumers with no error. Now decimal128(19, s), both paths."""
    q = f"SELECT sum(CAST(length AS DECIMAL(18,2))) * {sign * 1000000000000} AS d FROM episodes"
    with so100.result(q) as r:
        t = r.to_arrow()
        c = r.to_arrow(copy=True)
    t.validate(full=True)
    assert t.schema.field("d").type == pa.decimal128(19, 2), t.schema
    assert len(str(abs(int(t.column("d")[0].as_py() * 100)))) == 19
    c.validate(full=True)
    assert c.equals(t)


def test_a_total_past_int64(so100):
    """A SUM past int64 (F-192: lower and upper words) is decimal128(38, 0); the copy path read only the lower words."""
    q = "SELECT episode_index, sum(9000000000000000000) AS big FROM frames GROUP BY episode_index ORDER BY episode_index"
    with so100.result(q) as r:
        t = r.to_arrow()
    n = so100.sql("SELECT episode_index, count(*) AS n FROM frames GROUP BY episode_index ORDER BY episode_index")
    assert t.schema.field("big").type == pa.decimal128(38, 0)
    assert [int(v) for v in t.column("big").to_pylist()] == [k * 9 * 10**18 for k in n.column("n").to_pylist()]


@pytest.mark.parametrize("name", CACHED)
def test_tables_equal_the_copy_path(native, name):
    root = _root(name)
    if root is None:
        pytest.skip(f"lerobot/{name} is not cached")
    with native.Dataset(root) as ds:
        for t in ("episodes", "frames", "tasks"):
            same(ds.table(t), ds.table(t, copy=True))


def test_frames_equal_pyarrow_reading_the_parquet(so100):
    files = sorted(glob.glob(str(Path(so100.path) / "data" / "**" / "*.parquet"), recursive=True))
    src = pa.concat_tables([pq.read_table(f) for f in files]).sort_by("index").combine_chunks()
    fr = so100.table("frames").sort_by("index").combine_chunks()
    for name in src.column_names:
        a, b = fr.column(name).combine_chunks(), src.column(name).combine_chunks()
        if pa.types.is_list(b.type) or pa.types.is_fixed_size_list(b.type):
            assert a.type == pa.list_(pa.float32(), b.type.list_size if pa.types.is_fixed_size_list(b.type) else a.type.list_size)
            assert np.array_equal(np.asarray(a.flatten()).view(np.uint32), np.asarray(b.flatten(), np.float32).view(np.uint32)), name
        elif pa.types.is_floating(b.type):
            assert np.array_equal(np.asarray(a), np.asarray(b).astype(np.float64)), name
        else:
            assert a.to_pylist() == b.to_pylist(), name


def _buf(arr: pa.Array, i: int) -> int:
    return arr.buffers()[i].address


def test_zero_copy_buffers_are_the_engines(so100):
    with so100.table_result("frames") as r:
        names = r.column_names
        t = r.to_arrow()
        engine = {n: r.column_data(c) for c, n in enumerate(names)}
    assert len(t.column("index").chunks) == 1
    idx = t.column("index").chunks[0]
    ts = t.column("timestamp").chunks[0]
    st = t.column("observation.state").chunks[0]
    cam = t.column("observation.images.top.file").chunks[0]
    assert (idx.type, ts.type) == (pa.int64(), pa.float64())
    assert _buf(idx, 1) == engine["index"]                       # INT
    assert _buf(ts, 1) == engine["timestamp"]                    # FLOAT
    assert st.type == pa.list_(pa.float32(), 6) and _buf(st.values, 1) == engine["observation.state"]   # VECTOR
    assert _buf(cam.indices, 1) == engine["observation.images.top.file"]                              # TEXT codes
    again = so100.table("frames")
    assert _buf(again.column("index").chunks[0], 1) == engine["index"]   # every export shares the one table


def test_tables_outlive_the_handles(native):
    root = so100_root()
    if root is None:
        pytest.skip("SO-100 not cached")
    ds = native.Dataset(root)
    want = ds.table("frames", copy=True)
    r = ds.result(KINDS)
    kinds_want = r.to_arrow(copy=True)
    kinds = r.to_arrow()
    reader = ds.table_reader("frames", chunk_rows=4096)
    fr = ds.table("frames")
    r.close()
    ds.close()
    del ds, r
    gc.collect()
    same(fr, want)
    same(kinds, kinds_want)
    streamed = reader.read_all()                                  # batches made after the dataset is gone
    assert len(streamed.column("index").chunks) == 5
    same(streamed, want)


def test_many_tables_alive_at_once(so100):
    qs = [f'SELECT "index", timestamp, "observation.images.top.file" FROM frames WHERE episode_index = {e}' for e in range(50)]
    tables = [so100.sql(q) for q in qs] + [so100.table(n) for n in ("episodes", "frames", "tasks") for _ in range(10)]
    gc.collect()
    total = sum(t.num_rows for t in tables[:50])
    assert total == so100.frame_count
    fr = tables[50 + 10]
    for t in tables[:50]:
        e = int(np.asarray(t.column("index"))[0])
        rows = fr.slice(e, t.num_rows)
        assert np.array_equal(np.asarray(t.column("timestamp")), np.asarray(rows.column("timestamp")))
    del tables
    gc.collect()


@pytest.mark.parametrize("chunk", [1, 7, 4096, 19631, 10**9])
def test_chunks_equal_one_batch(so100, chunk):
    whole = so100.table("frames")
    if chunk == 1:                                                # one row a batch over the episodes (the frames would be 19,631 batches)
        with so100.result(KINDS) as r:
            got = r.to_reader(1).read_all()
            assert len(got.column(0).chunks) == r.num_rows
            same(got, r.to_arrow(copy=True))
        return
    with so100.result(KINDS) as r:
        same(r.to_reader(chunk).read_all(), r.to_arrow(copy=True))
    got = so100.table_reader("frames", chunk).read_all()
    assert len(got.column(0).chunks) == -(-whole.num_rows // chunk)
    same(got, plain(whole))


def test_a_text_column_of_nulls_only(so100):
    """Every row NULL: the dictionary is empty and the NULL slots' codes (0) point at no word, which Arrow allows."""
    with so100.result("SELECT episode_index, CASE WHEN length < 0 THEN task ELSE NULL END AS none_text FROM episodes") as r:
        t = r.to_arrow()
        same(t, r.to_arrow(copy=True))
    assert t.column("none_text").null_count == t.num_rows and len(t.column("none_text").chunks[0].dictionary) == 0


def test_an_empty_result(so100):
    with so100.result("SELECT episode_index, task FROM episodes WHERE length < 0") as r:
        t = r.to_arrow()
        assert r.column_data(0) == 0 and r.column_data(1) == 0          # NULL for a column with no rows (the header's promise)
        for c in (-1, 2):
            with pytest.raises(ArgError):
                r.column_data(c)
    assert t.num_rows == 0 and t.column_names == ["episode_index", "task"]


def test_polars_and_duckdb_read_the_stream(so100):
    pl = pytest.importorskip("polars")
    duckdb = pytest.importorskip("duckdb")
    with so100.result(KINDS) as r:
        want = r.to_arrow(copy=True)
        df = pl.DataFrame(r)                                     # the PyCapsule interface
        assert df.height == want.num_rows and df.columns == want.column_names
        assert df["length"].to_list() == want.column("length").to_pylist()
        assert df["maybe_text"].cast(pl.String).to_list() == want.column("maybe_text").to_pylist()
        con = oracle_connection()
        got = con.execute("SELECT count(*), sum(length), count(maybe_text), min(day) FROM r").fetchone()
    lengths = want.column("length").to_pylist()
    assert got[:3] == (len(lengths), sum(lengths), want.num_rows - want.column("maybe_text").null_count)
    with so100.table_result("frames") as fr:
        n = oracle_connection().execute('SELECT count(*), max("index") FROM fr').fetchone()
        assert n == (so100.frame_count, so100.frame_count - 1)


def test_the_copy_path_is_kept(so100):
    """The column-by-column copy stays for one release: same columns, TEXT as plain strings."""
    t = so100.table("episodes", copy=True)
    assert pa.types.is_string(t.schema.field("task").type)
    assert t.equals(plain(so100.table("episodes")).combine_chunks().cast(t.schema))
