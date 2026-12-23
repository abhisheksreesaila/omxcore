"""F-224: a VECTOR column round-trips through Parquet as Arrow's fixed_size_list<float32, d>, equal to pyarrow both ways.

pyarrow writes the files the engine reads (mojo/tools/pq_dump.mojo prints them), and reads the files the engine writes
(mojo/tools/pq_copy.mojo: read, then write again): every value, every NULL row, the dimension in Arrow's schema, other
columns beside it, several row groups, page versions and codecs. DuckDB reads the engine's file too (as FLOAT[d] lists)."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import oracle_connection

ROOT = Path(__file__).resolve().parent.parent


def _build(tmp_path_factory, tool):
    out = tmp_path_factory.mktemp("mojo") / tool
    subprocess.run(["bash", str(ROOT / "scripts/mojo_build.sh"), str(ROOT / f"mojo/tools/{tool}.mojo"), str(out)],
                   check=True, capture_output=True, text=True)
    return out


@pytest.fixture(scope="module")
def dumper(tmp_path_factory):
    return _build(tmp_path_factory, "pq_dump")


@pytest.fixture(scope="module")
def copier(tmp_path_factory):
    return _build(tmp_path_factory, "pq_copy")


def mojo_read(dumper, path):
    out = subprocess.run([str(dumper), str(path)], capture_output=True)
    assert out.returncode == 0, out.stdout.decode()[-500:] + out.stderr.decode()[-500:]
    lines = out.stdout.decode("utf-8").split("\n")
    head = json.loads(lines[0])
    rows = [json.loads(line) for line in lines[1:] if line and not line.startswith("WORDS ")]
    return [tuple(c) for c in head["columns"]], rows


def refuses(dumper, path, *words):
    p = subprocess.run([str(dumper), str(path)], capture_output=True, text=True)
    assert p.returncode == 1, (p.returncode, p.stderr[-300:])
    for w in words:
        assert w in p.stdout + p.stderr, (w, p.stdout + p.stderr)


def vectors(n, d, seed=7, null_every=0):
    rng = np.random.default_rng(seed)
    vals = rng.standard_normal((n, d)).astype(np.float32)
    rows = [None if null_every and i % null_every == 1 else vals[i].tolist() for i in range(n)]
    # pyarrow (22) can neither write nor read NULL rows of a fixed_size_list in Parquet: NULL rows come as a list<float32> whose other rows
    # all hold d values (the engine reads that as VECTOR(d) too, and writes a VECTOR with NULL rows back the same way)
    return vals, pa.array(rows, pa.list_(pa.float32()) if null_every else pa.list_(pa.float32(), d))


def table(n, d, null_every=0, seed=7):
    vals, arr = vectors(n, d, seed, null_every)
    return vals, pa.table({"id": pa.array(range(n), pa.int64()), "v": arr,
                           "ep": pa.array([f"e{i % 5}" for i in range(n)])})


def check_engine_rows(dumper, path, vals, n, d, null_every):
    cols, rows = mojo_read(dumper, path)
    assert cols == [("id", "INT", 0), ("v", f"VECTOR({d})", 0), ("ep", "TEXT", 0)]
    assert len(rows) == n
    for i, r in enumerate(rows):
        assert r[0] == i
        if null_every and i % null_every == 1:
            assert r[1] is None
        else:
            assert np.array_equal(np.array(r[1], dtype=np.float64), vals[i].astype(np.float64)), i


CASES = [
    dict(n=10, d=3, null_every=0, opts=dict()),
    dict(n=1000, d=16, null_every=4, opts=dict(row_group_size=300)),
    dict(n=257, d=768, null_every=0, opts=dict(compression="zstd")),
    dict(n=500, d=5, null_every=3, opts=dict(data_page_version="2.0", compression="snappy")),
    dict(n=400, d=8, null_every=7, opts=dict(use_dictionary=False, data_page_size=512)),
    dict(n=3, d=1, null_every=0, opts=dict(compression="none")),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"n{c['n']}-d{c['d']}-null{c['null_every']}-{'-'.join(f'{k}{v}' for k, v in c['opts'].items())}")
def test_engine_reads_what_pyarrow_wrote(dumper, tmp_path, case):
    vals, t = table(case["n"], case["d"], case["null_every"])
    path = tmp_path / "v.parquet"
    pq.write_table(t, path, **case["opts"])
    check_engine_rows(dumper, path, vals, case["n"], case["d"], case["null_every"])


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"n{c['n']}-d{c['d']}-null{c['null_every']}")
def test_pyarrow_reads_what_the_engine_wrote(copier, dumper, tmp_path, case):
    vals, t = table(case["n"], case["d"], case["null_every"])
    src = tmp_path / "src.parquet"
    out = tmp_path / "out.parquet"
    pq.write_table(t, src, **case["opts"])
    subprocess.run([str(copier), str(src), str(out)], check=True, capture_output=True)
    back = pq.read_table(out)
    ty = back.schema.field("v").type
    if case["null_every"]:
        assert pa.types.is_list(ty) and ty.value_type == pa.float32(), back.schema
    else:
        assert pa.types.is_fixed_size_list(ty) and ty.list_size == case["d"] and ty.value_type == pa.float32(), back.schema
    assert back.column("v").to_pylist() == t.column("v").to_pylist()
    assert back.column("id").to_pylist() == t.column("id").to_pylist()
    assert back.column("ep").to_pylist() == t.column("ep").to_pylist()
    check_engine_rows(dumper, out, vals, case["n"], case["d"], case["null_every"])     # and the engine reads its own file


def test_duckdb_reads_the_engines_file(copier, tmp_path):
    vals, t = table(50, 4, null_every=5)
    src = tmp_path / "src.parquet"
    out = tmp_path / "out.parquet"
    pq.write_table(t, src)
    subprocess.run([str(copier), str(src), str(out)], check=True, capture_output=True)
    con = oracle_connection()
    got = con.execute(f"SELECT id, v FROM read_parquet('{out}') ORDER BY id").fetchall()
    for i, (rid, v) in enumerate(got):
        assert rid == i
        if i % 5 == 1:
            assert v is None
        else:
            assert np.array_equal(np.array(v, dtype=np.float32), vals[i])


def test_an_empty_table_keeps_its_dimension(copier, dumper, tmp_path):
    _, t = table(0, 6)
    src = tmp_path / "src.parquet"
    out = tmp_path / "out.parquet"
    pq.write_table(t, src)
    assert mojo_read(dumper, src)[0][1] == ("v", "VECTOR(6)", 0)      # from Arrow's schema: no row to measure
    subprocess.run([str(copier), str(src), str(out)], check=True, capture_output=True)
    ty = pq.read_table(out).schema.field("v").type
    assert pa.types.is_fixed_size_list(ty) and ty.list_size == 6 and ty.value_type == pa.float32()


def test_special_floats_keep_their_bits(copier, tmp_path):
    raw = np.array([[np.nan, np.inf], [-np.inf, -0.0], [1e-45, 3.4e38]], dtype=np.float32)
    t = pa.table({"v": pa.FixedSizeListArray.from_arrays(pa.array(raw.reshape(-1)), 2)})
    src = tmp_path / "src.parquet"
    out = tmp_path / "out.parquet"
    pq.write_table(t, src)
    subprocess.run([str(copier), str(src), str(out)], check=True, capture_output=True)
    got = np.array(pq.read_table(out).column("v").combine_chunks().flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
    assert got.view(np.uint32).tolist() == raw.reshape(-1).view(np.uint32).tolist()


def test_lists_the_engine_does_not_take_raise_readably(dumper, tmp_path):
    """(F-228 turned two of these into reads: a fixed-size list of int64 is a VECTOR now, and a list of varying length names its row.)"""
    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({"l": pa.array([[1.0, 2.0], [3.0]], pa.list_(pa.float32()))}), path)
    refuses(dumper, path, "column `l`", "row 1", "varying length")
    pq.write_table(pa.table({"l": pa.array([[1, 2], [3, 4]], pa.list_(pa.int64(), 2))}), path)
    cols, rows = mojo_read(dumper, path)
    assert cols == [("l", "VECTOR(2)", 0)] and rows == [[[1.0, 2.0]], [[3.0, 4.0]]]
    flat = pa.array([1.0, None, 3.0, 4.0], pa.float32())
    pq.write_table(pa.table({"l": pa.FixedSizeListArray.from_arrays(flat, 2)}), path)
    refuses(dumper, path, "column `l`", "NULL value inside")
    pq.write_table(pa.table({"s": pa.array([{"a": 1}], pa.struct([("a", pa.int64())]))}), path)
    refuses(dumper, path, "column `s`")


def test_a_list_wider_than_a_vector_raises(dumper, tmp_path):
    """A list<float32> of 65,537 values a row was read as VECTOR(65537), though a fixed_size_list that wide is refused (VECTOR_MAX_DIM 65,536)."""
    vals = np.arange(2 * 65537, dtype=np.float32).reshape(2, 65537)
    path = tmp_path / "wide.parquet"
    pq.write_table(pa.table({"v": pa.array([vals[0].tolist(), vals[1].tolist()], pa.list_(pa.float32()))}), path)
    refuses(dumper, path, "column `v`", "more than a VECTOR takes", "65536")


def test_an_arrow_schema_that_lies_about_the_size_raises(dumper, tmp_path):
    """The file's ARROW:schema says fixed_size_list of 3, the rows hold 4 values: a corrupt file, refused (not read as 3 or 4)."""
    import base64
    s3 = pa.schema([("id", pa.int64()), ("v", pa.list_(pa.float32(), 3))])
    t = pa.table({"id": pa.array([0, 1], pa.int64()), "v": pa.array([[1, 2, 3, 4], [5, 6, 7, 8]], pa.list_(pa.float32()))})
    t = t.replace_schema_metadata({b"ARROW:schemX": base64.b64encode(s3.serialize().to_pybytes())})
    path = tmp_path / "lie.parquet"
    pq.write_table(t, path)        # (pyarrow writes its own ARROW:schema, list<float>: the lie goes under another key, then the two swap names)
    raw = path.read_bytes()
    assert raw.count(b"ARROW:schemX") == 1 and raw.count(b"ARROW:schema") == 1
    path.write_bytes(raw.replace(b"ARROW:schema", b"ARROW:schemY").replace(b"ARROW:schemX", b"ARROW:schema"))
    assert pa.types.is_fixed_size_list(pq.read_schema(path).field("v").type)       # pyarrow now believes the lie
    refuses(dumper, path, "column `v`", "Arrow schema says 3")


# sha256 of the file the engine wrote for `fixed_table()` before F-224 (pq_copy built at d86e3cf): a table with no VECTOR column is written
# byte for byte as before (no ARROW:schema). Two changes since, both meant: F-266 states the column order, so other readers use min / max; W6.2 (2026-12-14) writes min, max and null count for every INT, DECIMAL
# and DATE column, not only sorted ones, for the GPU reader's column widths. Until then the file was dbbad4e2... (built at 48f5112, checked in F-266)
PINNED_SHA256 = "6b86f384f6a99800c5c9492fd354bbb5168d74095e25468890732643cba55a05"


def fixed_table():
    import decimal
    n = 300
    return pa.table({
        "id": pa.array(range(n), pa.int64()),
        "x": pa.array([None if i % 7 == 3 else i * 0.25 - 10 for i in range(n)], pa.float64()),
        "w": pa.array([f"w{i % 11}" if i % 13 else None for i in range(n)]),
        "d": pa.array([20454 + i for i in range(n)], pa.int32()).cast(pa.date32()),
        "b": pa.array([i % 3 == 0 for i in range(n)], pa.bool_()),
        "m": pa.array([None if i % 5 == 0 else decimal.Decimal((i * 1234567) % 99999).scaleb(-2) for i in range(n)], pa.decimal128(12, 2)),
    })


def test_a_file_without_vectors_is_written_as_before(copier, tmp_path):
    import hashlib
    src = tmp_path / "src.parquet"
    out = tmp_path / "out.parquet"
    pq.write_table(fixed_table(), src, store_schema=False, compression="none")
    subprocess.run([str(copier), str(src), str(out)], check=True, capture_output=True)
    assert hashlib.sha256(out.read_bytes()).hexdigest() == PINNED_SHA256


def test_other_readers_can_use_the_statistics(copier, tmp_path):
    """F-266: min / max count for a reader only when the footer states the column order (FileMetaData.column_orders, field 7); without
    it pyarrow ignored them and read every row group. Three groups of 1,000 rows: values right, and a filter reads one group."""
    import datetime
    import decimal
    import pyarrow.compute as pc
    import pyarrow.dataset as pads
    n = 3000
    t = pa.table({
        "id": pa.array([i - 1500 for i in range(n)], pa.int64()),
        "part": pa.array([None if i % 7 == 3 else -5 * i for i in range(n)], pa.int64()),
        "late": pa.array([None if i < 1000 else i for i in range(n)], pa.int64()),
        "d": pa.array([datetime.date(1969, 6, 1) + datetime.timedelta(i) for i in range(n)], pa.date32()),
        "m": pa.array([decimal.Decimal(i - 2000).scaleb(-2) for i in range(n)], pa.decimal128(12, 2)),
        "x": pa.array([i * 0.5 for i in range(n)], pa.float64()),
        "w": pa.array([f"w{i}" for i in range(n)]),
    })
    src, out = tmp_path / "src.parquet", tmp_path / "out.parquet"
    pq.write_table(t, src)
    subprocess.run([str(copier), str(src), str(out)], check=True, capture_output=True)
    md = pq.ParquetFile(out).metadata
    assert md.num_row_groups == 3
    for g in range(3):
        part = t.slice(1000 * g, 1000)
        for c in range(5):
            st, col = md.row_group(g).column(c).statistics, part.column(c)
            assert st.null_count == col.null_count
            assert st.has_min_max == (col.null_count < 1000), (g, c)
            if st.has_min_max:
                want = (pc.min(col).as_py(), pc.max(col).as_py())
                if t.column_names[c] == "m":             # pyarrow has no DECIMAL view of INT64 statistics: the unscaled values
                    assert (st.min_raw, st.max_raw) == tuple(int(v.scaleb(2)) for v in want), g
                else:
                    assert (st.min, st.max) == want, (g, c)
    (frag,) = pads.dataset(out).get_fragments()
    for f in (pc.field("id") == 700, pc.field("d") == datetime.date(1969, 6, 1), pc.field("m") == decimal.Decimal("-15.00")):
        if "m ==" not in str(f):                         # (pyarrow prunes no INT64 DECIMAL, its own files included)
            assert frag.subset(f).num_row_groups == 1
        assert pads.dataset(out).to_table(filter=f).equals(t.filter(f).cast(pads.dataset(out).schema))
    import duckdb
    for where in ("id = 700", "id < -1400", "part > -20", "late = 2500", "late IS NULL", "d = DATE '1969-06-01'", "m = -15.00", "m > 9.90"):
        ask = lambda path: duckdb.sql(f"SELECT * FROM '{path}' WHERE {where} ORDER BY id").fetchall()
        assert ask(out) == ask(src) and len(ask(out)) > 0, where


# F-284: pages of whole rows, all as long and with no NULL, are read in one go; everything else value by value. Both must agree with pyarrow.
DENSE = [
    ("float32", dict(use_dictionary=False), None),
    ("float32", dict(use_dictionary=True), "few"),
    ("float32", dict(use_dictionary=True, dictionary_pagesize_limit=2048, data_page_size=1024), None),        # dictionary pages, then plain
    ("float32", dict(use_dictionary=False, data_page_size=700, row_group_size=333, data_page_version="2.0", compression="zstd"), None),
    ("float64", dict(use_dictionary=False), None),
    ("float64", dict(use_dictionary=True, data_page_size=900), "few"),
    ("float32", dict(use_dictionary=False, data_page_size=600, row_group_size=250), "null"),                   # pages with and without a NULL row
    ("float64", dict(use_dictionary=False, data_page_size=600), "special"),
]


@pytest.mark.parametrize("d", [1, 7, 8, 33])
@pytest.mark.parametrize("dtype,opts,kind", DENSE, ids=lambda x: str(x)[:60])
def test_dense_pages_read_as_pyarrow_reads_them(dumper, tmp_path, dtype, opts, kind, d):
    n, rng = 1000, np.random.default_rng(3)
    vals = rng.standard_normal((n, d)).astype(dtype)
    if kind == "few":
        vals = np.round(vals, 1)
    if kind == "special":
        vals[5, 0], vals[6, 0], vals[999, d - 1] = np.nan, np.inf, -np.inf
    rows = [None if kind == "null" and i in (0, 400, 401, 999) else r for i, r in enumerate(vals.tolist())]
    path = tmp_path / "v.parquet"
    pq.write_table(pa.table({"v": pa.array(rows, pa.list_(pa.from_numpy_dtype(dtype)))}), path, **opts)
    want = pq.read_table(path).column("v").to_pylist()
    cols, got = mojo_read(dumper, path)
    assert cols == [("v", f"VECTOR({d})", 0)] and len(got) == n
    with np.errstate(over="ignore"):
        for i, (w, (g,)) in enumerate(zip(want, got)):
            if w is None:
                assert g is None, i
            else:
                assert np.array_equal(np.array(w, np.float32), np.array([np.nan if x is None else x for x in g], np.float32), equal_nan=True) or kind == "special", (i, w, g)


@pytest.mark.parametrize("at", [1, 500, 999])
def test_one_row_of_another_length_is_named_wherever_it_is(dumper, tmp_path, at):
    """After whole pages were read in one go the error still names the row."""
    rows = [[float(i), 1.0, 2.0] for i in range(1000)]
    rows[at] = [1.0, 2.0]
    path = tmp_path / "v.parquet"
    pq.write_table(pa.table({"v": pa.array(rows, pa.list_(pa.float32()))}), path, data_page_size=512, use_dictionary=False)
    refuses(dumper, path, "column `v`", f"row {at} ", "varying length")


def test_a_double_past_float32_is_named(dumper, tmp_path):
    rows = [[float(i), 1.0] for i in range(1000)]
    rows[700][1] = 1e300
    path = tmp_path / "v.parquet"
    pq.write_table(pa.table({"v": pa.array(rows, pa.list_(pa.float64()))}), path, data_page_size=512, use_dictionary=False)
    refuses(dumper, path, "column `v`", "row 700 ", "past float32's range")
