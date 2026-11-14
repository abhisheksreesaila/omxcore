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


def test_lists_the_engine_does_not_take_yet_raise_readably(dumper, tmp_path):
    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({"l": pa.array([[1.0, 2.0], [3.0]], pa.list_(pa.float32()))}), path)
    refuses(dumper, path, "column `l`", "F-228")
    pq.write_table(pa.table({"l": pa.array([[1, 2], [3, 4]], pa.list_(pa.int64(), 2))}), path)
    refuses(dumper, path, "column `l`", "F-228")
    flat = pa.array([1.0, None, 3.0, 4.0], pa.float32())
    pq.write_table(pa.table({"l": pa.FixedSizeListArray.from_arrays(flat, 2)}), path)
    refuses(dumper, path, "column `l`", "NULL value inside")
    pq.write_table(pa.table({"s": pa.array([{"a": 1}], pa.struct([("a", pa.int64())]))}), path)
    refuses(dumper, path, "column `s`")
