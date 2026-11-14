"""F-228: Parquet lists of numbers (and LeRobot's one-string lists) read by the engine, equal to pyarrow.

The engine reads a one-level LIST / LARGE_LIST / FIXED_SIZE_LIST of float32, float64, int32 or int64 whose rows all hold the
same number of values as VECTOR(d) (float32: float64 rounds to the nearest float32, integers to the nearest float32, exact up
to 2^24; a finite value past float32's range raises), and a list of strings whose every row holds exactly one string as
TEXT. Rows of varying length raise naming the column and the first row that differs. mojo/tools/pq_lists.mojo prints what the
engine read (vectors as float32 bits), compared here with pyarrow's values cast the same way (NumPy's astype(float32)).
"""
import glob
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parent.parent
HUB = Path(os.path.expanduser("~/.cache/huggingface/hub"))
LEROBOT = ["libero", "svla_so100_pickplace", "svla_so100_sorting", "svla_so100_stacking"]


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    out = tmp_path_factory.mktemp("mojo") / "pq_lists"
    subprocess.run(["bash", str(ROOT / "scripts/mojo_build.sh"), str(ROOT / "mojo/tools/pq_lists.mojo"), str(out)],
                   check=True, capture_output=True, text=True)
    return out


def run(tool, files, columns=None):
    """{file: (columns, rows) or error text} for each file, plus the exit code."""
    args = [str(tool)] + (["--columns", ",".join(columns)] if columns is not None else []) + [str(f) for f in files]
    p = subprocess.run(args, capture_output=True)
    assert p.returncode in (0, 1), (p.returncode, p.stderr.decode()[-800:])     # a signal is a crash, never a refusal
    out = {}
    lines = p.stdout.decode("utf-8").split("\n")
    i = 0
    while i < len(lines):
        if not lines[i]:
            i += 1
            continue
        head = json.loads(lines[i])
        if "error" in head:
            out[head["file"]] = head["error"]
            i += 1
            continue
        n = head["rows"]
        rows = [json.loads(x) for x in lines[i + 1:i + 1 + n]]
        out[head["file"]] = ([tuple(c) for c in head["columns"]], rows)
        i += 1 + n
    return out, p.returncode


def read_one(tool, path, columns=None):
    got, rc = run(tool, [path], columns)
    r = got[str(path)]
    assert not isinstance(r, str), r
    assert rc == 0
    return r


def refuses(tool, path, *words, columns=None):
    got, rc = run(tool, [path], columns)
    assert rc == 1
    msg = got[str(path)]
    assert isinstance(msg, str), "read, but it should have been refused"
    for w in words:
        assert w in msg, (w, msg)
    return msg


def is_list(ty):
    return pa.types.is_list(ty) or pa.types.is_large_list(ty) or pa.types.is_fixed_size_list(ty)


def as_f32_bits(values, ty):
    """pyarrow list values the way the engine stores them: float32 bits (float64 and integers rounded by NumPy's astype)."""
    a = np.asarray(values)
    if pa.types.is_floating(ty) and ty.bit_width == 32:
        return a.astype(np.float32).view(np.uint32)
    return a.astype(np.float64 if pa.types.is_floating(ty) else a.dtype).astype(np.float32).view(np.uint32)


def check_column(name, arr, kind, cells):
    """One column the engine read (its kind and cells) against pyarrow's array."""
    ty = arr.type
    py = arr.to_pylist()
    assert len(cells) == len(py), name
    if is_list(ty) and pa.types.is_string(ty.value_type):
        assert kind[1] == "TEXT", (name, kind)
        for i, (c, v) in enumerate(zip(cells, py)):
            assert c == (None if v is None else v[0]), (name, i)
        return
    if is_list(ty):
        assert kind[1] == "VECTOR", (name, kind)
        for i, (c, v) in enumerate(zip(cells, py)):
            if v is None:
                assert c is None, (name, i)
            else:
                assert c == as_f32_bits(v, ty.value_type).tolist(), (name, i, c, v)
        return
    if pa.types.is_string(ty) or pa.types.is_large_string(ty):
        assert kind[1] == "TEXT", (name, kind)
        assert cells == py, name
    elif pa.types.is_floating(ty):
        assert kind[1] == "FLOAT", (name, kind)
        want = [None if v is None else int(np.float64(v).view(np.int64)) for v in py]
        assert cells == want, name
    elif pa.types.is_integer(ty):
        assert kind[1] == "INT", (name, kind)
        assert cells == py, name
    else:
        raise AssertionError(f"{name}: no check for {ty}")


def readable_columns(schema):
    """Every top-level column except lists of lists (the engine reads one level of nesting)."""
    out = []
    for f in schema:
        if is_list(f.type) and is_list(f.type.value_type):
            continue
        out.append(f.name)
    return out


def lerobot_files():
    found = []
    for name in LEROBOT:
        for snap in sorted(glob.glob(str(HUB / f"datasets--lerobot--{name}" / "snapshots" / "*"))):
            for part in ("data", "meta"):
                found += sorted(glob.glob(f"{snap}/{part}/**/*.parquet", recursive=True))
    return found


# ── LeRobot: every data, episodes and tasks file in the cache ─────────────────────────────────────────────

def test_every_lerobot_file_equals_pyarrow(tool):
    files = lerobot_files()
    if not files:
        pytest.skip("no LeRobot v3 dataset in ~/.cache/huggingface/hub")
    by_cols = {}
    for f in files:
        by_cols.setdefault(tuple(readable_columns(pq.read_schema(f))), []).append(f)
    checked = 0
    vectors = 0
    for cols, group in by_cols.items():
        for k in range(0, len(group), 64):
            batch = group[k:k + 64]
            got, rc = run(tool, batch, list(cols))
            assert rc == 0, [v for v in got.values() if isinstance(v, str)][:3]
            for f in batch:
                kinds, rows = got[f]
                ref = pq.read_table(f, columns=list(cols))
                assert [c[0] for c in kinds] == list(cols), f
                assert len(rows) == ref.num_rows, f
                for j, name in enumerate(cols):
                    check_column(name, ref.column(name).combine_chunks(), kinds[j], [r[j] for r in rows])
                    vectors += kinds[j][1] == "VECTOR"
                checked += 1
    assert checked == len(files) and vectors > 0


def test_lerobot_state_and_action_read_as_vectors(tool):
    files = [f for f in lerobot_files() if "/data/" in f]
    if not files:
        pytest.skip("no LeRobot v3 dataset in ~/.cache/huggingface/hub")
    kinds, rows = read_one(tool, files[0])
    by = {k[0]: k for k in kinds}
    d = len(pq.read_table(files[0], columns=["action"]).column("action")[0].as_py())
    assert by["action"][1:] == ("VECTOR", 0, d) and by["observation.state"][1] == "VECTOR"


def test_a_list_of_lists_raises_naming_the_column(tool):
    eps = [f for f in lerobot_files() if "/meta/episodes/" in f and "so100" in f]
    if not eps:
        pytest.skip("no SO-100 dataset in the cache")
    refuses(tool, eps[0], "stats/observation.images.top/min", "list of lists")


def test_lerobot_tasks_list_reads_as_text(tool):
    eps = [f for f in lerobot_files() if "/meta/episodes/" in f and "so100" in f]
    if not eps:
        pytest.skip("no SO-100 dataset in the cache")
    kinds, rows = read_one(tool, eps[0], ["episode_index", "tasks", "length"])
    assert kinds[1][:2] == ("tasks", "TEXT")
    ref = pq.read_table(eps[0], columns=["tasks"]).column("tasks").to_pylist()
    assert [r[1] for r in rows] == [t[0] for t in ref]


# ── synthetic files: every leaf type, nulls, row groups, pages, encodings ─────────────────────────────────

LEAVES = [pa.float32(), pa.float64(), pa.int32(), pa.int64()]


def numbers(ty, n, d, rng):
    if pa.types.is_floating(ty):
        return (rng.standard_normal((n, d)) * 1000).astype(ty.to_pandas_dtype())
    big = 2 ** 40 if ty.bit_width == 64 else 2 ** 30
    return rng.integers(-big, big, size=(n, d)).astype(ty.to_pandas_dtype())


def list_array(vals, ty, form, null_every=0):
    rows = [None if null_every and i % null_every == 2 else vals[i].tolist() for i in range(len(vals))]
    if form == "fixed":
        return pa.array(rows, pa.list_(ty, vals.shape[1]))
    if form == "large":
        return pa.array(rows, pa.large_list(ty))
    return pa.array(rows, pa.list_(ty))


CASES = []
for _ty in LEAVES:
    for _form in ("list", "large", "fixed"):
        CASES.append(dict(ty=_ty, form=_form, n=300, d=7, null_every=0 if _form == "fixed" else 5, opts=dict(row_group_size=128)))
CASES += [
    dict(ty=pa.float64(), form="list", n=2000, d=3, null_every=9, opts=dict(data_page_size=256, write_batch_size=64)),
    dict(ty=pa.int64(), form="list", n=2000, d=5, null_every=4, opts=dict(data_page_version="2.0", compression="snappy", data_page_size=300)),
    dict(ty=pa.int32(), form="list", n=500, d=4, null_every=0, opts=dict(use_dictionary=False, compression="zstd")),
    dict(ty=pa.float64(), form="large", n=700, d=16, null_every=3, opts=dict(use_dictionary=False, row_group_size=100, data_page_size=512)),
    dict(ty=pa.float32(), form="list", n=1, d=1, null_every=0, opts=dict()),
    dict(ty=pa.int64(), form="list", n=0, d=4, null_every=0, opts=dict()),
]


def _id(c):
    return f"{c['ty']}-{c['form']}-n{c['n']}-d{c['d']}-null{c['null_every']}-" + "-".join(f"{k}{v}" for k, v in c["opts"].items())


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_lists_of_numbers_equal_pyarrow(tool, tmp_path, case):
    rng = np.random.default_rng(len(_id(case)))
    vals = numbers(case["ty"], case["n"], case["d"], rng)
    t = pa.table({"id": pa.array(range(case["n"]), pa.int64()),
                  "v": list_array(vals, case["ty"], case["form"], case["null_every"]),
                  "w": pa.array([f"w{i % 3}" for i in range(case["n"])], pa.string())})
    path = tmp_path / "l.parquet"
    pq.write_table(t, path, **case["opts"])
    kinds, rows = read_one(tool, path)
    if case["n"]:
        assert kinds[1] == ("v", "VECTOR", 0, case["d"])
    for j, name in enumerate(["id", "v", "w"]):
        check_column(name, t.column(name).combine_chunks(), kinds[j], [r[j] for r in rows])


ENCODINGS = [(ty, enc) for ty in LEAVES for enc in ["PLAIN", "BYTE_STREAM_SPLIT", "DELTA_BINARY_PACKED", "RLE_DICTIONARY"]
             if not (enc == "DELTA_BINARY_PACKED" and pa.types.is_floating(ty))]      # (Parquet's delta encoding is for integers)


@pytest.mark.parametrize("ty,enc", ENCODINGS, ids=lambda x: str(x))
def test_every_value_encoding(tool, tmp_path, ty, enc):
    rng = np.random.default_rng(3)
    vals = numbers(ty, 400, 6, rng)
    vals[::7] = vals[0]                                       # repeats, so a dictionary has something to share
    t = pa.table({"v": list_array(vals, ty, "list", null_every=6)})
    path = tmp_path / "e.parquet"
    if enc == "RLE_DICTIONARY":
        pq.write_table(t, path, use_dictionary=True, data_page_size=1000)
    else:
        pq.write_table(t, path, use_dictionary=False, column_encoding={"v.list.element": enc}, data_page_size=1000)
    md = pq.ParquetFile(path).metadata.row_group(0).column(0)
    assert enc in md.encodings, md.encodings
    kinds, rows = read_one(tool, path)
    check_column("v", t.column("v").combine_chunks(), kinds[0], [r[0] for r in rows])


def test_unsigned_and_extreme_integers(tool, tmp_path):
    big = np.array([[2 ** 24 + 1, -(2 ** 24) - 3, 2 ** 53 + 1, 2 ** 63 - 1, -(2 ** 63)]], dtype=np.int64).repeat(3, axis=0)
    u32 = np.array([[0, 2 ** 31, 2 ** 32 - 1]], dtype=np.uint32).repeat(2, axis=0)
    path = tmp_path / "i.parquet"
    pq.write_table(pa.table({"v": pa.array(big.tolist(), pa.list_(pa.int64()))}), path)
    kinds, rows = read_one(tool, path)
    assert [r[0] for r in rows] == [big[i].astype(np.float32).view(np.uint32).tolist() for i in range(3)]
    pq.write_table(pa.table({"u": pa.array(u32.tolist(), pa.list_(pa.uint32()))}), path)
    kinds, rows = read_one(tool, path)
    assert [r[0] for r in rows] == [u32[i].astype(np.float32).view(np.uint32).tolist() for i in range(2)]


def test_float64_special_values_round_like_numpy(tool, tmp_path):
    v = np.array([[np.nan, np.inf, -np.inf, -0.0, 1e-50, 3.4028235e38, -3.4028235e38, 1 / 3, 1e-310]], dtype=np.float64)
    path = tmp_path / "s.parquet"
    pq.write_table(pa.table({"v": pa.array(v.tolist(), pa.list_(pa.float64()))}), path)
    kinds, rows = read_one(tool, path)
    assert rows[0][0] == v[0].astype(np.float32).view(np.uint32).tolist()


def test_float64_past_float32_range_raises(tool, tmp_path):
    path = tmp_path / "o.parquet"
    pq.write_table(pa.table({"v": pa.array([[1.0, 2.0], [1e39, 0.0]], pa.list_(pa.float64()))}), path)
    refuses(tool, path, "column `v`", "row 1", "float32")


def test_rows_of_varying_length_name_the_first_offending_row(tool, tmp_path):
    rows = [[float(i), 1.0, 2.0] for i in range(2500)]
    rows[1234] = [1.0, 2.0]
    path = tmp_path / "vary.parquet"
    pq.write_table(pa.table({"v": pa.array(rows, pa.list_(pa.float32()))}), path, row_group_size=1000)
    refuses(tool, path, "column `v`", "row 1234", "2 values", "3")
    rows[1234] = [1.0, 2.0, 3.0]
    rows[0] = [7.0]
    pq.write_table(pa.table({"v": pa.array(rows, pa.list_(pa.float64()))}), path)
    refuses(tool, path, "column `v`", "row 1", "3 values", "1")


def test_empty_lists(tool, tmp_path):
    path = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"v": pa.array([[1.0, 2.0], [], [3.0, 4.0]], pa.list_(pa.float64()))}), path)
    refuses(tool, path, "column `v`", "row 1", "empty list")
    pq.write_table(pa.table({"v": pa.array([[], []], pa.list_(pa.int32()))}), path)
    refuses(tool, path, "column `v`", "row 0", "empty list")
    pq.write_table(pa.table({"v": pa.array([None, [], [1, 2]], pa.list_(pa.int32()))}), path)
    refuses(tool, path, "column `v`", "row 1", "empty list")


def test_null_rows_before_the_first_value_and_nulls_inside(tool, tmp_path):
    path = tmp_path / "n.parquet"
    t = pa.table({"v": pa.array([None, None, [1, 2, 3], None, [4, 5, 6]], pa.list_(pa.int64()))})
    pq.write_table(t, path)
    kinds, rows = read_one(tool, path)
    check_column("v", t.column("v").combine_chunks(), kinds[0], [r[0] for r in rows])
    pq.write_table(pa.table({"v": pa.array([[1.0, None], [3.0, 4.0]], pa.list_(pa.float64()))}), path)
    refuses(tool, path, "column `v`", "NULL value inside")


def test_lists_of_other_types_raise(tool, tmp_path):
    path = tmp_path / "o.parquet"
    for arr, words in [
        (pa.array([[True], [False]], pa.list_(pa.bool_())), ["column `l`", "BOOLEAN"]),
        (pa.array([[1], [2]], pa.list_(pa.date32())), ["column `l`", "DATE"]),
        (pa.array([[[1.0]], [[2.0]]], pa.list_(pa.list_(pa.float32()))), ["column `l`", "list of lists"]),
        (pa.array([[{"a": 1}]], pa.list_(pa.struct([("a", pa.int64())]))), ["column `l`"]),
        # F-227 review: these named the leaf (`element`) and called a timestamp "DATE values"
        (pa.array([[b"x"], [b"y"]], pa.list_(pa.binary())), ["column `l`", "list of BINARY"]),
        (pa.array([[np.float16(1.0)], [np.float16(2.0)]], pa.list_(pa.float16())), ["column `l`", "list of FLOAT16"]),
        (pa.array([[1], [2]], pa.list_(pa.timestamp("us"))), ["column `l`", "list of TIMESTAMP"]),
        (pa.array([[1], [2]], pa.list_(pa.time64("us"))), ["column `l`", "list of TIME"]),
    ]:
        pq.write_table(pa.table({"l": arr}), path)
        msg = refuses(tool, path, *words)
        assert "`element`" not in msg and "DATE" not in msg.replace("list of DATE", ""), msg


# ── lists of strings ─────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("opts", [dict(), dict(use_dictionary=False), dict(data_page_version="2.0", row_group_size=50, data_page_size=128)],
                         ids=["dict", "plain", "v2-pages"])
def test_one_string_lists_read_as_text(tool, tmp_path, opts):
    words = [None if i % 11 == 4 else [f"pick the {['red', 'blue', 'green'][i % 3]} cube ñ {i % 5}"] for i in range(400)]
    t = pa.table({"id": pa.array(range(400), pa.int64()), "tasks": pa.array(words, pa.list_(pa.string()))})
    path = tmp_path / "t.parquet"
    pq.write_table(t, path, **opts)
    kinds, rows = read_one(tool, path)
    assert kinds[1][:2] == ("tasks", "TEXT")
    check_column("tasks", t.column("tasks").combine_chunks(), kinds[1], [r[1] for r in rows])


def test_string_lists_of_other_lengths_raise(tool, tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"tasks": pa.array([["a"], ["b", "c"], ["d"]], pa.list_(pa.string()))}), path)
    refuses(tool, path, "column `tasks`", "row 1", "2 strings", "exactly one")
    pq.write_table(pa.table({"tasks": pa.array([["a"], []], pa.list_(pa.string()))}), path)
    refuses(tool, path, "column `tasks`", "row 1", "empty list")
    pq.write_table(pa.table({"tasks": pa.array([["a"], [None]], pa.list_(pa.string()))}), path)
    refuses(tool, path, "column `tasks`", "row 1", "NULL")


# ── projection, the writer, malformed files ──────────────────────────────────────────────────────────────

def test_reading_only_some_columns(tool, tmp_path):
    t = pa.table({"a": pa.array([1, 2, 3], pa.int64()),
                  "deep": pa.array([[[1.0]], [[2.0]], [[3.0]]], pa.list_(pa.list_(pa.float64()))),
                  "s": pa.array([{"x": 1, "y": "u"}] * 3, pa.struct([("x", pa.int64()), ("y", pa.string())])),
                  "v": pa.array([[1.0, 2.0]] * 3, pa.list_(pa.float64())),
                  "w": pa.array(["p", "q", "r"])})
    path = tmp_path / "p.parquet"
    pq.write_table(t, path)
    kinds, rows = read_one(tool, path, ["w", "v", "a"])          # (the file's order, whatever the order asked)
    assert [k[0] for k in kinds] == ["a", "v", "w"]
    assert rows[2][0] == 3 and rows[2][2] == "r"
    refuses(tool, path, "column `nope`", "not found", columns=["a", "nope"])
    refuses(tool, path, "column `deep`", columns=["deep"])


def test_the_writer_writes_a_read_list_back_as_float32_vectors(tmp_path, tool):
    copier = tmp_path / "pq_copy"
    subprocess.run(["bash", str(ROOT / "scripts/mojo_build.sh"), str(ROOT / "mojo/tools/pq_copy.mojo"), str(copier)], check=True, capture_output=True)
    vals = np.random.default_rng(1).standard_normal((50, 4))
    t = pa.table({"v": pa.array(vals.tolist(), pa.list_(pa.float64())),
                  "tasks": pa.array([[f"t{i % 3}"] for i in range(50)], pa.list_(pa.string()))})
    src = tmp_path / "src.parquet"
    out = tmp_path / "out.parquet"
    pq.write_table(t, src)
    subprocess.run([str(copier), str(src), str(out)], check=True, capture_output=True)
    back = pq.read_table(out)
    ty = back.schema.field("v").type
    assert pa.types.is_fixed_size_list(ty) and ty.list_size == 4 and ty.value_type == pa.float32()
    got = np.asarray(back.column("v").combine_chunks().flatten()).reshape(50, 4)
    assert got.view(np.uint32).tolist() == vals.astype(np.float32).view(np.uint32).tolist()
    assert back.column("tasks").to_pylist() == [f"t{i % 3}" for i in range(50)]


def _page_ranges(path):
    """(start, end) of every data page body in the file (where corruption is interesting)."""
    md = pq.ParquetFile(path).metadata
    out = []
    for g in range(md.num_row_groups):
        for c in range(md.num_columns):
            cc = md.row_group(g).column(c)
            start = cc.dictionary_page_offset or cc.data_page_offset
            out.append((start, start + cc.total_compressed_size))
    return out


@pytest.mark.parametrize("ty", [pa.float64(), pa.int32()], ids=str)
def test_corrupt_list_pages_raise_and_never_crash(tool, tmp_path, ty):
    """Bytes flipped anywhere in the column chunks of a list column (levels, values, headers): the reader raises or reads, the
    process never dies of a signal (`run` asserts the exit code), whatever the levels claim."""
    rng = np.random.default_rng(11)
    vals = numbers(ty, 300, 5, rng)
    t = pa.table({"v": list_array(vals, ty, "list", null_every=7)})
    good = tmp_path / "good.parquet"
    pq.write_table(t, good, use_dictionary=False, compression="none", row_group_size=100, data_page_size=200)
    raw = bytearray(good.read_bytes())
    ranges = _page_ranges(good)
    files = []
    for k in range(240):
        b = bytearray(raw)
        lo, hi = ranges[k % len(ranges)]
        for _ in range(1 + k % 4):
            at = int(rng.integers(lo, hi))
            b[at] = int(rng.integers(0, 256)) if k % 3 else b[at] ^ 0xFF
        p = tmp_path / f"bad{k}.parquet"
        p.write_bytes(bytes(b))
        files.append(p)
    for cut in (len(raw) // 3, len(raw) // 2, len(raw) - 9):          # truncated files (footer gone or inside a page)
        p = tmp_path / f"cut{cut}.parquet"
        p.write_bytes(bytes(raw[:cut]) + raw[-8:])
        files.append(p)
    got, _ = run(tool, files)
    assert len(got) == len(files)
    assert sum(isinstance(v, str) for v in got.values()) > 0
