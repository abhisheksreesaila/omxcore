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


def text_column(tool, path, column):
    """`read_parquet_text`'s words (None: a NULL row), or its refusal."""
    p = subprocess.run([str(tool), "--text", column, str(path)], capture_output=True, text=True)
    lines = [json.loads(x) for x in p.stdout.splitlines()]
    if "error" in lines[0]:
        assert p.returncode == 1
        return lines[0]["error"]
    assert p.returncode == 0 and [c[:2] for c in lines[0]["columns"]] == [[column, "TEXT"]] and lines[0]["rows"] == len(lines) - 1, lines[0]
    return [r[0] for r in lines[1:]]


@pytest.mark.parametrize("kind", ["list", "large_list"])
@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_read_parquet_text_gives_a_row_with_no_string_as_null(tool, tmp_path, kind, version):
    """F-312: a NULL list, an empty list and a list of one NULL are NULL rows; `read_parquet` refuses the same column. Pages and row groups
    end anywhere among them."""
    rng = np.random.default_rng(5)
    rows = [[None, [], [None], ["put the cube away"], ["b"], [""]][int(k)] for k in rng.integers(0, 6, 3000)]
    ty = (pa.list_ if kind == "list" else pa.large_list)(pa.string())
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"n": list(range(3000)), "deep": [[[1]]] * 3000, "tasks": pa.array(rows, ty)}), path,
                   row_group_size=701, data_page_size=64, write_batch_size=16, data_page_version=version)
    assert text_column(tool, path, "tasks") == [r[0] if r else None for r in rows]
    refuses(tool, path, "column `tasks`", columns=["tasks"])


@pytest.mark.parametrize("bad, says", [([["a"], ["b", "c"]], "row 1 holds 2 strings"), ([["a", None]], "row 0 holds 2 strings"),
                                       ([[None, "a"]], "row 0 holds 2 strings"), ([[None, None]], "row 0 holds 2 strings"),
                                       ([[], ["a", "b", "c"]], "row 1 holds 3 strings")])
def test_read_parquet_text_refuses_several_strings_in_a_row(tool, tmp_path, bad, says):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"tasks": pa.array(bad, pa.list_(pa.string()))}), path)
    assert says in text_column(tool, path, "tasks")


def test_read_parquet_text_refuses_what_is_no_list_of_strings(tool, tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"s": ["a"], "v": pa.array([[1.0]], pa.list_(pa.float32()))}), path)
    assert "`s` is not a list of strings" in text_column(tool, path, "s")
    assert "`v` is not a list of strings" in text_column(tool, path, "v")
    assert "`nope` not found" in text_column(tool, path, "nope")


def column_ranges(tool, path, columns):
    p = subprocess.run([str(tool), "--ranges", ",".join(columns), str(path)], capture_output=True, text=True)
    got = json.loads(p.stdout)
    assert p.returncode == (1 if "error" in got else 0), p.stderr[-800:]                  # a signal is a crash, never a refusal
    return got


def test_the_column_ranges_are_all_a_read_of_those_columns_needs(tool, tmp_path):
    """F-312: a file with only the ranges, its first 4 bytes and its footer in place (zeros elsewhere) reads those columns the same."""
    rng = np.random.default_rng(6)
    n = 5000
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": rng.integers(0, 9, n), "deep": [[[1]]] * n, "s": pa.array([{"x": 1, "y": 2.0}] * n), "w": [f"w{i % 40}" for i in range(n)],
                             "v": pa.array(rng.random((n, 3)).tolist(), pa.list_(pa.float32())), "big": rng.random(n)}), path, row_group_size=1200)
    raw = path.read_bytes()
    footer_at = len(raw) - 8 - int.from_bytes(raw[-8:-4], "little")
    for columns in (["w"], ["v", "a"], ["s"], ["a", "w", "v", "not there"]):
        got = column_ranges(tool, path, columns)
        assert got["row_groups"] == 5 and len(got["ranges"]) == 5 * (2 if columns == ["s"] else len(set(columns) - {"not there"}))      # (a struct of two leaves)
        md = pq.ParquetFile(path).metadata
        want = sorted((c.dictionary_page_offset or c.data_page_offset, (c.dictionary_page_offset or c.data_page_offset) + c.total_compressed_size)
                      for g in range(5) for c in map(md.row_group(g).column, range(md.num_columns)) if c.path_in_schema.split(".")[0] in columns)
        assert sorted(map(tuple, got["ranges"])) == want
        part = bytearray(len(raw))
        part[:4], part[footer_at:] = raw[:4], raw[footer_at:]
        for lo, hi in got["ranges"]:
            part[lo:hi] = raw[lo:hi]
        sparse = tmp_path / "sparse.parquet"
        sparse.write_bytes(bytes(part))
        there = [c for c in columns if c != "not there"]
        if there == ["s"]:                                    # (the engine reads no struct; pyarrow does)
            assert pq.read_table(sparse, columns=there).equals(pq.read_table(path, columns=there))
            continue
        assert read_one(tool, sparse, there) == read_one(tool, path, there)
    assert column_ranges(tool, path, ["not there"])["ranges"] == []


def test_a_range_outside_the_file_is_refused(tool, tmp_path):
    """The same footer behind fewer bytes: a chunk would end past where the footer starts."""
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": np.random.default_rng(7).random(2000)}), path)
    raw = path.read_bytes()
    footer_at = len(raw) - 8 - int.from_bytes(raw[-8:-4], "little")
    cut = tmp_path / "cut.parquet"
    cut.write_bytes(raw[:100] + raw[footer_at:])
    assert "outside the file" in column_ranges(tool, cut, ["a"])["error"]


@pytest.mark.parametrize("rows", [[], [[]], [None] * 40, [[None], [], None] * 700], ids=["no-rows", "one-empty", "all-null", "all-without"])
@pytest.mark.parametrize("dictionary", [True, False])
def test_read_parquet_text_without_a_word(tool, tmp_path, rows, dictionary):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"tasks": pa.array(rows, pa.list_(pa.string()))}), path, use_dictionary=dictionary, row_group_size=500)
    assert text_column(tool, path, "tasks") == [None] * len(rows)


def test_read_parquet_text_on_plain_pages(tool, tmp_path):
    rows = [[f"task {i}"] if i % 3 else [None, [], [None]][i // 3 % 3] for i in range(2000)]
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"tasks": pa.array(rows, pa.list_(pa.string()))}), path, use_dictionary=False, row_group_size=333, data_page_size=100, write_batch_size=8)
    assert text_column(tool, path, "tasks") == [r[0] if r else None for r in rows]


def _patched_levels(path, rows, which, n, reps, **kw):
    """Writes `rows`, then sets the repetition levels of its page number `which` (`n` entries, one bit each)."""
    pq.write_table(pa.table({"tasks": pa.array(rows, pa.list_(pa.string()))}), path, use_dictionary=False, compression="none", write_statistics=False, **kw)
    raw = bytearray(path.read_bytes())
    at = -1
    for _ in range(which + 1):
        at = raw.index(b"\x02\0\0\0" + bytes([n << 1, 0]), at + 1)     # 2 bytes of levels: a run of n zeros
    raw[at + 4:at + 6] = bytes([3, reps])                      # one bit-packed group of 8
    path.write_bytes(bytes(raw))


@pytest.mark.parametrize("first", [None, []], ids=["null", "empty"])
def test_an_entry_after_a_null_or_empty_list_is_refused(tool, tmp_path, first):
    """A damaged page said a row that began NULL or empty goes on with "evil": the word went into the next row."""
    path = tmp_path / "t.parquet"
    _patched_levels(path, [first, ["evil"], []], 0, 3, 0b010)
    assert "goes on past its first entry" in text_column(tool, path, "tasks")
    refuses(tool, path, "goes on past its first entry")


def test_a_row_does_not_go_on_in_the_next_row_group(tool, tmp_path):
    path = tmp_path / "t.parquet"
    rows = [["a"], ["b"], ["evil"], ["c"]]
    _patched_levels(path, rows, 1, 2, 0b01, row_group_size=2)
    assert "starts inside a row" in text_column(tool, path, "tasks")
    refuses(tool, path, "starts inside a row")


# A footer written by hand (Thrift's compact protocol), for what no writer writes.
def _uv(n):
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    return bytes(out + bytes([n]))


def _struct(*fields):
    """(field id, type, bytes) in order of their ids."""
    out, last = b"", 0
    for fid, ty, body in fields:
        out, last = out + bytes([(fid - last) << 4 | ty]) + body, fid
    return out + b"\0"


def _int(fid, n, ty=5):
    return fid, ty, _uv((n << 1 ^ n >> 63) & (1 << 64) - 1)


def _text(fid, s):
    return fid, 8, _uv(len(s)) + s.encode()


def _list(fid, ty, items):
    return fid, 9, (bytes([len(items) << 4 | ty]) if len(items) < 15 else bytes([0xF0 | ty]) + _uv(len(items))) + b"".join(items)


SCHEMA = [_struct(_text(4, "root"), _int(5, 1)), _struct(_int(3, 1), _text(4, "tasks"), _int(5, 1), _int(6, 3)),
          _struct(_int(3, 2), _text(4, "list"), _int(5, 1)), _struct(_int(1, 6), _int(3, 1), _text(4, "element"), _int(6, 0))]


def _chunk(values=1, size=10, at=4):
    return _struct(_int(2, 0, 6), (3, 12, _struct(_int(1, 6), _list(2, 5, []), _list(3, 8, []), _int(4, 0), _int(5, values, 6), _int(6, size, 6),
                                                    _int(7, size, 6), _int(9, at, 6))))


def _file(path, groups, schema=SCHEMA, body=b"PAR1" + b"\0" * 100):
    """`groups`: (rows, [chunks]) each."""
    footer = _struct(_int(1, 1), _list(2, 12, schema), _int(3, 0, 6),
                     _list(4, 12, [_struct(_list(1, 12, chunks), _int(2, 0, 6), _int(3, rows, 6)) for rows, chunks in groups]))
    path.write_bytes(body + footer + len(footer).to_bytes(4, "little") + b"PAR1")
    return path


BIG = 2**63 - 1


@pytest.mark.parametrize("groups, more, says", [
    ([(1, [_chunk(size=-5)])], {}, "outside the file"),
    ([(1, [_chunk(size=0)])], {}, "outside the file"),
    ([(1, [_chunk(values=-1)])], {}, "outside the file"),
    ([(1, [_chunk(at=3)])], {}, "outside the file"),
    ([(1, [_chunk(at=-BIG)])], {}, "outside the file"),
    ([(1, [_chunk(at=BIG)])], {}, "outside the file"),
    ([(1, [_chunk(size=BIG)])], {}, "outside the file"),
    ([(1, [_chunk(size=101)])], {}, "outside the file"),
    ([(1, [])], {}, "0 column chunks, the schema 1"),
    ([(1, [_chunk(), _chunk()])], {}, "2 column chunks, the schema 1"),
    ([], {"schema": []}, "schema is empty"),
    ([(1, [_chunk()])], {"body": b""}, "first 4 bytes"),
])
def test_ranges_of_a_hostile_footer_are_refused(tool, tmp_path, groups, more, says):
    assert says in column_ranges(tool, _file(tmp_path / "t.parquet", groups, **more), ["tasks"])["error"]


def test_ranges_of_a_footer_written_by_hand(tool, tmp_path):
    """The hand-written footer is a good one when nothing is wrong with it (so the refusals above are about what they say)."""
    got = column_ranges(tool, _file(tmp_path / "t.parquet", [(1, [_chunk()]), (1, [_chunk(size=100)]), (0, [_chunk(values=0, size=0, at=0)])]), ["tasks"])
    assert got["row_groups"] == 3 and got["ranges"] == [[4, 14], [4, 104]]


def test_many_row_groups_over_one_page_are_refused_before_any_is_read(tool, tmp_path):
    """Each row group claims a third of the memory: together they do not fit."""
    third = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 8 // 3
    path = _file(tmp_path / "t.parquet", [(third, [_chunk(values=third)])] * 5)
    assert "more than this machine's memory" in text_column(tool, path, "tasks")


def test_a_damaged_footer_never_crashes_the_ranges(tool, tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": list(range(50)), "tasks": pa.array([["x"]] * 50, pa.list_(pa.string()))}), path, row_group_size=20)
    raw = path.read_bytes()
    n = int.from_bytes(raw[-8:-4], "little")
    rng = np.random.default_rng(12)
    refused = 0
    for k in range(150):
        b = bytearray(raw)
        for _ in range(1 + k % 3):
            b[int(rng.integers(len(raw) - 8 - n, len(raw) - 8))] = int(rng.integers(0, 256))
        bad = tmp_path / "bad.parquet"
        bad.write_bytes(bytes(b))
        got = column_ranges(tool, bad, ["a", "tasks"])
        refused += "error" in got
        assert all(4 <= lo < hi <= len(raw) - 8 - n for lo, hi in got.get("ranges", []))
    assert refused > 10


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
