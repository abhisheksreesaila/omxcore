"""F-241: the Arrow C stream import (`omx_result_from_arrow_stream`, mojo/omxcore/arrowc.mojo `import_stream`): the reader
plugins' path into the engine.

- every column kind the export side handles comes in from pyarrow-made streams, with NULLs, over many batches and sliced
  batches (array offsets), and back out equal: INT (int8 .. int64, uint8 .. uint64, null), FLOAT (float32, float64), BOOL,
  DATE (date32, date64), DECIMAL (narrow and wide), TEXT (utf8, large_utf8, dictionaries of either over any index, a new
  dictionary each batch), VECTOR (fixed_size_list<float32 | float64>, list / large_list of constant length);
- what the engine does not hold is refused as UnsupportedError naming the column (list<int64>, a struct, a uint64 past
  int64, no columns), and a list column whose rows change width as FormatError;
- malformed streams are refused (FormatError, PluginError), never read and never crash: wrong n_buffers / n_children, a
  negative length, a child shorter than its batch, offsets going down or past their child, a dictionary index outside
  its dictionary, text that is not UTF-8, a null_count without a bitmap, a schema without a release callback, a released
  stream, missing callbacks, get_next failing (its get_last_error in the message); the stream is released exactly once on
  every path.
Runs in both environments.
"""
import ctypes as C
import datetime
import decimal

import numpy as np
import pyarrow as pa
import pytest

from capi_common import build_lib


@pytest.fixture(scope="module")
def lib():
    build_lib()
    from omxcore.robot import _lib
    if not _lib.has_readers():
        pytest.fail("the library has no omx_result_from_arrow_stream (rebuild: scripts/build_robot_capi.sh)")
    return _lib


def roundtrip(lib, data):
    with lib.result_from_arrow(data) as r:
        return r.to_arrow()


def test_every_kind_with_nulls_over_many_batches(lib):
    n = 23
    rng = np.random.default_rng(7)
    mask = rng.random(n) < 0.25
    ints = rng.integers(-100, 100, n)
    words = ["alpha", "beta", "γάμμα", "", "delta"]
    text = [None if m else words[i % len(words)] for i, m in enumerate(mask)]
    vec = rng.normal(size=(n, 3)).astype(np.float32)
    dec = [None if m else decimal.Decimal(int(x)).scaleb(-2) for x, m in zip(ints * 1001, mask)]
    big = [None if m else decimal.Decimal(10 ** 30 + i).scaleb(-4) for i, m in enumerate(mask)]
    days = [None if m else datetime.date(2020, 1, 1) + datetime.timedelta(days=int(x)) for x, m in zip(ints, mask)]
    cols = {}
    for t in (pa.int8(), pa.int16(), pa.int32(), pa.int64(), pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64()):
        v = np.abs(ints) if pa.types.is_unsigned_integer(t) else ints
        cols[str(t)] = pa.array(v, t, mask=mask)
    cols["f32"] = pa.array(rng.normal(size=n).astype(np.float32), pa.float32(), mask=mask)
    cols["f64"] = pa.array(rng.normal(size=n), pa.float64(), mask=mask)
    cols["bool"] = pa.array(ints > 0, pa.bool_(), mask=mask)
    cols["date32"] = pa.array(days, pa.date32())
    cols["date64"] = pa.array(days, pa.date64())
    cols["dec"] = pa.array(dec, pa.decimal128(12, 2))
    cols["wide"] = pa.array(big, pa.decimal128(38, 4))
    cols["utf8"] = pa.array(text, pa.string())
    cols["large_utf8"] = pa.array(text, pa.large_string())
    cols["dict8"] = pa.array(text, pa.string()).dictionary_encode().cast(pa.dictionary(pa.int8(), pa.string()))
    cols["dict_large"] = pa.array(text, pa.large_string()).dictionary_encode()
    cols["fsl32"] = pa.FixedSizeListArray.from_arrays(pa.array(vec.reshape(-1)), 3, mask=pa.array(mask))
    cols["fsl64"] = pa.FixedSizeListArray.from_arrays(pa.array(vec.reshape(-1).astype(np.float64)), 3, mask=pa.array(mask))
    cols["list32"] = pa.array([None if m else v.tolist() for v, m in zip(vec, mask)], pa.list_(pa.float32()))
    cols["large_list64"] = pa.array([None if m else v.tolist() for v, m in zip(vec, mask)], pa.large_list(pa.float64()))
    cols["null"] = pa.nulls(n)
    t = pa.table(cols)
    batches = t.to_batches(max_chunksize=5)                          # 5 batches
    sliced = pa.Table.from_batches([b for b in batches]).slice(3, 17)  # batches with array offsets
    for src in (pa.Table.from_batches(batches), sliced):
        got = roundtrip(lib, src)
        assert got.num_rows == src.num_rows and got.column_names == src.column_names
        for name in src.column_names:
            want, have = src.column(name), got.column(name)
            if name.startswith(("int", "uint")):
                assert have.type == pa.int64() and have.to_pylist() == want.cast(pa.int64()).to_pylist(), name
            elif name in ("f32", "f64"):
                assert have.type == pa.float64() and have.to_pylist() == want.cast(pa.float64()).to_pylist(), name
            elif name == "bool":
                assert have.to_pylist() == want.to_pylist()
            elif name.startswith("date"):
                assert have.type == pa.date32() and have.to_pylist() == want.cast(pa.date32()).to_pylist(), name
            elif name in ("dec", "wide"):
                assert have.to_pylist() == want.to_pylist(), name
            elif name in ("utf8", "large_utf8", "dict8", "dict_large"):
                assert pa.types.is_dictionary(have.type)
                assert have.cast(pa.string()).to_pylist() == want.cast(pa.string()).to_pylist(), name
            elif name == "null":
                assert have.type == pa.int64() and have.null_count == src.num_rows
            else:
                assert have.type == pa.list_(pa.float32(), 3), (name, have.type)
                exp = [None if x is None else np.float32(x).tolist() for x in want.to_pylist()]
                assert have.to_pylist() == exp, name


def test_a_new_dictionary_each_batch(lib):
    b1 = pa.record_batch({"t": pa.array(["x", "y", "x"]).dictionary_encode()})
    b2 = pa.record_batch({"t": pa.array(["z", None, "x"]).dictionary_encode()})
    got = roundtrip(lib, pa.Table.from_batches([b1, b2]))
    assert got.column("t").cast(pa.string()).to_pylist() == ["x", "y", "x", "z", None, "x"]


def test_an_empty_stream_and_an_export_round_trip(lib):
    got = roundtrip(lib, pa.table({"a": pa.array([], pa.int64()), "v": pa.array([], pa.list_(pa.float32()))}))
    assert got.num_rows == 0 and got.column_names == ["a", "v"]
    t = pa.table({"e": [1, 2, 3], "s": ["a", "b", None], "v": pa.FixedSizeListArray.from_arrays(pa.array(np.arange(6, dtype=np.float32)), 2)})
    once = roundtrip(lib, t)
    twice = roundtrip(lib, once)                                      # the engine's own export, imported again
    assert twice.column("e").to_pylist() == [1, 2, 3]
    assert twice.column("s").cast(pa.string()).to_pylist() == ["a", "b", None]
    assert twice.column("v").to_pylist() == t.column("v").to_pylist()


@pytest.mark.parametrize("data, word", [
    (pa.table({"l": pa.array([[1, 2]], pa.list_(pa.int64()))}), "list of `l`"),
    (pa.table({"s": pa.array([{"a": 1}])}), "`+s`"),
    (pa.table({"u": pa.array([2 ** 63], pa.uint64())}), "past int64"),
    (pa.table({"h": pa.array([1.0], pa.float16())}), "`e`"),
    (pa.table({"d": pa.array([decimal.Decimal("1.5")], pa.decimal128(30, 20))}), "scale 20"),
])
def test_what_the_engine_does_not_hold_is_unsupported(lib, data, word):
    from omxcore.robot.errors import UnsupportedError
    with pytest.raises(UnsupportedError) as ei:
        roundtrip(lib, data)
    assert word in str(ei.value), str(ei.value)


def test_no_columns_is_unsupported(lib):
    from omxcore.robot.errors import UnsupportedError
    with pytest.raises(UnsupportedError, match="no columns"):
        roundtrip(lib, pa.table({}))


def test_a_list_column_of_two_widths_is_refused(lib):
    from omxcore.robot.errors import FormatError
    with pytest.raises(FormatError, match="one width"):
        roundtrip(lib, pa.table({"v": pa.array([[1.0, 2.0], [1.0]], pa.list_(pa.float32()))}))
    with pytest.raises(FormatError, match="NULL inside a vector"):
        roundtrip(lib, pa.table({"v": pa.array([[1.0, None]], pa.list_(pa.float32()))}))


# ---- malformed streams, built from a real pyarrow stream with one field tampered with ------------------------------------

class ArrowSchema(C.Structure):
    pass


class ArrowArray(C.Structure):
    pass


ArrowSchema._fields_ = [("format", C.c_void_p), ("name", C.c_void_p), ("metadata", C.c_void_p), ("flags", C.c_int64),
                        ("n_children", C.c_int64), ("children", C.c_void_p), ("dictionary", C.c_void_p),
                        ("release", C.c_void_p), ("private_data", C.c_void_p)]
ArrowArray._fields_ = [("length", C.c_int64), ("null_count", C.c_int64), ("offset", C.c_int64), ("n_buffers", C.c_int64),
                       ("n_children", C.c_int64), ("buffers", C.c_void_p), ("children", C.c_void_p),
                       ("dictionary", C.c_void_p), ("release", C.c_void_p), ("private_data", C.c_void_p)]


class ArrowArrayStream(C.Structure):
    _fields_ = [("get_schema", C.c_void_p), ("get_next", C.c_void_p), ("get_last_error", C.c_void_p),
                ("release", C.c_void_p), ("private_data", C.c_void_p)]


GET = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p)
LAST = C.CFUNCTYPE(C.c_void_p, C.c_void_p)
RELEASE = C.CFUNCTYPE(None, C.c_void_p)


class Tampered:
    """An ArrowArrayStream over a real pyarrow one; `schema_hook(schema)` / `array_hook(array, keep)` change what goes out
    (keep: a list to hold ctypes buffers alive), and every changed field is put back before pyarrow's own release runs."""

    def __init__(self, table, schema_hook=None, array_hook=None, fail_next=None):
        self.real = ArrowArrayStream()
        table.to_reader()._export_to_c(C.addressof(self.real))
        self.schema_hook, self.array_hook, self.fail_next = schema_hook, array_hook, fail_next
        self.keep, self.restore, self.released, self.err = [], [], 0, C.create_string_buffer(b"disk on fire")
        self.cb = [GET(self._schema), GET(self._next), LAST(lambda s: C.addressof(self.err)), RELEASE(self._release)]
        self.st = ArrowArrayStream(C.cast(self.cb[0], C.c_void_p), C.cast(self.cb[1], C.c_void_p), C.cast(self.cb[2], C.c_void_p),
                                   C.cast(self.cb[3], C.c_void_p), None)

    def set(self, struct, field, value):
        old = getattr(struct, field)
        self.restore.append((struct, field, old))
        setattr(struct, field, value)

    def _wrap_release(self, struct):
        """pyarrow's release reads n_children / children / dictionary: put every changed field back before it runs."""
        if not struct.release:
            return
        orig = struct.release
        mine = self.restore
        self.restore = []

        def release(addr):
            for st, field, old in reversed(mine):
                setattr(st, field, old)
            mine.clear()
            RELEASE(orig)(addr)
        cb = RELEASE(release)
        self.keep.append(cb)
        struct.release = C.cast(cb, C.c_void_p).value

    def _schema(self, _st, out):
        rc = GET(self.real.get_schema)(C.addressof(self.real), out)
        if rc == 0 and self.schema_hook:
            s = ArrowSchema.from_address(out)
            self.schema_hook(self, s)
            self._wrap_release(s)
        return rc

    def _next(self, _st, out):
        if self.fail_next:
            return self.fail_next
        rc = GET(self.real.get_next)(C.addressof(self.real), out)
        a = ArrowArray.from_address(out)
        if rc == 0 and a.release and self.array_hook:
            self.array_hook(self, a)
            self._wrap_release(a)
        return rc

    def _release(self, _st):
        self.released += 1
        for struct, field, old in reversed(self.restore):
            setattr(struct, field, old)
        self.restore.clear()
        RELEASE(self.real.release)(C.addressof(self.real))

    def child(self, a, i):
        return ArrowArray.from_address(C.cast(a.children, C.POINTER(C.c_void_p))[i])

    def buffers(self, a, values):
        arr = (C.c_void_p * len(values))(*values)
        self.keep.append(arr)
        self.set(a, "buffers", C.addressof(arr))


def run_stream(lib, ts):
    r = C.c_void_p()
    status = lib.lib().omx_result_from_arrow_stream(C.addressof(ts.st), C.byref(r))
    if status == 0:
        lib.Result(r).close()
    return status


def _bad_offsets(ts, a):
    c = ts.child(a, 0)
    offs = np.array([0, 3, 1, 4], np.int32)
    ts.keep.append(offs)
    old = C.cast(c.buffers, C.POINTER(C.c_void_p))
    ts.buffers(c, [old[0], offs.ctypes.data, old[2]])


def _past_child(ts, a):
    c = ts.child(a, 0)
    offs = np.array([0, 2, 4, 400], np.int32)
    ts.keep.append(offs)
    old = C.cast(c.buffers, C.POINTER(C.c_void_p))
    ts.buffers(c, [old[0], offs.ctypes.data])


def _bad_index(ts, a):
    c = ts.child(a, 0)
    idx = np.array([0, 1, 9], np.int32)
    ts.keep.append(idx)
    old = C.cast(c.buffers, C.POINTER(C.c_void_p))
    ts.buffers(c, [old[0], idx.ctypes.data])


def _bad_utf8(ts, a):
    c = ts.child(a, 0)
    data = np.frombuffer(b"ab\xff\xfeg", np.uint8).copy()
    ts.keep.append(data)
    old = C.cast(c.buffers, C.POINTER(C.c_void_p))
    ts.buffers(c, [old[0], old[1], data.ctypes.data])


def _nulls_without_bitmap(ts, a):
    c = ts.child(a, 0)
    old = C.cast(c.buffers, C.POINTER(C.c_void_p))
    ts.buffers(c, [None, old[1]])
    ts.set(c, "null_count", 2)


TEXT = pa.table({"s": ["abc", "d", "efg"]})
INTS = pa.table({"i": pa.array([1, 2, 3], pa.int64())})
LISTS = pa.table({"v": pa.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], pa.list_(pa.float32()))})
DICT = pa.table({"s": pa.array(["a", "b", "a"]).dictionary_encode()})


@pytest.mark.parametrize("table, hook, word", [
    (INTS, lambda ts, a: ts.set(ts.child(a, 0), "n_buffers", 1), "n_buffers is 1"),
    (INTS, lambda ts, a: ts.set(a, "n_buffers", 3), "n_buffers is 3"),
    (INTS, lambda ts, a: ts.set(ts.child(a, 0), "n_children", 2), "n_children is 2"),
    (INTS, lambda ts, a: ts.set(a, "length", -1), "out of range"),
    (INTS, lambda ts, a: ts.set(ts.child(a, 0), "length", 2), "shorter than the 3 rows"),
    (INTS, lambda ts, a: ts.set(ts.child(a, 0), "null_count", 7), "null_count 7"),
    (INTS, _nulls_without_bitmap, "no validity bitmap"),
    (TEXT, _bad_offsets, "offsets go down"),
    (TEXT, _bad_utf8, "not UTF-8"),
    (LISTS, _past_child, "past its 6 values"),
    (DICT, _bad_index, "outside its dictionary"),
    (DICT, lambda ts, a: ts.set(ts.child(a, 0), "dictionary", None), "array is NULL"),
    (INTS, lambda ts, a: ts.set(a, "children", None), "children array is NULL"),
])
def test_a_malformed_batch_is_refused_and_the_stream_released(lib, table, hook, word):
    ts = Tampered(table, array_hook=hook)
    status = run_stream(lib, ts)
    msg = lib.lib().omx_last_error().decode()
    assert status == -6, (status, msg)                     # OMX_E_FORMAT
    assert word in msg, msg
    assert ts.released == 1


def test_a_malformed_schema_is_refused(lib):
    ts = Tampered(INTS, schema_hook=lambda t, s: t.set(s, "n_children", -4))
    assert run_stream(lib, ts) == -6 and ts.released == 1

    def no_release(t, s):
        RELEASE(s.release)(C.addressof(s))                 # (freed here: the engine cannot free a schema without a release)
        s.release = None
    ts = Tampered(INTS, schema_hook=no_release)
    assert run_stream(lib, ts) == -6
    assert "without a release callback" in lib.lib().omx_last_error().decode() and ts.released == 1


def test_producer_failures_are_plugin_errors(lib):
    ts = Tampered(INTS, fail_next=5)                       # EIO from get_next: its get_last_error in the message
    assert run_stream(lib, ts) == -11
    assert "get_next failed (5): disk on fire" in lib.lib().omx_last_error().decode() and ts.released == 1
    ts = Tampered(INTS)
    ts.st.get_next = None
    assert run_stream(lib, ts) == -11 and ts.released == 1


def test_a_released_or_null_stream_is_refused(lib):
    ts = Tampered(INTS)
    ts.st.release = None
    assert run_stream(lib, ts) == -6 and "released" in lib.lib().omx_last_error().decode()
    RELEASE(ts.real.release)(C.addressof(ts.real))
    r = C.c_void_p()
    assert lib.lib().omx_result_from_arrow_stream(None, C.byref(r)) == -1
    ts = Tampered(INTS)
    assert lib.lib().omx_result_from_arrow_stream(C.addressof(ts.st), None) == -1 and ts.released == 1
