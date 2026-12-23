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
  every path;
- lengths past the buffers (F-241b): a stream claiming more than 2^31 rows, or rows x the bytes a row takes in the engine past
  the import budget (half the host's memory, at most 16 GiB), is refused before a value is read, for every column kind, a
  relabelled null column and a relabelled dictionary too.
- one running total a stream (F-241c): NULL rows of a list<float> VECTOR count their dim zeros (the F-241b review's 550 KB
  stream that needed 18.4 GB and aborted the process, both in one batch and with the width arriving in a later batch), run
  under an address-space limit in a subprocess so a regression fails the test instead of the machine; text, vector and row
  bytes of every batch add up against one budget (OMXCORE_IMPORT_BUDGET lowers it for the test), repeated words count once.
- F-241d: a new word counts its real cost (2 x its bytes + 192: distinct short words under an address-space limit are refused,
  never an abort); each column is allocated once for the stream's rows (the batches are held until the stream ends).
- F-247: each batch is copied and released on arrival (the columns regrow, handing old pages back), so the peak is the engine's
  columns and one batch; a batch counts each buffer to its reach (offset + length), so a slice counts the array it slices;
  offset slices over many batches, A/B/A dictionaries, an in-memory table at ~9.5 bytes a row, pq.iter_batches in a tight budget.
- F-247b: a dictionary is held until another comes (told by its addresses), so a shared one costs a batch its rows only, with
  or without NULL entries.
- F-247c: it is held by keeping the batch that brought it unreleased (not by moving the dictionary out: a producer may free
  a dictionary's buffers with its parent), shared by dictionary columns by reference count and released once on every path;
  hand-built arena producers (tests/arrow_arenas.py) read each batch's own words, a producer rewriting a kept batch's
  offsets is refused (never read past what was checked), an already-released dictionary is refused, and string_view (`vu`)
  columns and dictionaries (Polars' native export) import cleanly (V1-003).
Runs in both environments.
"""
import ctypes as C
import datetime
import decimal
import os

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


@pytest.mark.parametrize("text", [pa.string(), pa.large_string()])
def test_a_dictionary_of_empty_words_may_have_no_text_buffer(lib, text):
    """F-288: Arrow lets a buffer of 0 bytes be NULL. Two batches, so the dictionary held from the first is compared with the second's."""
    def no_text(ts, a):
        d = ArrowArray.from_address(ts.child(a, 0).dictionary)
        ts.buffers(d, [*(C.c_void_p * 3).from_address(d.buffers)[:2], None])
    col = pa.chunked_array([pa.DictionaryArray.from_arrays(pa.array([0, None, 0], pa.int32()), pa.array([""], text)) for _ in range(2)])
    ts = Tampered(pa.table({"t": col}), array_hook=no_text)
    r = C.c_void_p()
    status = lib.lib().omx_result_from_arrow_stream(C.addressof(ts.st), C.byref(r))
    assert status == 0, lib.lib().omx_last_error().decode()
    res = lib.Result(r)
    try:
        assert pa.table(res)["t"].to_pylist() == ["", None, "", "", None, ""]
    finally:
        res.close()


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


# ---- F-241b: lengths past the buffers: the row cap and the memory budget, before any value is read ----------------------

def _relabel(length):
    """Every array of the batch (the struct, each column, a list's or dictionary's own) claims `length` rows over its real buffers."""
    def hook(ts, a):
        ts.set(a, "length", length)
        for i in range(a.n_children):
            ts.set(ts.child(a, i), "length", length)
    return hook


KINDS = {
    "null": pa.table({"n": pa.nulls(3)}),
    "int": INTS,
    "uint32": pa.table({"u": pa.array([1, 2, 3], pa.uint32())}),
    "float64": pa.table({"f": pa.array([1.0, 2.0, 3.0])}),
    "float32": pa.table({"f": pa.array([1.0, 2.0, 3.0], pa.float32())}),
    "bool": pa.table({"b": pa.array([True, False, True])}),
    "date32": pa.table({"d": pa.array([datetime.date(2020, 1, d) for d in (1, 2, 3)])}),
    "decimal": pa.table({"d": pa.array([decimal.Decimal("1.5")] * 3, pa.decimal128(10, 2))}),
    "utf8": TEXT,
    "dict": DICT,
    "fsl": pa.table({"v": pa.FixedSizeListArray.from_arrays(pa.array(np.arange(6, dtype=np.float32)), 2)}),
    "list": LISTS,
}


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("length, word", [(2 ** 31 - 1, "more than the import's budget"), (2 ** 31 + 1, "more than 2147483648 rows"),
                                          (2 ** 40, "more than 2147483648 rows")])
def test_a_huge_length_over_tiny_buffers_is_refused_before_a_value_is_read(lib, kind, length, word):
    """3 real rows relabelled: refused (FormatError) by the row cap or by rows x the bytes a row takes against the budget (half
    the host's memory, at most 16 GiB: 2^31 - 1 rows of the smallest column, 9 bytes, are past it on any host), never read."""
    ts = Tampered(KINDS[kind], array_hook=_relabel(length))
    status = run_stream(lib, ts)
    msg = lib.lib().omx_last_error().decode()
    assert status == -6, (kind, status, msg)
    assert word in msg, msg
    assert ts.released == 1


def test_a_relabelled_null_column_takes_no_memory(lib):
    """The F-241 review's case: a 3-row null column relabelled 2^26 rows imported in 1.2 s and added ~520 MB; 2^26 rows of one null
    column (600 MB) are within the budget and do import, but a relabelling past the budget is refused at once, before a row is added."""
    import resource
    import time
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    ts = Tampered(pa.table({"a": pa.nulls(3), "b": pa.nulls(3)}), array_hook=_relabel(2 ** 31 - 1))
    assert run_stream(lib, ts) == -6 and ts.released == 1
    assert "more than the import's budget" in lib.lib().omx_last_error().decode()
    assert time.perf_counter() - t0 < 1.0
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before < 100_000     # KB: nothing was pushed


def test_the_budget_names_the_sizes(lib):
    ts = Tampered(INTS, array_hook=_relabel(2 ** 31 - 1))
    run_stream(lib, ts)
    msg = lib.lib().omx_last_error().decode()
    assert "2147483647 rows of 1 columns" in msg and " GiB (" in msg and "lengths past their buffers" in msg, msg
    assert " GB" not in msg, msg                                  # F-241c: GiB throughout, next to "16 GiB"


@pytest.mark.parametrize("length, word", [(2 ** 31 + 1, "words (at most 2147483648)"), (2 ** 31 - 1, "more than the import's budget")])
def test_a_dictionary_relabelled_huge_is_refused(lib, length, word):
    def hook(ts, a):
        ts.set(ArrowArray.from_address(ts.child(a, 0).dictionary), "length", length)
    ts = Tampered(DICT, array_hook=hook)
    assert run_stream(lib, ts) == -6 and ts.released == 1
    assert word in lib.lib().omx_last_error().decode(), lib.lib().omx_last_error().decode()


# ---- F-241c: one running total a stream, NULL vector rows included ---------------------------------------------------

_VEC_NULLS = r"""
import resource, sys
import numpy as np, pyarrow as pa
resource.setrlimit(resource.RLIMIT_AS, (12_000_000_000, 12_000_000_000))      # a regression aborts this child, not the machine
from omxcore.robot import _lib
nulls, dim, split = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "split"
vals = pa.array(np.zeros(dim, np.float32))
if not split:     # one batch: row 0 holds dim values, then `nulls` NULL rows of none
    offs = np.zeros(nulls + 2, np.int32); offs[1:] = dim
    mask = np.ones(nulls + 1, bool); mask[0] = False
    t = pa.table({"v": pa.ListArray.from_arrays(pa.array(offs), vals, mask=pa.array(mask))})
else:             # batch 1 all NULL (no width yet), batch 2 the first real row: the earlier rows would be widened
    b1 = pa.ListArray.from_arrays(pa.array(np.zeros(nulls + 1, np.int32)), pa.array([], pa.float32()), mask=pa.array(np.ones(nulls, bool)))
    b2 = pa.ListArray.from_arrays(pa.array([0, dim], pa.int32()), vals)
    schema = pa.schema([("v", pa.list_(pa.float32()))])
    t = pa.Table.from_batches([pa.record_batch([b1], schema=schema), pa.record_batch([b2], schema=schema)])
try:
    with _lib.result_from_arrow(t) as r:
        print("IMPORTED", r.to_arrow().num_rows)
except Exception as e:
    print("REFUSED", type(e).__name__, getattr(e, "status", None), str(e))
"""


def _shim():
    import omxcore
    from pathlib import Path
    return str(Path(omxcore.__path__[0]).parent)


@pytest.mark.parametrize("split", ["one", "split"])
def test_null_vector_rows_count_their_zeros_against_the_budget(lib, split):
    """The F-241b review's repro: one 65,536-float row and 70,000 NULL rows (550 KB from the producer) are 18.4 GB in the engine
    (every NULL row holds 65,536 zeros), past the budget (16 GiB at most): refused at once, before the zeros are allocated.
    Under F-241b it aborted the process (`alloc failed`, SIGILL) under this address-space limit."""
    import os
    import subprocess
    import sys
    import time
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-c", _VEC_NULLS, "70000", "65536", split], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, PYTHONPATH=_shim()))
    assert p.returncode == 0, (p.returncode, p.stdout[-2000:], p.stderr[-3000:])
    out = p.stdout.strip().splitlines()[-1]
    assert out.startswith("REFUSED FormatError -6"), out
    assert "more than the import's budget" in out, out
    assert ("70000 NULL rows before its first vector" if split == "split" else "70001 rows of 65536-float vectors") in out, out
    assert time.perf_counter() - t0 < 60


def test_null_vector_rows_within_the_budget_import_as_nulls(lib):
    """The same shapes, small: NULL rows before and after the first vector come back NULL, the real row whole."""
    b1 = pa.ListArray.from_arrays(pa.array([0, 0, 0], pa.int32()), pa.array([], pa.float32()), mask=pa.array([True, True]))
    b2 = pa.ListArray.from_arrays(pa.array([0, 3, 3], pa.int32()), pa.array([1.0, 2.0, 3.0], pa.float32()), mask=pa.array([False, True]))
    schema = pa.schema([("v", pa.list_(pa.float32()))])
    t = pa.Table.from_batches([pa.record_batch([b1], schema=schema), pa.record_batch([b2], schema=schema)])
    got = roundtrip(lib, t).column("v").to_pylist()
    assert got[:2] == [None, None] and got[3] is None and list(got[2]) == [1.0, 2.0, 3.0], got


def _text_batches(n_batches, words_a_batch, size, distinct=True):
    schema = pa.schema([("w", pa.string())])
    out = []
    for b in range(n_batches):
        words = [(f"{b:04d}{i:04d}" if distinct else "same").ljust(size, "x") for i in range(words_a_batch)]
        out.append(pa.record_batch([pa.array(words)], schema=schema))
    return pa.Table.from_batches(out, schema=schema)


def test_text_bytes_add_up_over_batches_against_one_budget(lib, monkeypatch):
    """10 batches of 100 distinct 1,000-byte words: each batch (~0.2 MB counted) fits a 1 MB budget alone, the stream does not.
    F-241b checked text per batch only, so this imported."""
    t = _text_batches(10, 100, 1000)
    assert roundtrip(lib, t).num_rows == 1000                     # the real budget: imports
    monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", str(1 << 20))
    with pytest.raises(Exception) as ei:
        roundtrip(lib, t)
    assert type(ei.value).__name__ == "FormatError", ei.value
    msg = str(ei.value)
    assert "column `w`'s " in msg and "more than the import's budget of 0.0 GiB (1048576 bytes) (lowered by OMXCORE_IMPORT_BUDGET)" in msg, msg
    assert "in all (the engine's columns and the batch being copied)" in msg and "(half this machine's memory" not in msg, msg  # F-247
    # the same rows of one repeated word keep one word: they fit
    assert roundtrip(lib, _text_batches(10, 100, 1000, distinct=False)).num_rows == 1000


def test_rows_vectors_and_text_share_the_one_budget(lib, monkeypatch):
    """Columns that each fit the budget alone (F-241b checked each against the whole budget) are refused together."""
    n = 20_000
    t = pa.table({"i": pa.array(np.arange(n)),                                                      # 9 bytes a row: 180 KB
                  "v": pa.FixedSizeListArray.from_arrays(pa.array(np.zeros(n * 8, np.float32)), 8),  # 32 + 9 a row: 820 KB
                  "w": pa.array([f"{i:08d}" for i in range(n)])})                                   # 9 + 2 * 8 + 192 a row: 4.34 MB
    assert roundtrip(lib, t).num_rows == n
    monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", str(5_000_000))                                # F-241d: a word's real cost
    for col in ("i", "v", "w"):
        assert roundtrip(lib, t.select([col])).num_rows == n, col           # each alone fits
    with pytest.raises(Exception, match="more than the import's budget"):
        roundtrip(lib, t)


_WORDS_UNDER_LIMIT = r"""
import resource, sys
import numpy as np, pyarrow as pa
from omxcore.robot import _lib
n, room = int(sys.argv[1]), int(sys.argv[2])
per = n // 16
batches = [pa.record_batch([pa.array(np.char.zfill(np.arange(b * per, (b + 1) * per).astype(str), 8).astype(object), pa.string())],
                           names=["w"]) for b in range(16)]
with _lib.result_from_arrow(pa.table({"w": ["warm"]})):           # the runtime up before the limit is measured
    pass
vm = int([l for l in open("/proc/self/status") if l.startswith("VmSize")][0].split()[1]) * 1024
resource.setrlimit(resource.RLIMIT_AS, (vm + room, vm + room))    # `room` more than now: a regression aborts this child only
try:
    with _lib.result_from_arrow(pa.RecordBatchReader.from_batches(batches[0].schema, iter(batches))) as r:
        print("IMPORTED", r.to_arrow().num_rows)
except Exception as e:
    print("REFUSED", type(e).__name__, str(e))
"""


def test_unique_short_words_are_counted_at_their_real_cost(lib):
    """The F-241c re-review's repro, scaled down: 6M distinct 8-byte words were counted 41 bytes each (246 MB, inside a 256 MiB
    budget) but take ~200 in the engine (1.2 GB), so under an address-space limit of 768 MB more the import aborted the process
    (`alloc failed`, SIGILL). Each word now counts 2 x 8 + 192 bytes: refused cleanly, before the limit is reached."""
    import os
    import subprocess
    import sys
    p = subprocess.run([sys.executable, "-c", _WORDS_UNDER_LIMIT, "6000000", str(768 << 20)], capture_output=True, text=True,
                       timeout=300, env=dict(os.environ, PYTHONPATH=_shim(), OMXCORE_IMPORT_BUDGET=str(256 << 20)))
    assert p.returncode == 0, (p.returncode, p.stdout[-2000:], p.stderr[-3000:])
    out = p.stdout.strip().splitlines()[-1]
    assert out.startswith("REFUSED FormatError"), out
    assert "new word of 8 bytes" in out and "more than the import's budget" in out, out


_PEAK = r"""
import gc, sys
import numpy as np, pyarrow as pa
from omxcore.robot import _lib
kind, per = sys.argv[1], int(sys.argv[2])
def st(k):
    return int([l for l in open("/proc/self/status") if l.startswith(k)][0].split()[1]) * 1024
if kind == "int":
    batches = [pa.record_batch([pa.array(np.arange(b * per, (b + 1) * per, dtype=np.int64))], names=["i"]) for b in range(16)]
else:
    batches = [pa.record_batch([pa.FixedSizeListArray.from_arrays(pa.array(np.ones(per * 768, np.float32)), 768)], names=["v"])
               for b in range(16)]
with _lib.result_from_arrow(pa.table({"w": [1]})):
    pass
gc.collect()
base = st("VmRSS")
open("/proc/self/clear_refs", "w").write("5")                     # VmHWM from here
r = _lib.result_from_arrow(pa.RecordBatchReader.from_batches(batches[0].schema, iter(batches)))
print(st("VmHWM") - base)
"""


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="Linux: the peak is read from /proc")
@pytest.mark.parametrize("kind, per, counted", [("int", 2_000_000, 16 * 2_000_000 * 9),
                                                ("vector", 10_000, 16 * 10_000 * (9 + 768 * 4))])
def test_a_stream_of_batches_peaks_at_what_it_counts(lib, kind, per, counted):
    """F-241d (the re-review's item 2): 16 batches grew each column by doubling, and the allocator keeps every freed buffer, so
    50M int64 rows peaked at 1.4x what was counted (768-float vectors 1.65x). The batches are now held until the stream ends
    and each column allocated once: the peak (this child's RSS high-water during the import) is within 5% of the count."""
    import subprocess
    import sys
    p = subprocess.run([sys.executable, "-c", _PEAK, kind, str(per)], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, PYTHONPATH=_shim()))
    assert p.returncode == 0, (p.returncode, p.stdout[-2000:], p.stderr[-3000:])
    peak = int(p.stdout.strip().splitlines()[-1])
    assert peak <= counted * 1.05, (kind, peak, counted, peak / counted)


@pytest.mark.parametrize("value", ["garbage", "-5", str(1 << 62)])
def test_an_import_budget_variable_that_is_not_a_lower_budget_is_ignored(lib, monkeypatch, value):
    monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", value)
    assert roundtrip(lib, _text_batches(2, 10, 100)).num_rows == 20
    ts = Tampered(INTS, array_hook=_relabel(2 ** 31 - 1))                    # and a huge one does not lift the real budget
    assert run_stream(lib, ts) == -6


def test_the_dictionary_message_counts_its_bytes_not_its_offset(lib, monkeypatch):
    """F-241c nit: the dictionary refusal printed its last offset (an absolute position) as its byte count."""
    sliced = pa.DictionaryArray.from_arrays(pa.array([0, 1], pa.int32()), pa.array(["z" * 5000, "b" * 300, "c" * 300]).slice(1))
    monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", "5000")     # F-241e: the batch's 3 arrays (4,736 bytes held) fit, its 600 text bytes do not
    with pytest.raises(Exception) as ei:
        roundtrip(lib, pa.table({"d": sliced}))
    msg = str(ei.value)
    assert "dictionary's 600 text bytes" in msg, msg


# ---- F-241e: each held batch counts its buffers; each batch is checked as it arrives ------------------------------------

_HELD_PEAK = r"""
import os, sys
import numpy as np, pyarrow as pa, pyarrow.compute as pc
from omxcore.robot import _lib
per, nb = int(sys.argv[1]), int(sys.argv[2])
def st(k):
    return int([l for l in open("/proc/self/status") if l.startswith(k)][0].split()[1]) * 1024
SRC = pa.array(np.arange(per, dtype=np.int64))
def batches():          # an ordinary producer: each batch made in pyarrow's pool when pulled, freed when released (its
    for b in range(nb):  # mimalloc pool keeps freed memory resident, as a glibc heap does)
        yield pa.record_batch([pc.add(SRC, b * per)], names=["i"])
with _lib.result_from_arrow(pa.table({"w": [1]})):
    pass
base = st("VmRSS")
open("/proc/self/clear_refs", "w").write("5")
try:
    with _lib.result_from_arrow(pa.RecordBatchReader.from_batches(pa.schema([("i", pa.int64())]), batches())) as r:
        print("IMPORTED", r.to_arrow().num_rows, st("VmHWM") - base)
except Exception as e:
    print("REFUSED", type(e).__name__, str(e))
"""


def _held_peak(budget=None, per=250_000, nb=16):
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=_shim())
    env.pop("OMXCORE_IMPORT_BUDGET", None)
    if budget is not None:
        env["OMXCORE_IMPORT_BUDGET"] = str(budget)
    p = subprocess.run([sys.executable, "-c", _HELD_PEAK, str(per), str(nb)], capture_output=True, text=True, timeout=300, env=env)
    assert p.returncode == 0, (p.returncode, p.stdout[-2000:], p.stderr[-3000:])
    return p.stdout.strip().splitlines()[-1]


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="Linux: the peak is read from /proc")
def test_a_stream_of_pool_batches_imports_under_no_budget_below_its_real_peak(lib):
    """4M int64 rows from a generator of pyarrow-pool batches, 16 of them. F-241d held every batch until the stream ended and
    counted only the engine's 9 bytes a row: 36 MB counted, ~68 MB peak, so a 50 MB budget imported below the real peak (the
    F-241d re-review's MUST-FIX). Since F-247 each batch is copied and released on arrival, so the peak is the engine's
    columns and one batch, under 50 MB; 50 MB imports, a budget 3% under the measured peak is refused (peak <= counted)
    and twice the peak imports."""
    rows = 16 * 250_000
    old_count = rows * 9 + 16 * 128
    out = _held_peak()
    assert out.startswith("IMPORTED " + str(rows)), out
    peak = int(out.split()[2])
    assert peak < 50_000_000, (peak, old_count)                  # F-247: engine (32 MB of values) + one 2 MB batch, was ~68 MB
    assert _held_peak(50_000_000).startswith("IMPORTED"), peak
    out = _held_peak(int(peak * 0.97))
    assert out.startswith("REFUSED FormatError"), (peak, out)     # peak <= counted
    assert _held_peak(2 * peak).startswith("IMPORTED"), peak


class _Counted(Tampered):
    """A Tampered stream that counts its get_next calls and each batch's releases; `hook` tampers with the `bad_at`-th batch."""

    def __init__(self, table, bad_at, hook):
        self.calls, self.batch_released = 0, []

        def array_hook(ts, a):
            if self.calls == bad_at:
                hook(ts, a)
        super().__init__(table, array_hook=array_hook)

    def _next(self, st, out):
        self.calls += 1
        rc = super()._next(st, out)
        a = ArrowArray.from_address(out)
        if rc == 0 and a.release:
            k = len(self.batch_released)
            self.batch_released.append(0)
            orig = a.release

            def release(addr, k=k, orig=orig):
                self.batch_released[k] += 1
                RELEASE(orig)(addr)
            cb = RELEASE(release)
            self.keep.append(cb)
            a.release = C.cast(cb, C.c_void_p).value
        return rc


def _bad_utf8_7(ts, a):
    c = ts.child(a, 0)
    data = np.frombuffer(b"ab\xffdefg", np.uint8).copy()           # "abc", "d", "efg" with a byte that is never UTF-8
    ts.keep.append(data)
    old = C.cast(c.buffers, C.POINTER(C.c_void_p))
    ts.buffers(c, [old[0], old[1], data.ctypes.data])


@pytest.mark.parametrize("table, hook, word", [(TEXT, _bad_utf8_7, "not UTF-8"), (TEXT, _bad_offsets, "offsets go down"),
                                               (DICT, _bad_index, "outside its dictionary"), (LISTS, _past_child, "past its 6 values"),
                                               (INTS, lambda ts, a: ts.set(ts.child(a, 0), "n_buffers", 1), "n_buffers is 1")])
def test_a_bad_batch_stops_the_pull_where_it_is(lib, table, hook, word):
    """The F-241d re-review's SHOULD-FIX: a malformed batch 7 of 20 was refused only after all 20 were pulled. Each batch is now
    checked whole as it arrives: the pull stops at 7 (7 get_next calls), each of the 7 released exactly once, the stream once."""
    src = pa.Table.from_batches(table.to_batches() * 20)
    good = _Counted(src, None, hook)
    assert run_stream(lib, good) == 0
    assert good.calls == 21 and good.batch_released == [1] * 20 and good.released == 1
    ts = _Counted(src, 7, hook)
    status = run_stream(lib, ts)
    msg = lib.lib().omx_last_error().decode()
    assert status == -6 and word in msg, (status, msg)
    assert ts.calls == 7, ts.calls
    assert ts.batch_released == [1] * 7 and ts.released == 1, (ts.batch_released, ts.released)


def test_batches_sharing_a_dictionary_count_it_once(lib, monkeypatch):
    """pyarrow's batches of one table share their dictionary: it is counted (and checked) once, not once a batch."""
    words = pa.array([f"{i:06d}".ljust(200, "x") for i in range(2000)])                 # a 400 KB dictionary
    t = pa.Table.from_batches(pa.table({"d": pa.DictionaryArray.from_arrays(pa.array(np.arange(2000) % 2000, pa.int32()), words)})
                              .to_batches(max_chunksize=100))                        # 20 batches, one dictionary
    assert len(t.to_batches()) == 20
    monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", str(3 << 20))                         # one dictionary + its 2000 words fit, 20 would not
    assert roundtrip(lib, t).num_rows == 2000


# ---- F-247: each batch copied on arrival; a batch counts what its buffers reach --------------------------------------------

@pytest.mark.parametrize("kind", ["int", "text"])
def test_a_slice_counts_its_reach_into_the_buffer_it_slices(lib, monkeypatch, kind):
    """A batch that is 1,000 rows at the end of a much larger array states only offset + length; each of its buffers is counted
    from its start to the end of its rows, so it counts the larger array it slices (8 MB of int64 / 2.2 MB of text and offsets),
    not its own 1,000 rows (F-241e counted 8 KB / 11 KB, and a 1 MB budget imported). Imported, its values are the slice's."""
    if kind == "int":
        big = pa.array(np.arange(1_000_000, dtype=np.int64))
        fits, refused, word = 16 << 20, 4 << 20, "values (with validity) in batch 1"
    else:
        big = pa.array(np.char.zfill(np.arange(200_000).astype("U7"), 7), pa.string())   # 1.4 MB of words, 0.8 MB of offsets
        fits, refused, word = 8 << 20, 1 << 20, "text bytes (with offsets and validity) in batch 1"
    part = big.slice(len(big) - 1000, 1000)
    t = pa.Table.from_batches([pa.record_batch([part], names=["c"])])
    assert t.column("c").chunk(0).offset == len(big) - 1000                         # exported as a slice, not a copy
    monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", str(refused))
    with pytest.raises(Exception) as ei:
        roundtrip(lib, t)
    assert type(ei.value).__name__ == "FormatError" and word in str(ei.value), ei.value
    monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", str(fits))
    got = roundtrip(lib, t).column("c")
    want = pa.chunked_array([part])
    assert (got.cast(pa.string()) if kind == "text" else got).to_pylist() == want.to_pylist()


def test_offset_slices_over_many_batches_come_back_equal(lib):
    """Every batch a slice at its own offset (int with NULLs, text, a dictionary, vectors, a list): copied on arrival, each row
    is read from offset + row, batch after batch."""
    n = 5000
    ints = pa.array([None if i % 7 == 0 else i for i in range(n)], pa.int64())
    words = pa.array([None if i % 5 == 0 else f"w{i % 300}" for i in range(n)])
    vec = pa.FixedSizeListArray.from_arrays(pa.array(np.arange(n * 4, dtype=np.float32)), 4)
    lst = pa.ListArray.from_arrays(pa.array(np.arange(n + 1, dtype=np.int32) * 2), pa.array(np.arange(n * 2, dtype=np.float32)))
    full = pa.table({"i": ints, "w": words, "d": words.dictionary_encode(), "v": vec, "l": lst})
    batches = [full.slice(k, 317).to_batches()[0] for k in range(13, n - 317, 389)]
    assert all(b.column(0).offset > 0 for b in batches)
    t = pa.Table.from_batches(batches)
    got = roundtrip(lib, t)
    assert got.column("i").to_pylist() == t.column("i").to_pylist()
    assert got.column("w").cast(pa.string()).to_pylist() == t.column("w").to_pylist()
    assert got.column("d").cast(pa.string()).to_pylist() == t.column("d").cast(pa.string()).to_pylist()
    assert got.column("v").to_pylist() == t.column("v").to_pylist()
    assert [list(x) for x in got.column("l").to_pylist()] == [list(x) for x in t.column("l").to_pylist()]


def test_dictionaries_alternating_a_b_a(lib):
    """Batches whose dictionary goes A, B, A, B (two dictionaries; pyarrow hands the same buffers again for A): each batch is
    checked and remapped against its own dictionary, as no batch is kept to pin the last one's addresses."""
    a = pa.array(["x", "y", "z"])
    b = pa.array(["z", "q"])
    da = pa.DictionaryArray.from_arrays(pa.array([0, 1, 2, 0], pa.int8()), a)
    db = pa.DictionaryArray.from_arrays(pa.array([1, 0, None, 1], pa.int8()), b)
    schema = pa.schema([("d", da.type)])
    t = pa.Table.from_batches([pa.record_batch([x], schema=schema) for x in (da, db, da, db, da)])
    got = roundtrip(lib, t).column("d").cast(pa.string()).to_pylist()
    assert got == ["x", "y", "z", "x", "q", "z", None, "q"] * 2 + ["x", "y", "z", "x"]


def test_an_in_memory_table_counts_about_9_bytes_a_row(lib, monkeypatch):
    """An in-memory int64 table (its batches alive anyway) counts the engine's 9 bytes a row, the one batch being copied and
    the column's last 2 MB huge page: 3M rows in 16 batches fit 27 MB + 4 MB (F-241e counted ~17 a row, 51 MB, as it held
    every batch) and not 27 MB (the 9 bytes a row alone). The columns grow by regrowing past GROW_PIECE (4 MB): the values come back equal."""
    rows, nb = 3_000_000, 16
    per = rows // nb
    t = pa.Table.from_batches([pa.record_batch([pa.array(np.arange(b * per, (b + 1) * per, dtype=np.int64))], names=["i"])
                               for b in range(nb)])
    monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", str(rows * 9 + (4 << 20)))
    got = roundtrip(lib, t).column("i")
    assert np.array_equal(got.to_numpy(), np.arange(rows - rows % nb, dtype=np.int64))
    monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", str(rows * 9))
    with pytest.raises(Exception, match="more than the import's budget"):
        roundtrip(lib, t)


_PQ_PEAK = r"""
import io, os, sys
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from omxcore.robot import _lib
def st(k):
    return int([l for l in open("/proc/self/status") if l.startswith(k)][0].split()[1]) * 1024
b = io.BytesIO(); pq.write_table(pa.table({"i": np.arange(10)}), b, compression="zstd"); b.seek(0)
_ = list(pq.ParquetFile(b).iter_batches())                          # the reader's own start-up before the baseline
with _lib.result_from_arrow(pa.table({"w": [1]})):
    pass
f = pq.ParquetFile(sys.argv[1])
rd = pa.RecordBatchReader.from_batches(f.schema_arrow, f.iter_batches(batch_size=65536))
base = st("VmRSS")
open("/proc/self/clear_refs", "w").write("5")
if len(sys.argv) > 2:                                               # the reader alone: drained, each batch dropped before the next
    n = 0
    while True:
        try:
            b = rd.read_next_batch()
        except StopIteration:
            break
        n += b.num_rows
        del b
    print("DRAINED", n, st("VmHWM") - base)
    sys.exit()
try:
    with _lib.result_from_arrow(rd) as r:
        print("IMPORTED", r.to_arrow().num_rows, st("VmHWM") - base)
except Exception as e:
    print("REFUSED", type(e).__name__, str(e))
"""


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="Linux: the peak is read from /proc")
def test_parquet_iter_batches_imports_under_a_tight_budget(lib, tmp_path):
    """The F-241e re-review's pyarrow Parquet case: 4M int64 rows in 1M-row zstd groups through ParquetFile.iter_batches. Each
    batch is released before the next is pulled, so the import fits the engine's 9 bytes a row and 4 MB (F-241e held every
    batch and counted ~17 a row), and is refused at the 9 bytes alone. The real peak is at most that count plus the reader's
    own peak drained alone (its column chunk, pages and pool: memory no batch states, which the count cannot see)."""
    import subprocess
    import sys
    import pyarrow.parquet as pq
    rows = 4_000_000
    path = tmp_path / "ints.parquet"
    pq.write_table(pa.table({"i": np.arange(rows, dtype=np.int64)}), path, row_group_size=1_000_000, compression="zstd")

    def child(budget=None, alone=False):
        env = dict(os.environ, PYTHONPATH=_shim())
        env.pop("OMXCORE_IMPORT_BUDGET", None)
        if budget is not None:
            env["OMXCORE_IMPORT_BUDGET"] = str(budget)
        p = subprocess.run([sys.executable, "-c", _PQ_PEAK, str(path)] + (["alone"] if alone else []), capture_output=True,
                           text=True, timeout=300, env=env)
        assert p.returncode == 0, (p.returncode, p.stdout[-2000:], p.stderr[-3000:])
        return p.stdout.strip().splitlines()[-1]

    budget = rows * 9 + (4 << 20)
    out = child(budget)
    assert out.startswith("IMPORTED " + str(rows)), out
    peak = int(out.split()[2])
    reader = int(child(alone=True).split()[2])
    assert rows * 8 <= peak <= budget + reader, (peak, budget, reader)
    assert child(rows * 9).startswith("REFUSED FormatError")          # the engine's own 9 bytes a row leave no room


# ---- F-247b: a dictionary shared by batches is held (moved out of its batch) until a batch brings another ------------------

def _dict_table(words, nb, rows=1000, nulls=False):
    """`nb` batches of `rows` indices over one dictionary of `words` words (its last entry NULL when `nulls`)."""
    w = pa.array(np.char.add("w", np.char.zfill(np.arange(words).astype("U9"), 9)), pa.string())
    if nulls:
        w = pa.array(w.to_pylist()[:-1] + [None])
    idx = pa.array(np.arange(rows, dtype=np.int32) * 7919 % words, pa.int32())
    b = pa.record_batch([pa.DictionaryArray.from_arrays(idx, w)], names=["d"])
    return pa.Table.from_batches([b] * nb)


def _best(lib, t, k=3):
    import time
    best = 1e9
    for _ in range(k):
        t0 = time.perf_counter()
        with lib.result_from_arrow(t):
            pass
        best = min(best, time.perf_counter() - t0)
    return best


@pytest.mark.parametrize("nulls", [False, True])
def test_a_shared_dictionary_costs_the_same_each_batch_with_or_without_null_entries(lib, nulls):
    """The F-247 re-review: a dictionary with a NULL entry was checked again with every batch (100k words x 1,000 batches 0.14 ->
    1.22 s) and one without was compared byte for byte (2M words x 500 batches 0.18 -> 1.44 s). The dictionary is now moved out
    of the first batch and held, its remap with it, so a batch handing the same one costs its rows only: 10x the batches over
    a 400k-word dictionary take well under 10x the time (was ~9x: the whole dictionary each batch). NULL entries stay NULL."""
    few, many = _dict_table(400_000, 20, nulls=nulls), _dict_table(400_000, 200, nulls=nulls)
    got = roundtrip(lib, few).column("d").cast(pa.string())
    assert got.to_pylist() == few.column("d").cast(pa.string()).to_pylist()
    t_few, t_many = _best(lib, few), _best(lib, many)
    assert t_many < 4 * t_few, (t_few, t_many)


def test_a_dictionary_with_null_entries_over_batches_a_b_a(lib):
    """Dictionaries A (a NULL entry), B, A again, B again, and a copy of A at other addresses: each batch's indices read its own
    dictionary; a NULL entry is a NULL row in every batch that uses it."""
    a = pa.array(["x", None, "z"])
    b = pa.array(["z", "q"])
    a2 = pa.array(["x", None, "z"])                                     # A's words in new buffers: compared, then held as A
    da = pa.DictionaryArray.from_arrays(pa.array([0, 1, 2, 1], pa.int8()), a)
    db = pa.DictionaryArray.from_arrays(pa.array([1, 0, None, 1], pa.int8()), b)
    da2 = pa.DictionaryArray.from_arrays(pa.array([2, 1, 0, 0], pa.int8()), a2)
    schema = pa.schema([("d", da.type)])
    t = pa.Table.from_batches([pa.record_batch([x], schema=schema) for x in (da, da, db, da, da2, da2, db)])
    got = roundtrip(lib, t).column("d").cast(pa.string()).to_pylist()
    assert got == t.column("d").cast(pa.string()).to_pylist()
    assert got[:4] == ["x", None, "z", None] and got[16:20] == ["z", None, "x", "x"]


class _DictCounted(_Counted):
    """A _Counted stream that also counts each batch's dictionary releases (column 0): released with its batch (kept while its
    dictionary is held, F-247c), each must be released exactly once."""

    def __init__(self, source, bad_at=None, hook=None):
        self.dict_released = []
        super().__init__(source, bad_at, hook)

    def _next(self, st, out):
        rc = super()._next(st, out)
        a = ArrowArray.from_address(out)
        if rc == 0 and a.release:
            d = ArrowArray.from_address(self.child(a, 0).dictionary)
            k = len(self.dict_released)
            self.dict_released.append(0)
            orig = d.release

            def release(addr, k=k, orig=orig):
                self.dict_released[k] += 1
                RELEASE(orig)(addr)
            cb = RELEASE(release)
            self.keep.append(cb)
            d.release = C.cast(cb, C.c_void_p).value
        return rc


class _Reader:
    def __init__(self, reader):
        self.reader = reader

    def to_reader(self):
        return self.reader


def _bad_index_1000(ts, a):
    c = ts.child(a, 0)
    idx = np.zeros(1000, np.int32)
    idx[500] = 1 << 30
    ts.keep.append(idx)
    old = C.cast(c.buffers, C.POINTER(C.c_void_p))
    ts.buffers(c, [old[0], idx.ctypes.data])


@pytest.mark.parametrize("path", ["end", "producer_error", "interrupt", "malformed", "budget"])
def test_a_held_dictionary_is_released_once_on_every_path(lib, monkeypatch, path):
    """A 200k-word dictionary shared by 30 batches is held (batch 1 kept) until a batch brings another (batch 21's, then held
    to the end). Whatever ends the stream (its end, get_next failing, a KeyboardInterrupt in the producer, a
    malformed batch 12 (its 12th get_next), a batch 21 whose dictionary does not fit beside the held one), every batch and every batch's
    dictionary is released exactly once, and the stream once."""
    big = _dict_table(200_000, 1).to_batches()[0]
    other = pa.record_batch([pa.DictionaryArray.from_arrays(pa.array(np.zeros(1000, np.int32)),
                                                            pa.array(["y" * 40] * 150_000))], schema=big.schema)

    def gen():
        for k in range(30):
            if k == 12 and path == "producer_error":
                raise ValueError("producer broke")
            if k == 12 and path == "interrupt":
                raise KeyboardInterrupt
            yield other if k >= 20 else big
    hold = []
    if path == "budget":                                               # one dictionary and its words fit, not two dictionaries
        monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", str(10 << 20))   # held 2.8 MB + remap 1.6, the other 6.6 + remap 1.2
    ts = _DictCounted(_Reader(pa.RecordBatchReader.from_batches(big.schema, gen())), 12 if path == "malformed" else None,
                      _bad_index_1000)
    hold.append(ts)
    status = run_stream(lib, ts)
    msg = lib.lib().omx_last_error().decode() if status else ""
    pulled = {"end": 30, "producer_error": 12, "interrupt": 12, "malformed": 12, "budget": 21}[path]
    assert (status == 0) == (path == "end"), (status, msg)
    if path == "budget":
        assert status == -6 and "dictionary" in msg and "budget" in msg, msg
    assert len(ts.batch_released) == pulled, (len(ts.batch_released), msg)
    assert ts.batch_released == [1] * pulled and ts.released == 1, (ts.batch_released, ts.released)
    assert ts.dict_released == [1] * pulled, ts.dict_released


# ---- F-247c: a held dictionary's batch is kept, not its dictionary moved out ------------------------------------------------

def _arenas():
    import arrow_arenas
    return arrow_arenas


def _N(words, idx):
    return ("new", words, idx)


def test_an_arena_producer_reads_each_batchs_own_dictionary(lib):
    """The F-247b re-review's MUST-FIX: a producer whose batch lives in one arena, freed by the parent's release (the
    dictionary's release a marker), hands batch 2's dictionary in the freed arena: the same addresses as batch 1's, other
    words. F-247b moved batch 1's dictionary out, released the batch, took batch 2's for the held one and read "aa" for
    "xx". The batch is now kept while its dictionary is held, so its arena is not freed and batch 2 lands elsewhere; batch 3
    lands in batch 1's arena once batch 1 is released (addresses only a released batch had: checked, never trusted)."""
    A = _arenas()
    ts = A.Arenas(1, [[_N(["aa", "bb", "cc"], [0, 0])], [_N(["xx", "yy", "zz"], [0, 1, 2])], [_N(["pp", "qq", "rr"], [2, 1, 0])]])
    got = A.run(lib, ts)
    assert got == ("OK", [["aa", "aa", "xx", "yy", "zz", "rr", "qq", "pp"]]), got
    assert ts.released == [1, 1, 1] and ts.stream_released == 1, (ts.released, ts.stream_released)
    assert ts.released_after == [2, 3, 4], ts.released_after          # batch 1 kept until batch 2 brought another
    assert ts.all_free(), ts.refs


@pytest.mark.parametrize("path", ["end", "producer_error", "malformed"])
def test_dictionary_columns_share_a_kept_batch_by_reference_count(lib, path):
    """Two dictionary columns: batch 1 brings both (kept for both); batch 2 a new c0, c1's again (batch 1 kept for c1 only);
    batch 3 c0's again, a new c1 (batch 1 released, batch 3 kept for c1); batch 4 new ones in the freed arenas. Each column
    reads its own words (F-247b read c1's batch 3 from batch 1's released arena); every batch is released exactly once,
    whatever ends the stream (its end, get_next failing at batch 4, a bad index in batch 3), and every arena is freed."""
    A = _arenas()
    batches = [[_N(["aa", "bb"], [0, 1]), _N(["cc", "dd"], [1, 0])],
               [_N(["ee", "ff"], [1, 0]), ("same", 0, [0, 0])],
               [("same", 1, [0, 1]), _N(["gg", "hh"], [1, 1])],
               [_N(["ii", "jj"], [0, 1]), _N(["kk", "ll"], [0, 1])]]
    ts = A.Arenas(2, batches, fail_at=3 if path == "producer_error" else None, bad_index_at=2 if path == "malformed" else None)
    got = A.run(lib, ts)
    if path == "end":
        assert got == ("OK", [["aa", "bb", "ff", "ee", "ee", "ff", "ii", "jj"], ["dd", "cc", "cc", "cc", "hh", "hh", "kk", "ll"]]), got
        assert ts.released_after == [3, 4, 4, 5], ts.released_after   # batch 1 held by c1 until batch 3
    else:
        assert got[0] == "REFUSED" and got[1] == (-11 if path == "producer_error" else -6), got
    n = {"end": 4, "producer_error": 3, "malformed": 3}[path]
    assert ts.released == [1] * n and ts.stream_released == 1, (ts.released, ts.stream_released)
    assert ts.all_free(), ts.refs


_EVIL = r"""
import sys
sys.path.insert(0, sys.argv[1])
import arrow_arenas as A
from omxcore.robot import _lib
ts = A.Arenas(1, [[("new", ["aa", "bb", "cc"], [0, 0])], [("new", ["xx", "yy", "zz"], [0, 1, 2])]], single=True, evil=True)
print(A.run(_lib, ts), ts.released, ts.stream_released)
"""


def test_a_producer_rewriting_a_kept_batch_is_refused_never_read_past_what_was_checked(lib):
    """The re-review's `evil` producer: one arena rewritten for batch 2 at the same addresses, word 1's offsets now 2 GB past
    the 6 text bytes. Rewriting buffers it handed out breaks the interface's immutability; F-247b took the same addresses for
    the held dictionary and read 2 GB past the text (a segfault). A word looked up after its batch was checked is checked
    again inside the checked bytes, so this is refused (run in a child: a regression crashes it, not the test run)."""
    import subprocess
    import sys
    from pathlib import Path
    p = subprocess.run([sys.executable, "-c", _EVIL, str(Path(__file__).parent)], capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, PYTHONPATH=_shim()))
    assert p.returncode == 0, (p.returncode, p.stdout[-2000:], p.stderr[-3000:])
    out = p.stdout.strip().splitlines()[-1]
    assert out.startswith("('REFUSED', -6") and "word 1's offsets changed after it was checked" in out, out
    assert out.endswith("[1, 1] 1"), out                               # both batches and the stream released once


@pytest.mark.parametrize("at", [1, 3])
def test_an_already_released_dictionary_is_refused(lib, at):
    """A batch whose dictionary is handed released (release NULL), the first batch or a later one at the held dictionary's
    addresses (pyarrow's batches of one table share it): refused as malformed, said once; every batch pulled is released once
    and the stream once."""
    def hook(ts, a):
        ArrowArray.from_address(ts.child(a, 0).dictionary).release = None    # (leaks the dictionary: a test of the refusal)
    t = pa.Table.from_batches([DICT.to_batches()[0]] * 4)
    ts = _Counted(t, at, hook)
    status = run_stream(lib, ts)
    msg = lib.lib().omx_last_error().decode()
    assert status == -6 and "column `s`'s dictionary is released (its release callback is NULL)" in msg, (status, msg)
    assert msg.count("released") == 1, msg
    assert ts.batch_released == [1] * at and ts.released == 1, (ts.batch_released, ts.released)


def test_string_view_and_dictionaries_import_cleanly(lib):
    """V1-003: string_view (`vu`) imports cleanly both as a column and as a dictionary's values (including Polars native Categorical)."""
    words = pa.array(["a", "b", "a", "longer_than_twelve_bytes_string", None, ""])
    for t in (
        pa.table({"s": words.cast(pa.string_view()).dictionary_encode()}),
        pa.table({"s": words.cast(pa.string_view())}),
    ):
        assert roundtrip(lib, t).column("s").cast(pa.string()).to_pylist() == words.to_pylist()
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"s": pl.Series(["a", "b", "a", "more_than_12_bytes_word", None], dtype=pl.Categorical)})
    assert roundtrip(lib, df).column("s").cast(pa.string()).to_pylist() == ["a", "b", "a", "more_than_12_bytes_word", None]
    assert roundtrip(lib, df.to_arrow(compat_level=pl.CompatLevel.oldest())).column("s").cast(pa.string()).to_pylist() == [
        "a", "b", "a", "more_than_12_bytes_word", None
    ]
