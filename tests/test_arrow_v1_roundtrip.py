"""V1-003: Arrow C import polish — utf8_view (`vu`), signed+unsigned dictionary/categorical over u/U/vu,
differential round-trip across Polars/PyArrow/Pandas/DuckDB, malformed `vu` safety, and 1,000-iteration leak check."""
from __future__ import annotations

import ctypes
import datetime
import decimal
import os
import resource
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from test_robot_arrow_import import (
    ArrowArray,
    ArrowArrayStream,
    ArrowSchema,
    _Counted,
    lib,  # noqa: F401 (pytest fixture)
    roundtrip,
    run_stream,
)


def _pydll():
    d = ctypes.PyDLL(ctypes.pythonapi._name, handle=ctypes.pythonapi._handle)
    d.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    d.PyCapsule_GetPointer.restype = ctypes.c_void_p
    return d


# ── 1. utf8_view (`vu`) edge cases ─────────────────────────────────────────────────────────────────────────────


def test_utf8_view_inline_out_of_line_slices_nulls_and_unicode(lib):
    vals = [
        "",
        "a",
        "123456789012",      # exact 12B inline boundary
        "1234567890123",     # exact 13B out-of-line boundary
        "hello world — longer than 12 bytes!",
        None,
        "é",                 # 2-byte UTF-8 inline
        "🚀🔥✨",            # 12-byte UTF-8 inline
        "日本語の長い文字列テスト🚀",  # >12-byte UTF-8 out-of-line
        "123456789012",      # repeat inline
        "hello world — longer than 12 bytes!",  # repeat out-of-line
        None,
    ]
    arr = pa.array(vals, type=pa.string_view())
    # Whole array
    out = roundtrip(lib, pa.table({"s": arr}))
    assert out.column("s").cast(pa.string()).to_pylist() == vals

    # Non-zero slice offset
    sliced = arr.slice(3, 7)
    out_sl = roundtrip(lib, pa.table({"s": sliced}))
    assert out_sl.column("s").cast(pa.string()).to_pylist() == vals[3:10]

    # Multi-buffer variadic string_view (concatenate chunks with distinct long data buffers)
    c1 = pa.array([f"chunk1_long_string_{i:05d}_" + "x" * 20 for i in range(64)], type=pa.string_view())
    c2 = pa.array([f"chunk2_long_string_{i:05d}_" + "y" * 25 for i in range(64)], type=pa.string_view())
    combined = pa.concat_arrays([c1, c2])
    out_mb = roundtrip(lib, pa.table({"s": combined}))
    assert out_mb.column("s").cast(pa.string()).to_pylist() == combined.to_pylist()

    # Pure inline-only string_view (n_buffers == 3, 0 variadic data buffers)
    inline_only = pa.array(["short", "tiny", None, "123456789012", ""], type=pa.string_view())
    out_in = roundtrip(lib, pa.table({"s": inline_only}))
    assert out_in.column("s").cast(pa.string()).to_pylist() == inline_only.to_pylist()


def _make_custom_vu_stream(views_bytes: bytes, data_bufs: list[bytes], data_lens: list[int] | None,
                           n_rows: int, null_bitmap: bytes | None = None, null_count: int = 0,
                           n_buffers_override: int | None = None):
    """Builds a minimal self-contained ArrowArrayStream yielding one 1-column `vu` batch."""
    _keep: list[object] = []

    def _cstr(s: bytes):
        b = ctypes.create_string_buffer(s)
        _keep.append(b)
        return ctypes.cast(b, ctypes.c_void_p)

    @ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowSchema))
    def rel_schema(sp):
        sp.contents.release = None

    @ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))
    def rel_array(ap):
        ap.contents.release = None

    def _vp(obj):
        return ctypes.cast(obj, ctypes.c_void_p)

    child_s = ArrowSchema(
        format=_cstr(b"vu"), name=_cstr(b"s"), metadata=None, flags=2,
        n_children=0, children=None, dictionary=None, release=_vp(rel_schema), private_data=None,
    )
    child_s_arr = (ctypes.c_void_p * 1)(ctypes.addressof(child_s))
    _keep.extend([rel_schema, rel_array, child_s, child_s_arr])

    vbuf = (ctypes.c_uint8 * max(len(views_bytes), 1))(*views_bytes) if views_bytes else (ctypes.c_uint8 * 1)(0)
    _keep.append(vbuf)
    nbuf_ptr = None
    if null_bitmap is not None:
        nb = (ctypes.c_uint8 * len(null_bitmap))(*null_bitmap)
        _keep.append(nb)
        nbuf_ptr = _vp(nb)

    raw_dbufs = []
    for db in data_bufs:
        cb = (ctypes.c_uint8 * max(len(db), 1))(*db) if db else (ctypes.c_uint8 * 1)(0)
        _keep.append(cb)
        raw_dbufs.append(_vp(cb))

    if data_lens is not None:
        larr = (ctypes.c_int64 * max(len(data_lens), 1))(*data_lens) if data_lens else (ctypes.c_int64 * 1)(0)
        _keep.append(larr)
        lptr = _vp(larr)
    else:
        lptr = None

    buf_list = [nbuf_ptr, _vp(vbuf), *raw_dbufs, lptr]
    c_bufs = (ctypes.c_void_p * len(buf_list))(*buf_list)
    _keep.append(c_bufs)

    child_a = ArrowArray(
        length=n_rows, null_count=null_count, offset=0,
        n_buffers=n_buffers_override if n_buffers_override is not None else len(buf_list),
        n_children=0, buffers=_vp(c_bufs), children=None, dictionary=None,
        release=_vp(rel_array), private_data=None,
    )
    child_a_arr = (ctypes.c_void_p * 1)(ctypes.addressof(child_a))
    top_bufs = (ctypes.c_void_p * 1)(None)
    _keep.extend([child_a, child_a_arr, top_bufs])

    sent = [False]

    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ArrowArrayStream), ctypes.POINTER(ArrowSchema))
    def get_schema(st, out):
        out.contents.format = _cstr(b"+s")
        out.contents.name = _cstr(b"")
        out.contents.metadata = None
        out.contents.flags = 0
        out.contents.n_children = 1
        out.contents.children = _vp(child_s_arr)
        out.contents.dictionary = None
        out.contents.release = _vp(rel_schema)
        out.contents.private_data = None
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ArrowArrayStream), ctypes.POINTER(ArrowArray))
    def get_next(st, out):
        if sent[0]:
            out.contents.release = None
            return 0
        sent[0] = True
        out.contents.length = n_rows
        out.contents.null_count = 0
        out.contents.offset = 0
        out.contents.n_buffers = 1
        out.contents.n_children = 1
        out.contents.buffers = _vp(top_bufs)
        out.contents.children = _vp(child_a_arr)
        out.contents.dictionary = None
        out.contents.release = _vp(rel_array)
        out.contents.private_data = None
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.POINTER(ArrowArrayStream))
    def get_last_error(st):
        return None

    @ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArrayStream))
    def rel_stream(st):
        st.contents.release = None

    _keep.extend([get_schema, get_next, get_last_error, rel_stream])
    stream = ArrowArrayStream(
        get_schema=_vp(get_schema), get_next=_vp(get_next), get_last_error=_vp(get_last_error),
        release=_vp(rel_stream), private_data=None,
    )
    stream._keep = _keep  # keep ctypes objects alive
    return stream


def test_utf8_view_malformed_inputs_refused_cleanly(lib):
    c = lib.lib()

    def _run(stream):
        res = ctypes.c_void_p()
        rc = c.omx_result_from_arrow_stream(ctypes.byref(stream), ctypes.byref(res))
        msg = c.omx_last_error().decode()
        if res:
            c.omx_result_free(res)
        return rc, msg

    # 1. n_buffers < 3
    v_ok = struct.pack("<i12s", 3, b"abc\x00" + b"\x00" * 8)
    rc, msg = _run(_make_custom_vu_stream(v_ok, [], [], 1, n_buffers_override=2))
    assert rc == -6 and "n_buffers" in msg

    # 2. Negative view length
    v_neg = struct.pack("<i12s", -1, b"\x00" * 12)
    rc, msg = _run(_make_custom_vu_stream(v_neg, [], [], 1))
    assert rc == -6 and "negative" in msg

    # 3. Out-of-bounds buffer index
    v_bad_bi = struct.pack("<i4sii", 16, b"abcd", 1, 0)
    rc, msg = _run(_make_custom_vu_stream(v_bad_bi, [b"a" * 32], [32], 1))
    assert rc == -6 and "buffer index" in msg

    # 4. Out-of-bounds offset + len > buffer length
    v_bad_off = struct.pack("<i4sii", 16, b"abcd", 0, 20)
    rc, msg = _run(_make_custom_vu_stream(v_bad_off, [b"a" * 32], [32], 1))
    assert rc == -6 and "exceeds data buffer" in msg

    # 5. Negative buffer offset
    v_neg_off = struct.pack("<i4sii", 16, b"abcd", 0, -4)
    rc, msg = _run(_make_custom_vu_stream(v_neg_off, [b"a" * 32], [32], 1))
    assert rc == -6 and "exceeds data buffer" in msg

    # 6. NULL buffer-lengths buffer when n_data > 0
    v_ool = struct.pack("<i4sii", 16, b"aaaa", 0, 0)
    rc, msg = _run(_make_custom_vu_stream(v_ool, [b"a" * 32], None, 1))
    assert rc == -6 and "buffer-lengths buffer is NULL" in msg

    # 7. Invalid UTF-8 inline
    v_bad_utf8_in = struct.pack("<i12s", 3, b"\xff\xfe\xfd" + b"\x00" * 9)
    rc, msg = _run(_make_custom_vu_stream(v_bad_utf8_in, [], [], 1))
    assert rc == -6 and "UTF-8" in msg

    # 8. Invalid UTF-8 out-of-line
    v_bad_utf8_ool = struct.pack("<i4sii", 16, b"\xff\xfe\xfd\xfc", 0, 0)
    rc, msg = _run(_make_custom_vu_stream(v_bad_utf8_ool, [b"\xff" * 16], [16], 1))
    assert rc == -6 and "UTF-8" in msg

    # 9. NULL row with garbage view bytes must be ignored (not crash or refuse)
    v_garbage = struct.pack("<i4sii", 999999, b"\xff\xff\xff\xff", 99, -999)
    rc, msg = _run(_make_custom_vu_stream(v_garbage, [], [], 1, null_bitmap=b"\x00", null_count=1))
    assert rc == 0, msg

    # 10. vlen > IMPORT_MAX_WORD (1 << 30) refused as unsupported (-7)
    v_huge = struct.pack("<i4sii", (1 << 30) + 1, b"aaaa", 0, 0)
    rc, msg = _run(_make_custom_vu_stream(v_huge, [b"a" * 32], [32], 1))
    assert rc == -7 and "at most" in msg

    # 11. Negative data buffer length
    v_ool = struct.pack("<i4sii", 16, b"aaaa", 0, 0)
    rc, msg = _run(_make_custom_vu_stream(v_ool, [b"a" * 32], [-10], 1))
    assert rc == -6 and "out of range" in msg

    # 12. NULL data buffer pointer with blen > 0
    s_null_db = _make_custom_vu_stream(v_ool, [b"a" * 32], [32], 1)
    # Find the c_bufs array in _keep and zero buffers[2] (the data buffer pointer)
    c_bufs = next(x for x in s_null_db._keep if isinstance(x, ctypes.Array) and x._type_ is ctypes.c_void_p and len(x) == 4)
    c_bufs[2] = 0
    rc, msg = _run(s_null_db)
    assert rc == -6 and "data buffer 0 is NULL" in msg

    # 13. Excessive n_buffers (> _MAX_VIEW_BUFS)
    rc, msg = _run(_make_custom_vu_stream(v_ok, [], [], 1, n_buffers_override=(1 << 20) + 5))
    assert rc == -6 and "n_buffers" in msg

    # 14. CPU-amplification safety & UTF-8 codepoint-boundary safety:
    import time
    one_mb = b"\xc3\xa9" * (512 * 1024)  # 1 MiB valid non-ASCII UTF-8
    # (a) 2,000 rows pointing at the SAME 1 MiB non-ASCII slice -> O(1) via whole-buffer UTF-8 + copy memo (fast!)
    v_same = struct.pack("<i4sii", len(one_mb), one_mb[:4], 0, 0) * 2000
    t0 = time.perf_counter()
    rc, msg = _run(_make_custom_vu_stream(v_same, [one_mb], [len(one_mb)], 2000))
    dt = time.perf_counter() - t0
    assert rc == 0, msg
    assert dt < 0.25, f"repeated identical 1 MiB slice took too long: {dt:.3f}s"

    # (b) Split multi-byte UTF-8 codepoint boundary inside a valid UTF-8 buffer (offset=1 lands on 0xA9 continuation byte) -> refused!
    v_split_start = struct.pack("<i4sii", 16, one_mb[1:5], 0, 1) * 70  # triggers whole-buffer UTF-8 promotion
    rc, msg = _run(_make_custom_vu_stream(v_split_start, [one_mb], [len(one_mb)], 70))
    assert rc == -6 and "UTF-8" in msg, (rc, msg)
    v_split_end = struct.pack("<i4sii", 15, one_mb[:4], 0, 0) * 70  # ends mid-codepoint (15 bytes of 2-byte chars)
    rc, msg = _run(_make_custom_vu_stream(v_split_end, [one_mb], [len(one_mb)], 70))
    assert rc == -6 and "UTF-8" in msg, (rc, msg)

    # (c) Hostile buffer with 1 invalid UTF-8 gap byte at offset 0 (prevents whole-buffer UTF-8 promotion) +
    #     2,000 rows pointing at overlapping 1 MiB valid slices starting at offset 2 -> amplification cap refuses fast (< 0.25s)
    dirty_mb = b"\xff\xff" + one_mb
    v_overlap = b"".join(
        struct.pack("<i4sii", len(one_mb) - 2 * (i % 300), one_mb[:4], 0, 2 + 2 * (i % 300))
        for i in range(2000)
    )
    t0 = time.perf_counter()
    rc, msg = _run(_make_custom_vu_stream(v_overlap, [dirty_mb], [len(dirty_mb)], 2000))
    dt = time.perf_counter() - t0
    assert rc == -6 and "amplification" in msg, (rc, msg)
    assert dt < 0.25, f"overlapping dirty-buffer amplification refusal took too long: {dt:.3f}s"


def test_utf8_view_data_buffers_counted_in_budget(lib, monkeypatch):
    from omxcore.robot.errors import FormatError
    big = pa.array([f"long_payload_{i:06d}_" + "z" * 120 for i in range(4000)], type=pa.string_view())
    monkeypatch.setenv("OMXCORE_IMPORT_BUDGET", "100000")  # ~100 KB < ~550 KB data buffers
    with pytest.raises(FormatError, match="budget"):
        roundtrip(lib, pa.table({"s": big}))


# ── 2. Signed AND unsigned dictionary/categorical over u / U / vu ──────────────────────────────────────────────


@pytest.mark.parametrize("idx_ty", [pa.int8(), pa.int16(), pa.int32(), pa.int64(), pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64()])
@pytest.mark.parametrize("val_ty", [pa.string(), pa.large_string(), pa.string_view()])
def test_dictionary_signed_and_unsigned_indices_over_all_string_types(lib, idx_ty, val_ty):
    # Nullable indices + nullable dict values
    dict_vals = pa.array(["alpha", "beta_longer_than_12_bytes", None, "gamma_🚀_unicode_long", ""], type=val_ty)
    indices = pa.array([0, 1, None, 2, 3, 4, 1, 0], type=idx_ty)
    arr = pa.DictionaryArray.from_arrays(indices, dict_vals)
    # Multi-batch with shared dictionary to exercise F-247c held-dictionary reuse for u, U, and vu
    b1 = pa.record_batch([arr], names=["c"])
    b2 = pa.record_batch([arr], names=["c"])
    t = pa.Table.from_batches([b1, b2])
    out = roundtrip(lib, t)
    expected = ["alpha", "beta_longer_than_12_bytes", None, None, "gamma_🚀_unicode_long", "", "beta_longer_than_12_bytes", "alpha"] * 2
    assert out.column("c").cast(pa.string()).to_pylist() == expected

    # Non-null dense fast-path (valid == 0 and dvalid == 0 — exercises typed 32-bit dict check & dense copy)
    dict_dense = pa.array(["d0", "d1_longer_than_twelve_bytes", "d2_🚀_utf8_long"], type=val_ty)
    idx_dense = pa.array([0, 1, 2, 1, 0, 2], type=idx_ty)
    arr_dense = pa.DictionaryArray.from_arrays(idx_dense, dict_dense)
    t_dense = pa.Table.from_batches([pa.record_batch([arr_dense], names=["c"]), pa.record_batch([arr_dense], names=["c"])])
    out_dense = roundtrip(lib, t_dense)
    assert out_dense.column("c").cast(pa.string()).to_pylist() == [
        "d0", "d1_longer_than_twelve_bytes", "d2_🚀_utf8_long", "d1_longer_than_twelve_bytes", "d0", "d2_🚀_utf8_long"
    ] * 2


def test_vu_dictionary_malformed_and_mutated_kept_batch(lib):
    # 1. Out-of-range uint32 index on a `vu` dictionary (hits dense uint32 fast-check)
    dvals = pa.array(["a", "b_longer_than_12_bytes"], type=pa.string_view())
    idx = pa.array([0, 1, 0], type=pa.uint32())
    t = pa.table({"s": pa.DictionaryArray.from_arrays(idx, dvals)})

    def _buf_addr(arr, bi):
        return ctypes.c_uint64.from_address(arr.buffers + 8 * bi).value

    def _corrupt_idx(ts, a):
        arr = ts.child(a, 0)
        buf = ctypes.cast(_buf_addr(arr, 1), ctypes.POINTER(ctypes.c_uint32))
        buf[2] = 5  # out of range (>= 2)

    ts1 = _Counted(t, 1, _corrupt_idx)
    rc1 = run_stream(lib, ts1)
    assert rc1 == -6 and "outside its dictionary" in lib.lib().omx_last_error().decode()
    assert ts1.batch_released == [1] and ts1.released == 1

    # 2. Invalid UTF-8 inside a `vu` dictionary word
    def _corrupt_word(ts, a):
        d = ArrowArray.from_address(ts.child(a, 0).dictionary)
        # Word 0 is inline "a" (len=1, byte at offset 4)
        vb = ctypes.cast(_buf_addr(d, 1), ctypes.POINTER(ctypes.c_uint8))
        vb[4] = 0xFF

    ts2 = _Counted(t, 1, _corrupt_word)
    rc2 = run_stream(lib, ts2)
    assert rc2 == -6 and "UTF-8" in lib.lib().omx_last_error().decode()
    assert ts2.batch_released == [1] and ts2.released == 1

    # 3. Producer mutates a kept `vu` dictionary's view buffer before batch 2 looks up word 1 (F-247c)
    dvals3 = pa.array(["a", "b_longer_than_12_bytes"], type=pa.string_view())
    b1 = pa.record_batch([pa.DictionaryArray.from_arrays(pa.array([0], type=pa.uint32()), dvals3)], names=["s"])
    b2 = pa.record_batch([pa.DictionaryArray.from_arrays(pa.array([1], type=pa.uint32()), dvals3)], names=["s"])
    t_two = pa.Table.from_batches([b1, b2])

    def _mutate_on_b2(ts, a):
        d = ArrowArray.from_address(ts.child(a, 0).dictionary)
        # Corrupt word 1's view length (at byte 16) to a negative value after batch 1 already checked it
        vb = ctypes.cast(_buf_addr(d, 1), ctypes.POINTER(ctypes.c_int32))
        vb[4] = -7

    ts3 = _Counted(t_two, 2, _mutate_on_b2)
    rc3 = run_stream(lib, ts3)
    assert rc3 == -6 and "negative" in lib.lib().omx_last_error().decode()
    assert ts3.batch_released == [1, 1] and ts3.released == 1


def test_polars_native_categorical_enum_and_utf8_view(lib):
    pl = pytest.importorskip("polars")
    enum_t = pl.Enum(["red", "green_long_label_name", "blue"])
    df = pl.DataFrame({
        "txt": pl.Series(["short", "a_string_longer_than_twelve_bytes", None, "日本語テスト_long_string"]),
        "cat": pl.Series(["cat_a", "cat_long_category_name", None, "cat_a"], dtype=pl.Categorical),
        "en":  pl.Series(["red", "green_long_label_name", None, "blue"], dtype=enum_t),
    })
    out = roundtrip(lib, df)
    assert out.column("txt").cast(pa.string()).to_pylist() == df["txt"].to_list()
    assert out.column("cat").cast(pa.string()).to_pylist() == df["cat"].to_list()
    assert out.column("en").cast(pa.string()).to_pylist() == df["en"].to_list()


def test_polars_repeated_long_views_from_gather_join_not_falsely_refused(lib):
    """Regression: Polars gather/join reuses string_view buffers across many rows — including RANDOM gathers
    over >256 distinct non-ASCII long strings (1M x 100B from 100k distinct, 100k x 1000B from 10k distinct)."""
    pl = pytest.importorskip("polars")
    rng = np.random.default_rng(7)

    # 1. 1,000,000 x ~100B random gather from 100,000 distinct non-ASCII strings (Sonnet Probe A)
    base_a = pl.Series("s", [f"日本語_{k:06d}_" + "é" * 42 for k in range(100_000)])
    idx_a = pl.Series(rng.integers(0, 100_000, size=1_000_000, dtype=np.uint32))
    df_a = pl.DataFrame({"s": base_a.gather(idx_a)})
    out_a = roundtrip(lib, df_a.to_arrow(compat_level=pl.CompatLevel.newest()))
    assert out_a.num_rows == 1_000_000
    assert out_a.column("s").slice(0, 5).cast(pa.string()).to_pylist() == df_a["s"].slice(0, 5).to_list()

    # 2. 100,000 x ~1,000B random gather from 10,000 distinct non-ASCII strings (Sonnet Probe B)
    base_b = pl.Series("s", [f"東京_{k:05d}_" + "é" * 490 for k in range(10_000)])
    idx_b = pl.Series(rng.integers(0, 10_000, size=100_000, dtype=np.uint32))
    df_b = pl.DataFrame({"s": base_b.gather(idx_b)})
    out_b = roundtrip(lib, df_b.to_arrow(compat_level=pl.CompatLevel.newest()))
    assert out_b.num_rows == 100_000
    assert out_b.column("s").slice(0, 5).cast(pa.string()).to_pylist() == df_b["s"].slice(0, 5).to_list()

    # 3. 1,000,000 x 200B random gather from 100,000 distinct ASCII strings (Sonnet Probe C)
    base_c = pl.Series("s", [f"desc_{k:06d}_" + "a" * 188 for k in range(100_000)])
    idx_c = pl.Series(rng.integers(0, 100_000, size=1_000_000, dtype=np.uint32))
    df_c = pl.DataFrame({"s": base_c.gather(idx_c)})
    out_c = roundtrip(lib, df_c.to_arrow(compat_level=pl.CompatLevel.newest()))
    assert out_c.num_rows == 1_000_000
    assert out_c.column("s").slice(0, 5).cast(pa.string()).to_pylist() == df_c["s"].slice(0, 5).to_list()


# ── 3. Differential round-trip: PyArrow, Polars, Pandas, DuckDB (incl. >65k distinct words & wide DECIMAL) ────


def test_differential_roundtrip_pyarrow_all_types_and_70k_words(lib):
    # >65,536 distinct words in TEXT (`vu` and `u`)
    n_words = 70_000
    many_words = [f"word_{i:06d}_payload" for i in range(n_words)]
    t_many = pa.table({
        "u": pa.array(many_words, type=pa.string()),
        "vu": pa.array(many_words, type=pa.string_view()),
    })
    out_many = roundtrip(lib, t_many)
    assert out_many.num_rows == n_words
    assert out_many.column("u").cast(pa.string()).to_pylist()[:5] == many_words[:5]
    assert out_many.column("u").cast(pa.string()).to_pylist()[-5:] == many_words[-5:]
    assert out_many.column("vu").cast(pa.string()).to_pylist() == many_words

    # Full type matrix via PyArrow (INT, FLOAT f32/f64, TEXT u/U/vu/dict, BOOL, DATE, DECIMAL narrow + wide 128-bit, TIMESTAMP, VECTOR)
    t_all = pa.table({
        "i64": pa.array([1, -2, None, 2**60], type=pa.int64()),
        "u32": pa.array([0, 42, None, 2**32 - 1], type=pa.uint32()),
        "f64": pa.array([1.25, -0.5, None, 3.14159], type=pa.float64()),
        "f32": pa.array([1.5, -2.25, None, 0.0], type=pa.float32()),
        "b":   pa.array([True, False, None, True], type=pa.bool_()),
        "d":   pa.array([datetime.date(1994, 1, 1), datetime.date(2026, 12, 16), None, datetime.date(1970, 1, 1)], type=pa.date32()),
        "dec_n": pa.array([decimal.Decimal("123.45"), decimal.Decimal("-0.01"), None, decimal.Decimal("0.00")], type=pa.decimal128(12, 2)),
        "dec_w": pa.array([
            decimal.Decimal("123456789012345678901234.56"),
            decimal.Decimal("-99999999999999999999999.99"),
            None,
            decimal.Decimal("0.00"),
        ], type=pa.decimal128(30, 2)),
        "ts":  pa.array([1_700_000_000_000_000_000, 0, None, 123456789], type=pa.timestamp("ns")),
        "u":   pa.array(["hi", "world_longer_than_12", None, ""], type=pa.string()),
        "U":   pa.array(["L1", "large_utf8_long_string", None, "x"], type=pa.large_string()),
        "vu":  pa.array(["v1", "string_view_long_string", None, "123456789012"], type=pa.string_view()),
        "cat": pa.DictionaryArray.from_arrays(
            pa.array([0, 1, None, 0], type=pa.uint32()),
            pa.array(["cat_short", "cat_longer_than_12_chars"], type=pa.string_view()),
        ),
        "vec": pa.FixedSizeListArray.from_arrays(
            pa.array([1.0, 2.0, 3.0, 4.0, 0.0, 0.0, -1.5, 0.5], type=pa.float32()), 2
        ),
    })
    out = roundtrip(lib, t_all)
    assert out.column("i64").to_pylist() == t_all.column("i64").to_pylist()
    assert out.column("u32").to_pylist() == t_all.column("u32").to_pylist()
    assert out.column("f64").to_pylist() == t_all.column("f64").to_pylist()
    assert out.column("f32").to_pylist() == [1.5, -2.25, None, 0.0]
    assert out.column("b").to_pylist() == t_all.column("b").to_pylist()
    assert out.column("d").to_pylist() == t_all.column("d").to_pylist()
    assert out.column("dec_n").to_pylist() == t_all.column("dec_n").to_pylist()
    assert out.column("dec_w").to_pylist() == t_all.column("dec_w").to_pylist()
    assert out.column("ts").to_pylist() == t_all.column("ts").to_pylist()
    for col in ("u", "U", "vu"):
        assert out.column(col).cast(pa.string()).to_pylist() == t_all.column(col).cast(pa.string()).to_pylist()
    assert out.column("cat").cast(pa.string()).to_pylist() == ["cat_short", "cat_longer_than_12_chars", None, "cat_short"]
    assert out.column("vec").to_pylist() == [[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [-1.5, 0.5]]


def test_differential_roundtrip_polars(lib):
    pl = pytest.importorskip("polars")
    pdf = pl.DataFrame({
        "k": [1, 2, 3, None],
        "v": [1.5, 2.5, None, -3.5],
        "s": ["short", "polars_utf8_view_long_text", None, "ok"],
        "c": pl.Series(["x", "y_long_cat_value", None, "x"], dtype=pl.Categorical),
    })
    out_pl = roundtrip(lib, pdf)
    assert out_pl.column("k").to_pylist() == [1, 2, 3, None]
    assert out_pl.column("v").to_pylist() == [1.5, 2.5, None, -3.5]
    assert out_pl.column("s").cast(pa.string()).to_pylist() == ["short", "polars_utf8_view_long_text", None, "ok"]
    assert out_pl.column("c").cast(pa.string()).to_pylist() == ["x", "y_long_cat_value", None, "x"]


def test_differential_roundtrip_pandas(lib):
    pd = pytest.importorskip("pandas")
    df_pd = pd.DataFrame({
        "id": [10, 20, 30],
        "score": [0.5, 1.5, 2.5],
        "label": ["a", "pandas_longer_string", "c"],
    })
    out_pd = roundtrip(lib, pa.Table.from_pandas(df_pd, preserve_index=False))
    assert out_pd.column("id").to_pylist() == [10, 20, 30]
    assert out_pd.column("score").to_pylist() == [0.5, 1.5, 2.5]
    assert out_pd.column("label").cast(pa.string()).to_pylist() == ["a", "pandas_longer_string", "c"]


def test_differential_roundtrip_duckdb(lib):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect(":memory:")
    con.execute("SET threads = 1")
    rel = con.sql("SELECT 1::BIGINT AS id, 3.5::DOUBLE AS x, 'duck_long_string_val'::VARCHAR AS s UNION ALL SELECT 2, -1.25, 'hi'")
    out_dk = roundtrip(lib, rel)
    assert out_dk.column("id").to_pylist() == [1, 2]
    assert out_dk.column("x").to_pylist() == [3.5, -1.25]
    assert out_dk.column("s").cast(pa.string()).to_pylist() == ["duck_long_string_val", "hi"]
    con.close()


# ── 4. 1,000-iteration import + free release-callback & current-RSS leak check ─────────────────────────────────


def _current_rss_mb() -> float:
    statm = Path("/proc/self/statm")
    if statm.exists():
        pages = int(statm.read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def test_1000_iteration_import_free_no_leak(lib):
    t = pa.table({
        "i": pa.array(np.arange(1024, dtype=np.int64)),
        "f": pa.array(np.linspace(0.0, 1.0, 1024, dtype=np.float64)),
        "vu": pa.array(["short", "longer_than_12_bytes_view_str"] * 512, type=pa.string_view()),
        "cat": pa.DictionaryArray.from_arrays(
            pa.array(np.arange(1024, dtype=np.uint32) % 8),
            pa.array([f"cat_{k}_longer_word" for k in range(8)], type=pa.string_view()),
        ),
    })

    def _one():
        ts = _Counted(t, 0, lambda _ts, _a: None)
        rc = run_stream(lib, ts)
        assert rc == 0
        assert ts.released == 1 and ts.batch_released == [1], (ts.released, ts.batch_released)

    for _ in range(50):
        _one()
    rss_before = _current_rss_mb()
    for _ in range(1000):
        _one()
    rss_after = _current_rss_mb()
    growth_mb = rss_after - rss_before
    assert growth_mb < 16.0, f"Current RSS grew by {growth_mb:.1f} MB over 1,000 import+free iterations"
