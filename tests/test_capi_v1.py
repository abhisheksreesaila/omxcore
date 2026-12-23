"""V1-002: Unified C-ABI core (`libomxcore`, `include/omxcore.h`) tests.

Covers:
- `scripts/build_capi.sh` + `scripts/check_capi_symbols.py` + single in-process library deduplication;
- standalone C11 compilation against `#include "omxcore.h"` linking `-lomxcore`;
- `omx_abi_version`, `omx_device_info`, `omx_result_device`, `omx_result_notes`;
- persistent `omx_conn` lifecycle, registration (result/scan/DeviceTable/Parquet/Arrow stream),
  case-insensitive re-register & unregister, Arrow stream release on error;
- GPU pinning (`PlannerOptions.device_tables` wired into `omx_conn_sql`), `OMX_DEVICE_AUTO` routing
  to GPU once pinned, free-while-pinned safety, re-register evicting old pin, standalone `omx_device_table`;
- 2-thread concurrent stress test on a single `omx_conn *` handle (ctypes GIL released);
- 128-bit wide column safety (`omx_result_int64` refuses with `OMX_E_UNSUPPORTED`, `omx_result_wide_int128`
  reconstructs exact signed 128-bit integers and decimals);
- `omx_read_parquet`, `omx_write_parquet`, `omx_scan_parquet` round-trip and error paths;
- lock-free `omx_conn_cancel` interrupt hook on an in-flight SQL query.
"""
from __future__ import annotations

import ctypes as C
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pytest

ROOT = Path(__file__).resolve().parent.parent
LIB_EXT = "dylib" if platform.system() == "Darwin" else "so"
CORE_LIB = ROOT / "build" / f"libomxcore.{LIB_EXT}"
ROBOT_LIB = ROOT / "build" / f"libomxcore_robot.{LIB_EXT}"
CORE_HEADER = ROOT / "include" / "omxcore.h"
ROBOT_HEADER = ROOT / "include" / "omxcore_robot.h"

OMX_OK = 0
OMX_E_ARG = -1
OMX_E_HANDLE = -2
OMX_E_STATE = -3
OMX_E_NO_GPU = -4
OMX_E_IO = -5
OMX_E_FORMAT = -6
OMX_E_UNSUPPORTED = -7
OMX_E_FAILED = -8

OMX_DEVICE_AUTO = -1
OMX_DEVICE_CPU = 0
OMX_DEVICE_GPU = 1


def _bind(path: Path) -> C.CDLL:
    lib = C.CDLL(str(path))
    vp = C.c_void_p
    p_vp = C.POINTER(C.c_void_p)
    cp = C.c_char_p
    i32 = C.c_int32
    i64 = C.c_int64
    u8p = C.POINTER(C.c_uint8)
    i64p = C.POINTER(C.c_int64)

    sigs = {
        "omx_abi_version": (i32, []),
        "omx_robot_abi_version": (i32, []),
        "omx_status_name": (cp, [i32]),
        "omx_last_error": (cp, []),
        "omx_last_error_hint": (cp, []),
        "omx_gpu_available": (i32, []),
        "omx_device_info": (i64, [vp, i64]),
        "omx_result_free": (None, [vp]),
        "omx_result_rows": (i64, [vp]),
        "omx_result_columns": (i64, [vp]),
        "omx_result_device": (i32, [vp]),
        "omx_result_notes": (i64, [vp, vp, i64]),
        "omx_result_column_name": (i64, [vp, i64, vp, i64]),
        "omx_result_column_kind": (i64, [vp, i64]),
        "omx_result_column_scale": (i64, [vp, i64]),
        "omx_result_column_is_wide": (i32, [vp, i64]),
        "omx_result_valid": (i32, [vp, i64, u8p, i64]),
        "omx_result_int64": (i32, [vp, i64, i64p, i64]),
        "omx_result_wide_int128": (i32, [vp, i64, i64p, i64p, i64]),
        "omx_result_word_count": (i64, [vp, i64]),
        "omx_result_word": (cp, [vp, i64, i64]),
        "omx_result_from_arrow_stream": (i32, [vp, p_vp]),
        "omx_read_parquet": (i32, [cp, p_vp]),
        "omx_write_parquet": (i32, [vp, cp]),
        "omx_scan_parquet": (i32, [cp, p_vp]),
        "omx_scan_free": (None, [vp]),
        "omx_scan_rows": (i64, [vp]),
        "omx_scan_columns": (i64, [vp]),
        "omx_device_table_from_result": (i32, [vp, p_vp]),
        "omx_device_table_from_scan": (i32, [vp, p_vp]),
        "omx_device_table_free": (None, [vp]),
        "omx_device_table_rows": (i64, [vp]),
        "omx_device_table_bytes": (i64, [vp]),
        "omx_device_table_is_resident": (i32, [vp]),
        "omx_connect": (i32, [p_vp]),
        "omx_close": (None, [vp]),
        "omx_conn_register_result": (i32, [vp, cp, vp, i32]),
        "omx_conn_register_scan": (i32, [vp, cp, vp, i32]),
        "omx_conn_register_device_table": (i32, [vp, cp, vp]),
        "omx_conn_register_parquet": (i32, [vp, cp, cp, i32]),
        "omx_conn_register_arrow_stream": (i32, [vp, cp, vp, i32]),
        "omx_conn_unregister": (i32, [vp, cp]),
        "omx_conn_pin": (i32, [vp, cp]),
        "omx_conn_unpin": (i32, [vp, cp]),
        "omx_conn_is_pinned": (i32, [vp, cp]),
        "omx_conn_sql": (i32, [vp, cp, i64, p_vp]),
        "omx_conn_sql_params": (i32, [vp, cp, vp, vp, i64, i64, p_vp]),
        "omx_conn_cancel": (None, [vp]),
    }
    for name, (res, args) in sigs.items():
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = args
    return lib


@pytest.fixture(scope="module")
def core_lib() -> C.CDLL:
    if shutil.which("pixi") is not None:
        r = subprocess.run(
            ["pixi", "run", "-e", "default", "bash", "scripts/build_robot_capi.sh"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert CORE_LIB.exists(), f"missing {CORE_LIB}"
    return _bind(CORE_LIB)


def _read_i64_col(lib: C.CDLL, res: C.c_void_p, c: int = 0) -> list[int | None]:
    n = lib.omx_result_rows(res)
    vals = (C.c_int64 * max(n, 1))()
    valid = (C.c_uint8 * max(n, 1))()
    assert lib.omx_result_int64(res, c, vals, n) == OMX_OK, lib.omx_last_error().decode()
    assert lib.omx_result_valid(res, c, valid, n) == OMX_OK, lib.omx_last_error().decode()
    return [vals[i] if valid[i] else None for i in range(n)]


def _read_notes(lib: C.CDLL, res: C.c_void_p) -> str:
    need = lib.omx_result_notes(res, None, 0)
    assert need >= 1
    buf = C.create_string_buffer(need)
    assert lib.omx_result_notes(res, buf, need) == need
    return buf.value.decode("utf-8")


def _export_stream_buf(tbl: pa.Table) -> tuple[C.Array, int]:
    """Exports a pyarrow Table into a raw ArrowArrayStream ctypes buffer."""
    buf = (C.c_ubyte * 40)()
    addr = C.addressof(buf)
    reader = pa.RecordBatchReader.from_batches(tbl.schema, tbl.to_batches())
    reader._export_to_c(addr)
    return buf, addr


def test_build_capi_symbol_parity_and_single_library(core_lib):
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_capi_symbols.py"), str(CORE_LIB), str(CORE_HEADER), str(ROBOT_HEADER)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "162/162" in r.stdout

    assert ROBOT_LIB.exists()
    assert CORE_LIB.stat().st_ino == ROBOT_LIB.stat().st_ino

    # Loading both libomxcore.so and libomxcore_robot.so in one process must map ONLY ONE engine library
    _ = C.CDLL(str(ROBOT_LIB))
    if platform.system() == "Linux":
        maps = Path("/proc/self/maps").read_text()
        lib_paths = sorted({
            ln.split()[-1]
            for ln in maps.splitlines()
            if "libomxcore" in ln and ln.split()[-1].startswith("/")
        })
        assert len(lib_paths) == 1, f"expected 1 mapped libomxcore, got {lib_paths}"


def test_c11_compiles_with_omxcore_h_alone(core_lib, tmp_path):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler")
    src = tmp_path / "standalone.c"
    exe = tmp_path / "standalone"
    src.write_text(
        '#include "omxcore.h"\n'
        "#include <stdio.h>\n"
        "int main(void) {\n"
        "    if (omx_abi_version() != OMX_ABI_VERSION) return 1;\n"
        "    omx_conn *c = NULL;\n"
        "    if (omx_connect(&c) != OMX_OK || c == NULL) return 2;\n"
        "    omx_result *r = NULL;\n"
        '    if (omx_conn_sql(c, "SELECT 21 * 2 AS ans", OMX_DEVICE_CPU, &r) != OMX_OK) return 3;\n'
        "    int64_t v = 0;\n"
        "    if (omx_result_int64(r, 0, &v, 1) != OMX_OK || v != 42) return 4;\n"
        "    omx_result_free(r);\n"
        "    omx_close(c);\n"
        '    puts("OK");\n'
        "    return 0;\n"
        "}\n"
    )
    comp = subprocess.run(
        [
            cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror",
            str(src), "-I", str(ROOT / "include"), "-L", str(CORE_LIB.parent),
            "-lomxcore", f"-Wl,-rpath,{CORE_LIB.parent}", "-o", str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0 and run.stdout.strip() == "OK", run.stdout + run.stderr


def test_abi_version_and_device_info(core_lib):
    assert core_lib.omx_abi_version() == 1
    assert core_lib.omx_robot_abi_version() == 2

    need = core_lib.omx_device_info(None, 0)
    assert need >= 1
    sentinel = (C.c_char * (need + 4))(*([b"Z"] * (need + 4)))
    assert core_lib.omx_device_info(sentinel, need - 1) == need
    assert bytes(sentinel) == b"Z" * (need + 4)
    assert core_lib.omx_device_info(sentinel, -1) == need
    assert bytes(sentinel) == b"Z" * (need + 4)

    got = core_lib.omx_device_info(sentinel, need)
    assert got == need
    assert sentinel[need - 1] == b"\x00"
    assert bytes(sentinel[need:]) == b"ZZZZ"
    info = bytes(sentinel[: need - 1]).decode("utf-8")
    if core_lib.omx_gpu_available():
        assert len(info) > 0 and "·" in info
    else:
        assert info == ""


def test_connection_register_unregister_and_arrow_error_release(core_lib, tmp_path):
    core_lib.omx_close(None)  # no-op
    assert core_lib.omx_connect(None) == OMX_E_ARG

    conn = C.c_void_p()
    assert core_lib.omx_connect(C.byref(conn)) == OMX_OK and conn.value
    try:
        # Register Arrow stream
        t1 = pa.table({"k": pa.array([1, 2, 3], type=pa.int64()), "v": pa.array([10, 20, 30], type=pa.int64())})
        buf1, addr1 = _export_stream_buf(t1)
        assert core_lib.omx_conn_register_arrow_stream(conn, b"Orders", addr1, 0) == OMX_OK
        # Stream release callback pointer (offset 24 on 64-bit) must be cleared after consumption
        assert C.c_void_p.from_buffer(buf1, 24).value is None

        # Case-insensitive lookup
        res = C.c_void_p()
        assert core_lib.omx_conn_sql(conn, b"SELECT SUM(v) FROM orders", OMX_DEVICE_CPU, C.byref(res)) == OMX_OK
        try:
            assert _read_i64_col(core_lib, res) == [60]
        finally:
            core_lib.omx_result_free(res)

        # Error path must still release Arrow stream!
        buf_err, addr_err = _export_stream_buf(t1)
        assert core_lib.omx_conn_register_arrow_stream(conn, b"", addr_err, 0) == OMX_E_ARG
        assert C.c_void_p.from_buffer(buf_err, 24).value is None

        buf_err2, addr_err2 = _export_stream_buf(t1)
        assert core_lib.omx_conn_register_arrow_stream(None, b"x", addr_err2, 0) == OMX_E_HANDLE
        assert C.c_void_p.from_buffer(buf_err2, 24).value is None

        # Unregister removes table; re-unregister fails cleanly with OMX_E_ARG
        assert core_lib.omx_conn_unregister(conn, b"ORDERS") == OMX_OK
        assert core_lib.omx_conn_unregister(conn, b"orders") == OMX_E_ARG
        assert core_lib.omx_conn_sql(conn, b"SELECT * FROM orders", OMX_DEVICE_CPU, C.byref(res)) == OMX_E_ARG

        # Ad-hoc Parquet query in FROM works without polluting persistent catalog
        pq_path = tmp_path / "adhoc.parquet"
        r_src = C.c_void_p()
        buf_src, addr_src = _export_stream_buf(t1)
        assert core_lib.omx_result_from_arrow_stream(addr_src, C.byref(r_src)) == OMX_OK
        try:
            assert core_lib.omx_write_parquet(r_src, str(pq_path).encode()) == OMX_OK
        finally:
            core_lib.omx_result_free(r_src)

        q_file = f"SELECT SUM(v) FROM '{pq_path}'".encode()
        assert core_lib.omx_conn_sql(conn, q_file, OMX_DEVICE_CPU, C.byref(res)) == OMX_OK
        try:
            assert _read_i64_col(core_lib, res) == [60]
        finally:
            core_lib.omx_result_free(res)
        # File path was not left registered in the connection catalog
        assert core_lib.omx_conn_unregister(conn, str(pq_path).encode()) == OMX_E_ARG
    finally:
        core_lib.omx_close(conn)


def test_parquet_read_write_scan_roundtrip(core_lib, tmp_path):
    assert core_lib.omx_read_parquet(b"/no/such/file.parquet", C.byref(C.c_void_p())) == OMX_E_IO
    assert core_lib.omx_scan_parquet(b"/no/such/file.parquet", C.byref(C.c_void_p())) == OMX_E_IO
    assert core_lib.omx_write_parquet(None, b"/tmp/x.parquet") == OMX_E_HANDLE
    assert core_lib.omx_scan_rows(None) == OMX_E_HANDLE
    assert core_lib.omx_scan_columns(None) == OMX_E_HANDLE
    core_lib.omx_scan_free(None)

    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"not a parquet file")
    assert core_lib.omx_read_parquet(str(bad).encode(), C.byref(C.c_void_p())) == OMX_E_FORMAT
    assert core_lib.omx_scan_parquet(str(bad).encode(), C.byref(C.c_void_p())) == OMX_E_FORMAT

    tbl = pa.table({
        "a": pa.array([10, 20, None, 40], type=pa.int64()),
        "b": pa.array(["x", "y", "z", "x"], type=pa.string()),
    })
    _, addr = _export_stream_buf(tbl)
    res_in = C.c_void_p()
    assert core_lib.omx_result_from_arrow_stream(addr, C.byref(res_in)) == OMX_OK
    pq = tmp_path / "roundtrip.parquet"
    try:
        assert core_lib.omx_write_parquet(res_in, str(pq).encode()) == OMX_OK
    finally:
        core_lib.omx_result_free(res_in)

    res_out = C.c_void_p()
    assert core_lib.omx_read_parquet(str(pq).encode(), C.byref(res_out)) == OMX_OK
    try:
        assert core_lib.omx_result_rows(res_out) == 4
        assert core_lib.omx_result_columns(res_out) == 2
        assert _read_i64_col(core_lib, res_out, 0) == [10, 20, None, 40]
    finally:
        core_lib.omx_result_free(res_out)

    scan = C.c_void_p()
    assert core_lib.omx_scan_parquet(str(pq).encode(), C.byref(scan)) == OMX_OK
    try:
        assert core_lib.omx_scan_rows(scan) == 4
        assert core_lib.omx_scan_columns(scan) == 2
        conn = C.c_void_p()
        assert core_lib.omx_connect(C.byref(conn)) == OMX_OK
        try:
            assert core_lib.omx_conn_register_scan(conn, b"s", scan, 0) == OMX_OK
            r = C.c_void_p()
            assert core_lib.omx_conn_sql(conn, b"SELECT SUM(a) FROM s WHERE b = 'x'", OMX_DEVICE_CPU, C.byref(r)) == OMX_OK
            try:
                assert _read_i64_col(core_lib, r) == [50]
            finally:
                core_lib.omx_result_free(r)
        finally:
            core_lib.omx_close(conn)
    finally:
        core_lib.omx_scan_free(scan)


def test_column_data_never_hands_out_narrow_values(core_lib, tmp_path):
    """F-286: a Parquet column of small numbers is kept in 1 or 4 bytes; its address was returned as if it held int64 slots."""
    n = 1000
    pq = pytest.importorskip("pyarrow.parquet")
    want = {"one": [i % 100 for i in range(n)], "four": [i * 70_000 for i in range(n)], "eight": [i << 40 for i in range(n)]}
    path = tmp_path / "narrow.parquet"
    pq.write_table(pa.table({k: pa.array(v, pa.int64()) for k, v in want.items()}), path)
    core_lib.omx_result_column_data.restype, core_lib.omx_result_column_data.argtypes = C.c_void_p, [C.c_void_p, C.c_int64]
    res = C.c_void_p()
    assert core_lib.omx_read_parquet(str(path).encode(), C.byref(res)) == OMX_OK
    try:
        for c, (name, vals) in enumerate(want.items()):
            assert _read_i64_col(core_lib, res, c) == vals
            at = core_lib.omx_result_column_data(res, c)
            if name == "eight":
                assert list((C.c_int64 * n).from_address(at)) == vals
            else:
                assert at is None, f"{name}: {(C.c_int64 * 2).from_address(at)[:]}"
                assert f"`{name}` is stored in" in core_lib.omx_last_error().decode()
    finally:
        core_lib.omx_result_free(res)


def test_wide_int128_refusal_and_exact_reconstruction(core_lib):
    # Sum values whose 128-bit total overflows signed int64 (2^63 - 1 = 9_223_372_036_854_775_807)
    big = 5_000_000_000_000_000_000  # 5e18 -> 3 * 5e18 = 1.5e19 > INT64_MAX
    tbl = pa.table({
        "g": pa.array([1, 1, 1, 2, 2, 2, 3], type=pa.int64()),
        "x": pa.array([big, big, big, -big, -big, -big, None], type=pa.int64()),
        "d": pa.array(
            [
                Decimal("50000000000000000.01"),
                Decimal("50000000000000000.02"),
                Decimal("50000000000000000.03"),
                Decimal("-50000000000000000.01"),
                Decimal("-50000000000000000.02"),
                Decimal("-50000000000000000.03"),
                None,
            ],
            type=pa.decimal128(19, 2),
        ),
    })
    conn = C.c_void_p()
    assert core_lib.omx_connect(C.byref(conn)) == OMX_OK
    try:
        _, addr = _export_stream_buf(tbl)
        assert core_lib.omx_conn_register_arrow_stream(conn, b"w", addr, 0) == OMX_OK
        res = C.c_void_p()
        assert (
            core_lib.omx_conn_sql(
                conn,
                b"SELECT g, SUM(x) AS sx, SUM(d) AS sd FROM w GROUP BY g ORDER BY g",
                OMX_DEVICE_CPU,
                C.byref(res),
            )
            == OMX_OK
        )
        try:
            assert core_lib.omx_result_rows(res) == 3
            assert core_lib.omx_result_column_is_wide(res, 0) == 0
            assert core_lib.omx_result_column_is_wide(res, 1) == 1
            assert core_lib.omx_result_column_is_wide(res, 2) == 1
            assert core_lib.omx_result_column_is_wide(None, 0) == OMX_E_HANDLE
            assert core_lib.omx_result_column_is_wide(res, 99) == OMX_E_ARG

            # omx_result_int64 MUST refuse 128-bit wide columns with OMX_E_UNSUPPORTED (no silent truncation!)
            tmp = (C.c_int64 * 3)()
            rc = core_lib.omx_result_int64(res, 1, tmp, 3)
            assert rc == OMX_E_UNSUPPORTED
            assert "128-bit" in core_lib.omx_last_error().decode()
            assert "omx_result_wide_int128" in core_lib.omx_last_error_hint().decode()

            assert core_lib.omx_result_int64(res, 2, tmp, 3) == OMX_E_UNSUPPORTED

            # ... and nor does the address of their storage come out, whose int64 slots are only the lower halves (F-288)
            core_lib.omx_result_column_data.restype, core_lib.omx_result_column_data.argtypes = C.c_void_p, [C.c_void_p, C.c_int64]
            for c in (1, 2):
                assert core_lib.omx_result_column_data(res, c) is None
                assert "128-bit" in core_lib.omx_last_error().decode()
            assert core_lib.omx_result_column_data(res, 0)

            # omx_result_wide_int128 reconstructs exact signed 128-bit values (positive, negative, and NULL)
            def read_i128(col: int) -> list[int | None]:
                lo = (C.c_int64 * 3)()
                hi = (C.c_int64 * 3)()
                valid = (C.c_uint8 * 3)()
                assert core_lib.omx_result_wide_int128(res, col, lo, hi, 3) == OMX_OK
                assert core_lib.omx_result_valid(res, col, valid, 3) == OMX_OK
                out = []
                for i in range(3):
                    if not valid[i]:
                        assert lo[i] == 0 and hi[i] == 0
                        out.append(None)
                    else:
                        out.append((int(hi[i]) << 64) | (int(lo[i]) & 0xFFFFFFFFFFFFFFFF))
                return out

            assert read_i128(1) == [3 * big, -3 * big, None]
            scale = core_lib.omx_result_column_scale(res, 2)
            assert scale == 2
            dec_raw = read_i128(2)
            assert [None if v is None else Decimal(v) / (Decimal(10) ** scale) for v in dec_raw] == [
                Decimal("150000000000000000.06"),
                Decimal("-150000000000000000.06"),
                None,
            ]

            # Narrow column sign-extends properly through omx_result_wide_int128 too
            r_neg = C.c_void_p()
            assert core_lib.omx_conn_sql(conn, b"SELECT -42 AS v", OMX_DEVICE_CPU, C.byref(r_neg)) == OMX_OK
            try:
                lo1 = (C.c_int64 * 1)()
                hi1 = (C.c_int64 * 1)()
                assert core_lib.omx_result_column_is_wide(r_neg, 0) == 0
                assert core_lib.omx_result_wide_int128(r_neg, 0, lo1, hi1, 1) == OMX_OK
                assert hi1[0] == -1
                assert ((int(hi1[0]) << 64) | (int(lo1[0]) & 0xFFFFFFFFFFFFFFFF)) == -42
            finally:
                core_lib.omx_result_free(r_neg)
        finally:
            core_lib.omx_result_free(res)
    finally:
        core_lib.omx_close(conn)


def test_connection_pin_unpin_free_while_pinned_and_gpu_auto(core_lib, tmp_path):
    if not core_lib.omx_gpu_available():
        pytest.skip("GPU required for live pinning / AUTO GPU routing test")

    # 1,050,000 rows exceeds AUTO_GPU_MIN_ROWS (1,000,000) so pinned tables automatically route to GPU under OMX_DEVICE_AUTO
    import numpy as np

    n = 1_050_000
    k_np = (np.arange(n, dtype=np.int64) % 7)
    v_np = (np.arange(n, dtype=np.int64) % 100)
    tbl = pa.table({"k": pa.array(k_np), "v": pa.array(v_np)})
    expected_sum = int(v_np.sum())

    _, addr = _export_stream_buf(tbl)
    r_tbl = C.c_void_p()
    assert core_lib.omx_result_from_arrow_stream(addr, C.byref(r_tbl)) == OMX_OK

    conn = C.c_void_p()
    assert core_lib.omx_connect(C.byref(conn)) == OMX_OK
    try:
        # 1. Registered unpinned -> OMX_DEVICE_AUTO runs on CPU (dev == 0)
        assert core_lib.omx_conn_register_result(conn, b"big", r_tbl, 0) == OMX_OK
        assert core_lib.omx_conn_is_pinned(conn, b"big") == 0

        r_cpu = C.c_void_p()
        assert core_lib.omx_conn_sql(conn, b"SELECT SUM(v) FROM big", OMX_DEVICE_AUTO, C.byref(r_cpu)) == OMX_OK
        try:
            assert _read_i64_col(core_lib, r_cpu) == [expected_sum]
            assert core_lib.omx_result_device(r_cpu) == OMX_DEVICE_CPU
        finally:
            core_lib.omx_result_free(r_cpu)

        # 2. Pin -> idempotent second pin -> OMX_DEVICE_AUTO runs on GPU (dev == 1)!
        assert core_lib.omx_conn_pin(conn, b"BIG") == OMX_OK
        assert core_lib.omx_conn_pin(conn, b"big") == OMX_OK
        assert core_lib.omx_conn_is_pinned(conn, b"big") == 1

        # 3. Free original omx_result * WHILE PINNED -> query MUST still succeed on GPU!
        core_lib.omx_result_free(r_tbl)
        r_tbl = C.c_void_p(0)

        r_gpu = C.c_void_p()
        assert core_lib.omx_conn_sql(conn, b"SELECT SUM(v) FROM big", OMX_DEVICE_AUTO, C.byref(r_gpu)) == OMX_OK
        try:
            assert _read_i64_col(core_lib, r_gpu) == [expected_sum]
            assert core_lib.omx_result_device(r_gpu) == OMX_DEVICE_GPU, _read_notes(core_lib, r_gpu)
        finally:
            core_lib.omx_result_free(r_gpu)

        # 4. Unpin -> idempotent second unpin -> back to CPU under AUTO
        assert core_lib.omx_conn_unpin(conn, b"big") == OMX_OK
        assert core_lib.omx_conn_unpin(conn, b"big") == OMX_OK
        assert core_lib.omx_conn_is_pinned(conn, b"big") == 0

        # 5. Pin again, then re-register same name unpinned -> MUST evict old pin and serve new table!
        assert core_lib.omx_conn_pin(conn, b"big") == OMX_OK
        assert core_lib.omx_conn_is_pinned(conn, b"big") == 1
        t_small = pa.table({"v": pa.array([7, 8, 9], type=pa.int64())})
        _, addr_small = _export_stream_buf(t_small)
        assert core_lib.omx_conn_register_arrow_stream(conn, b"big", addr_small, 0) == OMX_OK
        assert core_lib.omx_conn_is_pinned(conn, b"big") == 0
        r_new = C.c_void_p()
        assert core_lib.omx_conn_sql(conn, b"SELECT SUM(v) FROM big", OMX_DEVICE_AUTO, C.byref(r_new)) == OMX_OK
        try:
            assert _read_i64_col(core_lib, r_new) == [24]
            assert core_lib.omx_result_device(r_new) == OMX_DEVICE_CPU
        finally:
            core_lib.omx_result_free(r_new)

        # 6. Standalone DeviceTable (from result & from Parquet scan) -> register -> free standalone handle while registered
        pq_big = tmp_path / "big.parquet"
        _, addr2 = _export_stream_buf(tbl)
        r_big2 = C.c_void_p()
        assert core_lib.omx_result_from_arrow_stream(addr2, C.byref(r_big2)) == OMX_OK
        try:
            assert core_lib.omx_write_parquet(r_big2, str(pq_big).encode()) == OMX_OK
            dt_res = C.c_void_p()
            assert core_lib.omx_device_table_from_result(r_big2, C.byref(dt_res)) == OMX_OK
            assert core_lib.omx_device_table_rows(dt_res) == n
            assert core_lib.omx_device_table_bytes(dt_res) > 0
            assert core_lib.omx_device_table_is_resident(dt_res) == 1
            assert core_lib.omx_conn_register_device_table(conn, b"from_dt", dt_res) == OMX_OK
            core_lib.omx_device_table_free(dt_res)  # free standalone handle while registered!
        finally:
            core_lib.omx_result_free(r_big2)

        assert core_lib.omx_conn_is_pinned(conn, b"from_dt") == 1
        r_dt_q = C.c_void_p()
        assert core_lib.omx_conn_sql(conn, b"SELECT SUM(v) FROM from_dt", OMX_DEVICE_AUTO, C.byref(r_dt_q)) == OMX_OK
        try:
            assert _read_i64_col(core_lib, r_dt_q) == [expected_sum]
            assert core_lib.omx_result_device(r_dt_q) == OMX_DEVICE_GPU, _read_notes(core_lib, r_dt_q)
        finally:
            core_lib.omx_result_free(r_dt_q)

        # Also test omx_device_table_from_scan + omx_conn_register_device_table
        sc_big = C.c_void_p()
        assert core_lib.omx_scan_parquet(str(pq_big).encode(), C.byref(sc_big)) == OMX_OK
        try:
            dt_scan = C.c_void_p()
            assert core_lib.omx_device_table_from_scan(sc_big, C.byref(dt_scan)) == OMX_OK
            assert core_lib.omx_device_table_rows(dt_scan) == n
            assert core_lib.omx_device_table_is_resident(dt_scan) == 1
            assert core_lib.omx_conn_register_device_table(conn, b"from_scan_dt", dt_scan) == OMX_OK
            core_lib.omx_device_table_free(dt_scan)
        finally:
            core_lib.omx_scan_free(sc_big)
        r_sdt = C.c_void_p()
        assert core_lib.omx_conn_sql(conn, b"SELECT SUM(v) FROM from_scan_dt", OMX_DEVICE_AUTO, C.byref(r_sdt)) == OMX_OK
        try:
            assert _read_i64_col(core_lib, r_sdt) == [expected_sum]
            assert core_lib.omx_result_device(r_sdt) == OMX_DEVICE_GPU, _read_notes(core_lib, r_sdt)
        finally:
            core_lib.omx_result_free(r_sdt)

        # Also test omx_conn_register_parquet with pin=1
        assert core_lib.omx_conn_register_parquet(conn, b"from_pq", str(pq_big).encode(), 1) == OMX_OK
        assert core_lib.omx_conn_is_pinned(conn, b"from_pq") == 1
        r_pq_q = C.c_void_p()
        assert core_lib.omx_conn_sql(conn, b"SELECT SUM(v) FROM from_pq", OMX_DEVICE_AUTO, C.byref(r_pq_q)) == OMX_OK
        try:
            assert _read_i64_col(core_lib, r_pq_q) == [expected_sum]
            assert core_lib.omx_result_device(r_pq_q) == OMX_DEVICE_GPU, _read_notes(core_lib, r_pq_q)
        finally:
            core_lib.omx_result_free(r_pq_q)
    finally:
        if r_tbl.value:
            core_lib.omx_result_free(r_tbl)
        core_lib.omx_close(conn)


def test_connection_concurrent_two_threads(core_lib):
    """Two threads hammer ONE omx_conn handle concurrently with GIL released (400 rounds per lesson #121,
    exercising SQL, register, unregister, pin/unpin, and free-while-pinned churn under contention)."""
    conn = C.c_void_p()
    assert core_lib.omx_connect(C.byref(conn)) == OMX_OK
    t_a = pa.table({"x": pa.array(list(range(1, 1001)), type=pa.int64())})
    t_b = pa.table({"x": pa.array(list(range(1, 501)), type=pa.int64())})
    want_a = 1000 * 1001 // 2
    want_b = 500 * 501 // 2
    has_gpu = bool(core_lib.omx_gpu_available())

    _, addr_a = _export_stream_buf(t_a)
    r_a = C.c_void_p()
    assert core_lib.omx_result_from_arrow_stream(addr_a, C.byref(r_a)) == OMX_OK
    _, addr_b = _export_stream_buf(t_b)
    r_b = C.c_void_p()
    assert core_lib.omx_result_from_arrow_stream(addr_b, C.byref(r_b)) == OMX_OK

    try:
        assert core_lib.omx_conn_register_result(conn, b"ta", r_a, 0) == OMX_OK
        assert core_lib.omx_conn_register_result(conn, b"tb", r_b, 0) == OMX_OK
        errors: list[str] = []
        barrier = threading.Barrier(2)
        rounds = 400

        def worker_query():
            barrier.wait()
            for i in range(rounds):
                res = C.c_void_p()
                q = b"SELECT SUM(x) FROM ta" if (i & 1) == 0 else b"SELECT SUM(x) FROM tb"
                want = want_a if (i & 1) == 0 else want_b
                rc = core_lib.omx_conn_sql(conn, q, OMX_DEVICE_CPU, C.byref(res))
                if rc != OMX_OK:
                    errors.append(f"worker_query round={i} rc={rc} err={core_lib.omx_last_error().decode()}")
                    return
                got = _read_i64_col(core_lib, res)
                core_lib.omx_result_free(res)
                if got != [want]:
                    errors.append(f"worker_query mismatch round={i}: got {got} want {[want]}")
                    return

        def worker_mutate():
            barrier.wait()
            for i in range(rounds):
                # Re-registering tb under contention + pin/unpin/unregister churn on scratch table tc
                rc = core_lib.omx_conn_register_result(conn, b"tb", r_b, 0)
                if rc != OMX_OK:
                    errors.append(f"worker_mutate register tb round={i} rc={rc}")
                    return
                if i % 20 == 0:
                    rc = core_lib.omx_conn_register_result(conn, b"tc", r_b, 1 if has_gpu else 0)
                    if rc != OMX_OK:
                        errors.append(f"worker_mutate register tc round={i} rc={rc} err={core_lib.omx_last_error().decode()}")
                        return
                    if has_gpu:
                        if core_lib.omx_conn_is_pinned(conn, b"tc") != 1:
                            errors.append(f"worker_mutate tc not pinned round={i}")
                            return
                        if core_lib.omx_conn_unpin(conn, b"tc") != OMX_OK:
                            errors.append(f"worker_mutate unpin tc round={i}")
                            return
                        if core_lib.omx_conn_pin(conn, b"tc") != OMX_OK:
                            errors.append(f"worker_mutate repin tc round={i}")
                            return
                    if core_lib.omx_conn_unregister(conn, b"tc") != OMX_OK:
                        errors.append(f"worker_mutate unregister tc round={i}")
                        return
                res = C.c_void_p()
                rc = core_lib.omx_conn_sql(conn, b"SELECT COUNT(*) FROM ta", OMX_DEVICE_CPU, C.byref(res))
                if rc != OMX_OK:
                    errors.append(f"worker_mutate sql round={i} rc={rc}")
                    return
                got = _read_i64_col(core_lib, res)
                core_lib.omx_result_free(res)
                if got != [1000]:
                    errors.append(f"worker_mutate count mismatch round={i}: {got}")
                    return

        t1 = threading.Thread(target=worker_query)
        t2 = threading.Thread(target=worker_mutate)
        t1.start()
        t2.start()
        t1.join(timeout=120)
        t2.join(timeout=120)
        assert not t1.is_alive() and not t2.is_alive(), "concurrent connection threads deadlocked"
        assert errors == [], errors
    finally:
        core_lib.omx_result_free(r_a)
        core_lib.omx_result_free(r_b)
        core_lib.omx_close(conn)


def test_conn_cancel_interrupts_inflight_query(core_lib):
    core_lib.omx_conn_cancel(None)  # safe no-op

    # Build a 4M-row high-cardinality table (NumPy -> Arrow) so GROUP BY + ORDER BY takes > 150 ms on CPU,
    # guaranteeing our lock-free omx_conn_cancel() pulse lands mid-flight and deterministically cancels it.
    import numpy as np

    n = 4_000_000
    rng = np.arange(n, dtype=np.int64)
    tbl = pa.table({
        "k": pa.array((rng * 2654435761) & 0x1FFFFF),
        "v": pa.array(rng),
    })
    conn = C.c_void_p()
    assert core_lib.omx_connect(C.byref(conn)) == OMX_OK
    try:
        _, addr = _export_stream_buf(tbl)
        assert core_lib.omx_conn_register_arrow_stream(conn, b"heavy", addr, 0) == OMX_OK

        observed_cancel = False
        for attempt in range(3):
            outcome: dict[str, object] = {}
            started = threading.Event()

            def run_heavy():
                res = C.c_void_p()
                started.set()
                rc = core_lib.omx_conn_sql(
                    conn,
                    b"SELECT k, SUM(v) AS s FROM heavy GROUP BY k ORDER BY s DESC",
                    OMX_DEVICE_CPU,
                    C.byref(res),
                )
                outcome["rc"] = rc
                outcome["err"] = core_lib.omx_last_error().decode()
                if res.value:
                    core_lib.omx_result_free(res)

            th = threading.Thread(target=run_heavy)
            th.start()
            started.wait(timeout=5)
            # Wait a few ms so _conn_sql_locked has cleared cancel_words and entered execution, then pulse cancel
            time.sleep(0.015)
            for _ in range(100):
                if not th.is_alive():
                    break
                core_lib.omx_conn_cancel(conn)
                time.sleep(0.005)
            th.join(timeout=60)
            assert not th.is_alive()
            if outcome["rc"] != OMX_OK:
                assert outcome["rc"] == OMX_E_FAILED, outcome
                assert "cancel" in str(outcome["err"]).lower(), outcome
                observed_cancel = True
                break

        assert observed_cancel, "omx_conn_cancel never interrupted the in-flight SQL query across 3 attempts"

        # Next query on the SAME connection MUST succeed cleanly (cancel flag reset)
        res_after = C.c_void_p()
        assert core_lib.omx_conn_sql(conn, b"SELECT 99 + 1", OMX_DEVICE_CPU, C.byref(res_after)) == OMX_OK
        try:
            assert _read_i64_col(core_lib, res_after) == [100]
        finally:
            core_lib.omx_result_free(res_after)
    finally:
        core_lib.omx_close(conn)
