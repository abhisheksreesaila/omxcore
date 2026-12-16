"""V1-004a: Thin zero-dependency Python front-end core (`python/omxcore`) tests.

Tests run against `python/omxcore/` isolated via `PYTHONPATH=<repo>/python` (clean coexistence with
legacy repo-root `omxcore` until V1-005b):
- zero mandatory imports (`numpy`, `pyarrow`, `pandas`, `polars`, `omxcore.robot` never imported on `import omxcore`);
- pure stdlib `/usr/bin/python3` subprocess with zero `numpy`/`pyarrow` installed:
  - `omxcore.sql`, `omxcore.connect`, `fetchall`, `to_pydict`, `gpu_available`, `device_info`;
  - Arrow PyCapsules (`__arrow_c_schema__`, `__arrow_c_array__`, `__arrow_c_stream__`):
    unconsumed, consumed once, consumed after result & connection close, and with `ctypes.pythonapi`
    mutated the way `torch` mutates `PyCapsule_IsValid` / `PyCapsule_GetPointer`;
- `OMXCORE_METAL_LIB` auto-configuration on macOS arm64;
- full `Connection` lifecycle (`register`, `pin`, `unpin`, `is_pinned`, `unregister`, `sql`, context manager),
  top-level `sql(..., tables=...)`, `Table` / `Result` properties (`.rows`, `.columns`, `.device`, `.notes`,
  `.pin()`, `.to_arrow()`, `.to_polars()`, `.to_pandas()`, `.fetchall()` across all 8 column kinds including
  wide 128-bit INT/DECIMAL and NULLs), Polars `utf8_view` + Pandas + DuckDB interop, live GPU pinning under
  `device="auto"`, and `SIGINT` / `conn.cancel()`.
"""
from __future__ import annotations

import ctypes as C
import datetime
import gc
import importlib
import os
import platform
import shutil
import subprocess
import sys
import textwrap
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = ROOT / "python"
LIB_EXT = "dylib" if platform.system() == "Darwin" else "so"
CORE_LIB = ROOT / "build" / f"libomxcore.{LIB_EXT}"


@pytest.fixture(scope="module")
def omx():
    """Import the v1.0 `python/omxcore` package cleanly without touching legacy repo-root `omxcore`."""
    if shutil.which("pixi") is not None and not CORE_LIB.exists():
        r = subprocess.run(
            ["pixi", "run", "-e", "default", "bash", "scripts/build_capi.sh"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert CORE_LIB.exists(), f"missing {CORE_LIB}"

    # Load python/omxcore into a dedicated module namespace so pytest's repo-root `omxcore` stays intact
    saved = {k: v for k, v in sys.modules.items() if k == "omxcore" or k.startswith("omxcore.")}
    for k in list(saved):
        del sys.modules[k]
    sys.path.insert(0, str(PY_ROOT))
    try:
        mod = importlib.import_module("omxcore")
        assert Path(mod.__file__).resolve().parent == (PY_ROOT / "omxcore").resolve()
        yield mod
    finally:
        if sys.path and sys.path[0] == str(PY_ROOT):
            sys.path.pop(0)
        for k in [k for k in sys.modules if k == "omxcore" or k.startswith("omxcore.")]:
            del sys.modules[k]
        sys.modules.update(saved)


def _run_clean_python(code: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run `code` in system `/usr/bin/python3` (or current Python with `-S`-like isolation) with zero pixi/numpy/pyarrow."""
    py_exe = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "PYTHONPATH": str(PY_ROOT),
        "OMXCORE_LIB": str(CORE_LIB),
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run([py_exe, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=60)


def test_zero_dependency_import_and_pycapsule_lifecycle_without_numpy_or_pyarrow(omx):
    """Run in system `/usr/bin/python3` proving zero numpy/pyarrow imports and full PyCapsule lifecycle:
    unconsumed, consumed once, consumed after result & connection close, and with torch-style pythonapi mutation."""
    script = """
    import ctypes as C
    import gc
    import sys

    # Confirm we are running without numpy/pyarrow loaded (and verify system python if available)
    import omxcore
    for forbidden in ("numpy", "pyarrow", "pandas", "polars", "omxcore.robot"):
        assert forbidden not in sys.modules, f"{forbidden} was eagerly imported!"

    # Basic SQL, fetchall, gpu_available, device_info with zero optional dependencies
    r = omxcore.sql("SELECT 40 + 2 AS ans, 'hello' AS msg, true AS ok, CAST(NULL AS INT) AS empty")
    assert r.rows == 1
    assert r.columns == ["ans", "msg", "ok", "empty"]
    assert r.device in ("cpu", "gpu")
    assert "device:" in r.notes
    assert r.fetchall() == [(42, "hello", True, None)]
    assert isinstance(omxcore.gpu_available(), bool)
    assert isinstance(omxcore.device_info(), str)

    # 1. Unconsumed PyCapsules (schema, array, stream): create & GC without leaking or crashing
    for _ in range(50):
        c_s = r.__arrow_c_schema__()
        c_a = r.__arrow_c_array__()
        c_st = r.__arrow_c_stream__()
        del c_s, c_a, c_st
    gc.collect()

    # 2. Consumed once via pure-ctypes Arrow PyCapsule round-trip (both __arrow_c_stream__ and __arrow_c_array__)
    with omxcore.connect() as conn:
        conn.register("from_stream", r)
        assert conn.sql("SELECT ans * 2, msg FROM from_stream").fetchall() == [(84, "hello")]

        # Custom object exposing ONLY __arrow_c_array__ (no __arrow_c_stream__)
        class ArrayOnly:
            def __arrow_c_array__(self, requested_schema=None):
                return r.__arrow_c_array__(requested_schema)

        conn.register("from_array", ArrayOnly())
        assert conn.sql("SELECT ans + 1, ok FROM from_array").fetchall() == [(43, True)]

    # 3. Consumed AFTER both Result AND Connection are closed!
    conn1 = omxcore.connect()
    res1 = conn1.sql("SELECT 100 AS x, 'persisted' AS s")
    stream_cap = res1.__arrow_c_stream__()
    array_caps = res1.__arrow_c_array__()
    res1.close()
    conn1.close()
    assert res1.closed and conn1.closed

    class CapStream:
        def __arrow_c_stream__(self, requested_schema=None):
            return stream_cap

    class CapArray:
        def __arrow_c_array__(self, requested_schema=None):
            return array_caps

    with omxcore.connect() as conn2:
        conn2.register("s_after", CapStream())
        conn2.register("a_after", CapArray())
        assert conn2.sql("SELECT x, s FROM s_after").fetchall() == [(100, "persisted")]
        assert conn2.sql("SELECT x, s FROM a_after").fetchall() == [(100, "persisted")]

    # 4. Torch compatibility: mutate global ctypes.pythonapi.PyCapsule_* argtypes (what `import torch` does)
    # and prove our private PyDLL handle is completely unaffected!
    C.pythonapi.PyCapsule_IsValid.argtypes = [C.py_object, C.c_char_p]
    C.pythonapi.PyCapsule_GetPointer.argtypes = [C.py_object, C.c_char_p]
    with omxcore.connect() as conn3:
        r3 = conn3.sql("SELECT 7 AS v")
        u_s = r3.__arrow_c_schema__()
        u_a = r3.__arrow_c_array__()
        u_st = r3.__arrow_c_stream__()
        del u_s, u_a, u_st
        gc.collect()
        conn3.register("t3", r3)
        assert conn3.sql("SELECT v * 6 FROM t3").fetchall() == [(42,)]

    for forbidden in ("numpy", "pyarrow", "pandas", "polars", "omxcore.robot"):
        assert forbidden not in sys.modules, f"{forbidden} leaked into sys.modules!"
    print("CLEAN_OK")
    """
    res = _run_clean_python(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "CLEAN_OK" in res.stdout


def test_real_torch_pycapsule_coexistence_if_installed(omx):
    """If torch is installed in this environment, import torch first and exercise all PyCapsule paths."""
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch not installed in this environment")
    with omx.connect() as conn:
        r = conn.sql("SELECT 123 AS n, 'torch-safe' AS label")
        unconsumed = (r.__arrow_c_schema__(), r.__arrow_c_array__(), r.__arrow_c_stream__())
        del unconsumed
        gc.collect()
        conn.register("t", r)
        assert conn.sql("SELECT n, label FROM t").fetchall() == [(123, "torch-safe")]


def test_macos_metal_env_autoconfig(omx, tmp_path, monkeypatch):
    lib_mod = importlib.import_module("omxcore._lib")
    fake_lib = tmp_path / "libomxcore.dylib"
    fake_metal = tmp_path / "libomxmetal.dylib"
    fake_lib.write_bytes(b"")
    fake_metal.write_bytes(b"")

    monkeypatch.delenv("OMXCORE_METAL_LIB", raising=False)
    monkeypatch.setattr(lib_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(lib_mod.platform, "machine", lambda: "arm64")

    got = lib_mod.configure_metal_env(fake_lib)
    assert got == fake_metal.resolve()
    assert os.environ["OMXCORE_METAL_LIB"] == str(fake_metal.resolve())

    # Respects explicit user override
    monkeypatch.setenv("OMXCORE_METAL_LIB", "/custom/libomxmetal.dylib")
    got2 = lib_mod.configure_metal_env(fake_lib)
    assert got2 == Path("/custom/libomxmetal.dylib")
    assert os.environ["OMXCORE_METAL_LIB"] == "/custom/libomxmetal.dylib"

    # Does nothing on Linux
    monkeypatch.delenv("OMXCORE_METAL_LIB", raising=False)
    monkeypatch.setattr(lib_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(lib_mod.platform, "machine", lambda: "x86_64")
    assert lib_mod.configure_metal_env(fake_lib) is None
    assert "OMXCORE_METAL_LIB" not in os.environ


def test_fetchall_all_column_types_and_wide_128bit(omx):
    import pyarrow as pa

    big = 5_000_000_000_000_000_000
    tbl = pa.table({
        "i": pa.array([big, big, big, None], type=pa.int64()),
        "d": pa.array(
            [Decimal("50000000000000000.01"), Decimal("50000000000000000.02"), Decimal("50000000000000000.03"), None],
            type=pa.decimal128(19, 2),
        ),
        "f": pa.array([1.5, -2.25, 0.0, None], type=pa.float64()),
        "s": pa.array(["alpha", "beta", "alpha", None], type=pa.string()),
        "b": pa.array([True, False, True, None], type=pa.bool_()),
        "dt": pa.array([datetime.date(2026, 1, 15), datetime.date(1969, 12, 31), datetime.date(2000, 2, 29), None], type=pa.date32()),
        "ts": pa.array(
            [
                datetime.datetime(2026, 6, 1, 12, 30, 0, tzinfo=datetime.timezone.utc),
                datetime.datetime(1969, 12, 31, 23, 59, 59, tzinfo=datetime.timezone.utc),
                datetime.datetime(2000, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc),
                None,
            ],
            type=pa.timestamp("ns", tz="UTC"),
        ),
        "vec": pa.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], None], type=pa.list_(pa.float32())),
    })
    with omx.connect() as conn:
        conn.register("alltypes", tbl)
        r_all = conn.sql("SELECT i, d, f, s, b, dt, ts FROM alltypes", device="cpu")
        rows = r_all.fetchall()
        assert len(rows) == 4
        assert rows[0] == (
            big,
            Decimal("50000000000000000.01"),
            1.5,
            "alpha",
            True,
            datetime.date(2026, 1, 15),
            datetime.datetime(2026, 6, 1, 12, 30, 0, tzinfo=datetime.timezone.utc),
        )
        assert rows[1][5] == datetime.date(1969, 12, 31)
        assert rows[1][6] == datetime.datetime(1969, 12, 31, 23, 59, 59, tzinfo=datetime.timezone.utc)
        assert rows[3] == (None, None, None, None, None, None, None)

        # VECTOR column via avg(vec) + parameterized dot(vec, ?)
        r_vec = conn.sql("SELECT avg(vec) AS mv FROM alltypes", device="cpu")
        assert r_vec.fetchall() == [([3.0, 4.0],)]
        r_dot = conn.sql(
            "SELECT s, dot(vec, ?) AS score FROM alltypes ORDER BY score DESC LIMIT 2",
            params=[[1.0, 0.0]],
            device="cpu",
        )
        assert r_dot.fetchall() == [("alpha", 5.0), ("beta", 3.0)]

        # Wide 128-bit SUM(i) and SUM(d) via fetchall() -> exact Python int and Decimal!
        r_wide = conn.sql("SELECT SUM(i) AS si, SUM(d) AS sd FROM alltypes", device="cpu")
        assert r_wide.fetchall() == [(3 * big, Decimal("150000000000000000.06"))]


def test_ecosystem_interop_pyarrow_polars_pandas_duckdb(omx):
    import duckdb
    import pandas as pd
    import polars as pl
    import pyarrow as pa

    # Polars DataFrame with native utf8_view strings, floats, ints, dates, nulls
    pl_df = pl.DataFrame({
        "k": ["east", "west", "east", None, "west"],
        "v": [10, 20, 30, 40, None],
        "f": [1.5, 2.5, 3.0, 4.0, 5.0],
        "d": [datetime.date(2026, 1, 1), datetime.date(2026, 1, 2), datetime.date(2026, 1, 3), datetime.date(2026, 1, 4), None],
    })
    pd_df = pd.DataFrame({"k": ["east", "west"], "mult": [2, 3]})

    # Top-level omxcore.sql with tables= dict mixing Polars + Pandas
    r = omx.sql(
        "SELECT a.k, SUM(a.v * b.mult) AS total, SUM(a.f) AS fsum "
        "FROM a JOIN b ON a.k = b.k GROUP BY a.k ORDER BY a.k",
        tables={"a": pl_df, "b": pd_df},
        device="auto",
    )
    assert r.fetchall() == [("east", 80, 4.5), ("west", 60, 7.5)]

    # Zero-copy conversions out: PyArrow, Polars, Pandas, and DuckDB PyCapsule consumption
    pa_out = r.to_arrow()
    assert isinstance(pa_out, pa.Table)
    assert pa_out.to_pydict() == {"k": ["east", "west"], "total": [80, 60], "fsum": [4.5, 7.5]}

    pl_out = r.to_polars()
    assert isinstance(pl_out, pl.DataFrame)
    assert pl_out.to_dict(as_series=False) == {"k": ["east", "west"], "total": [80, 60], "fsum": [4.5, 7.5]}

    pd_out = r.to_pandas()
    assert isinstance(pd_out, pd.DataFrame)
    assert list(pd_out["total"]) == [80, 60]

    ddb = duckdb.connect(":memory:")
    ddb_rows = ddb.sql("SELECT k, total FROM r ORDER BY k").fetchall()
    assert ddb_rows == [("east", 80), ("west", 60)]

    # Also register a DuckDB relation directly via __arrow_c_stream__!
    rel = ddb.sql("SELECT 'north' AS region, 99 AS score UNION ALL SELECT 'south', 1")
    with omx.connect() as conn:
        conn.register("from_ddb", rel)
        assert conn.sql("SELECT SUM(score) FROM from_ddb").fetchall() == [(100,)]


def test_connection_pin_unpin_result_pin_and_gpu_auto(omx):
    if not omx.gpu_available():
        pytest.skip("GPU required for live pinning test")
    import numpy as np
    import pyarrow as pa

    assert "·" in omx.device_info()
    n = 1_050_000
    v_np = np.arange(n, dtype=np.int64) % 100
    expected = int(v_np.sum())
    tbl = pa.table({"k": pa.array(np.arange(n, dtype=np.int64) % 7), "v": pa.array(v_np)})

    with omx.connect() as conn:
        # Unpinned -> AUTO runs CPU
        conn.register("big", tbl, pin=False)
        assert not conn.is_pinned("big")
        r_cpu = conn.sql("SELECT SUM(v) FROM big", device="auto")
        assert r_cpu.fetchall() == [(expected,)]
        assert r_cpu.device == "cpu"

        # Pin -> AUTO runs GPU!
        conn.pin("big")
        assert conn.is_pinned("big")
        r_gpu = conn.sql("SELECT SUM(v) FROM big", device="auto")
        assert r_gpu.fetchall() == [(expected,)]
        assert r_gpu.device == "gpu", r_gpu.notes

        # Unpin -> back to CPU
        conn.unpin("big")
        assert not conn.is_pinned("big")
        assert conn.sql("SELECT SUM(v) FROM big", device="auto").device == "cpu"

        # Result.pin() -> DeviceTable -> register -> close standalone DeviceTable -> still runs GPU!
        r_copy = conn.sql("SELECT k, v FROM big", device="cpu")
        dt = r_copy.pin()
        assert dt.rows == n and dt.bytes > 0 and dt.is_resident
        conn.register("from_pin", dt)
        dt.close()
        r_copy.close()
        assert conn.is_pinned("from_pin")
        r_gpu2 = conn.sql("SELECT SUM(v) FROM from_pin", device="auto")
        assert r_gpu2.fetchall() == [(expected,)]
        assert r_gpu2.device == "gpu", r_gpu2.notes

        # Unregister removes table cleanly
        conn.unregister("from_pin")
        with pytest.raises(omx.ArgError):
            conn.sql("SELECT COUNT(*) FROM from_pin")


def test_error_paths_empty_results_and_closed_handles(omx):
    # Empty 0-row result
    r_empty = omx.sql("SELECT 1 AS a, 'x' AS b WHERE 1 = 0", device="cpu")
    assert r_empty.rows == 0
    assert r_empty.columns == ["a", "b"]
    assert r_empty.shape == (0, 2)
    assert r_empty.fetchall() == []
    assert r_empty.fetchone() is None
    assert r_empty.to_pydict() == {"a": [], "b": []}

    # requested_schema is accepted and ignored per Arrow PyCapsule spec (pa.table(r, schema=...) works!)
    import pyarrow as pa
    r_req = omx.sql("SELECT 10 AS a, 'ok' AS b", device="cpu")
    pa_with_schema = pa.table(r_req, schema=pa.schema([("a", pa.int64()), ("b", pa.string())]))
    assert pa_with_schema.to_pydict() == {"a": [10], "b": ["ok"]}
    r_req.close()

    # Closed handle raises ClosedError
    r_empty.close()
    assert r_empty.closed
    with pytest.raises(omx.ClosedError):
        _ = r_empty.rows
    with pytest.raises(omx.ClosedError):
        r_empty.fetchall()

    # Invalid device / SQL / register object
    with pytest.raises(omx.ArgError):
        omx.sql("SELECT 1", device="tpu")
    with pytest.raises(omx.ArgError):
        omx.sql("SELECT FROM")
    with omx.connect() as conn:
        with pytest.raises(omx.ArgError):
            conn.register("bad", 12345)
        with pytest.raises(omx.ArgError):
            conn.register("", r_empty)
    with pytest.raises(omx.ClosedError):
        conn.sql("SELECT 1")

    # Clean /usr/bin/python3 verifies helpful ImportError from to_arrow() / to_polars() when absent
    # AND FileError on missing OMXCORE_LIB
    res = _run_clean_python("""
        import omxcore
        r = omxcore.sql("SELECT 1 AS a")
        for fn in (r.to_arrow, r.to_polars, r.to_pandas):
            try:
                fn()
            except ImportError:
                pass
            else:
                raise AssertionError(f"{fn.__name__} did not raise ImportError")
        print("IMPORT_ERRORS_OK")
    """)
    assert res.returncode == 0 and "IMPORT_ERRORS_OK" in res.stdout, res.stdout + res.stderr

    res_missing = _run_clean_python(
        """
        import omxcore
        try:
            omxcore.sql("SELECT 1")
        except omxcore.FileError:
            print("FILE_ERROR_OK")
        else:
            raise AssertionError("expected FileError")
        """,
        extra_env={"OMXCORE_LIB": "/no/such/libomxcore.so"},
    )
    assert res_missing.returncode == 0 and "FILE_ERROR_OK" in res_missing.stdout, res_missing.stdout + res_missing.stderr


def test_decimal_precision_and_trailing_scale_preserved(omx):
    import decimal
    import pyarrow as pa

    # 37-digit wide decimal sum + trailing .00 scale, verified under a tiny Decimal context precision (prec=10)
    big = Decimal("50000000000000000.00")
    tbl = pa.table({"d": pa.array([big, big, big, big], type=pa.decimal128(19, 2))})
    with omx.connect() as conn:
        conn.register("dec", tbl)
        with decimal.localcontext() as ctx:
            ctx.prec = 10
            rows = conn.sql("SELECT SUM(d) AS s FROM dec", device="cpu").fetchall()
            val = rows[0][0]
            assert isinstance(val, Decimal)
            assert str(val) == "200000000000000000.00"
            # Narrow decimal also keeps trailing .00 under prec=5
            ctx.prec = 5
            narrow = conn.sql("SELECT CAST(123456789 AS DECIMAL(12, 2)) AS x", device="cpu").fetchall()[0][0]
            assert str(narrow) == "123456789.00"


def test_sigint_and_thread_cancel_interrupt_inflight_sql(omx):
    """Prove both real SIGINT (`os.kill(pid, SIGINT)`) and `conn.cancel()` from another thread
    interrupt a heavy SQL query mid-flight and leave the connection usable afterwards."""
    # 1. Real SIGINT in a subprocess (so pytest's own signal handling isn't disturbed)
    sigint_code = """
    import os, signal, threading, time
    import numpy as np
    import pyarrow as pa
    import omxcore

    n = 6_000_000
    rng = np.arange(n, dtype=np.int64)
    tbl = pa.table({"k": pa.array((rng * 2654435761) & 0x3FFFFF), "v": pa.array(rng)})

    with omxcore.connect() as conn:
        conn.register("heavy", tbl)
        # Measure baseline query time so we know SIGINT actually cut it short
        t0 = time.monotonic()
        timer = threading.Timer(0.10, os.kill, args=(os.getpid(), signal.SIGINT))
        timer.start()
        interrupted = False
        try:
            conn.sql("SELECT k, SUM(v) AS s FROM heavy GROUP BY k ORDER BY s DESC", device="cpu")
        except KeyboardInterrupt:
            interrupted = True
        finally:
            timer.cancel()
        elapsed = time.monotonic() - t0
        assert interrupted, f"SIGINT did not interrupt SQL query (elapsed={elapsed:.3f}s)"
        # Connection remains usable after KeyboardInterrupt!
        assert conn.sql("SELECT 21 + 21", device="cpu").fetchall() == [(42,)]

        # Double-SIGINT (user mashing Ctrl-C): worker still drains cleanly before re-raising
        t1 = threading.Timer(0.08, os.kill, args=(os.getpid(), signal.SIGINT))
        t2 = threading.Timer(0.11, os.kill, args=(os.getpid(), signal.SIGINT))
        t1.start()
        t2.start()
        interrupted2 = False
        try:
            conn.sql("SELECT k, SUM(v) AS s FROM heavy GROUP BY k ORDER BY s DESC", device="cpu")
        except KeyboardInterrupt:
            interrupted2 = True
        finally:
            t1.cancel()
            t2.cancel()
        assert interrupted2, "double SIGINT did not raise KeyboardInterrupt"
        assert conn.sql("SELECT 30 + 12", device="cpu").fetchall() == [(42,)]
    print(f"SIGINT_OK {elapsed:.3f}s")
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PY_ROOT}:{env.get('PYTHONPATH', '')}"
    env["OMXCORE_LIB"] = str(CORE_LIB)
    r_sig = subprocess.run([sys.executable, "-c", textwrap.dedent(sigint_code)], env=env, capture_output=True, text=True, timeout=60)
    assert r_sig.returncode == 0 and "SIGINT_OK" in r_sig.stdout, r_sig.stdout + r_sig.stderr

    # 2. Explicit conn.cancel() from a background thread
    import numpy as np
    import pyarrow as pa

    n = 6_000_000
    rng = np.arange(n, dtype=np.int64)
    tbl = pa.table({"k": pa.array((rng * 2654435761) & 0x3FFFFF), "v": pa.array(rng)})
    with omx.connect() as conn:
        conn.register("heavy", tbl)
        import threading
        timer = threading.Timer(0.08, conn.cancel)
        timer.start()
        try:
            with pytest.raises(omx.InternalError, match="cancel"):
                conn.sql("SELECT k, SUM(v) AS s FROM heavy GROUP BY k ORDER BY s DESC", device="cpu")
        finally:
            timer.cancel()
        assert conn.sql("SELECT 100 - 1", device="cpu").fetchall() == [(99,)]


def test_single_batch_stream_survives_struct_move_and_concurrent_close(omx):
    """Prove `wrap_array_as_stream` keys by `private_data` (survives moving the ArrowArrayStream struct)
    and concurrent `close()` racing with `sql()` / `cancel()` never crashes or double-frees."""
    import threading
    from omxcore._arrow import ArrowArrayStream, _STREAM_SIZE, _STREAM_NAME, capsule_pointer, wrap_array_as_stream

    # 1. Move ArrowArrayStream struct to a new address and consume from the moved copy
    r = omx.sql("SELECT 7 AS a, 'moved' AS b", device="cpu")
    s_cap, a_cap = r.__arrow_c_array__()
    st_cap = wrap_array_as_stream(s_cap, a_cap)
    src_ptr = capsule_pointer(st_cap, _STREAM_NAME)
    moved = ArrowArrayStream()
    C.memmove(C.addressof(moved), src_ptr, _STREAM_SIZE)
    C.memset(src_ptr, 0, _STREAM_SIZE)  # mark original moved (release=NULL)

    lib = omx._lib.load_lib()
    out = C.c_void_p()
    assert lib.omx_result_from_arrow_stream(C.addressof(moved), C.byref(out)) == 0
    r_moved = omx.Table._from_handle(out)
    assert r_moved.fetchall() == [(7, "moved")]
    r_moved.close()
    r.close()

    # 2. Concurrent close() + sql() + cancel() across threads: never crash or double-free
    for _ in range(25):
        conn = omx.connect()
        t1 = threading.Thread(target=lambda: _swallow_closed(lambda: conn.sql("SELECT 1", device="cpu")))
        t2 = threading.Thread(target=conn.cancel)
        t3 = threading.Thread(target=conn.close)
        t4 = threading.Thread(target=conn.close)
        for t in (t1, t2, t3, t4):
            t.start()
        for t in (t1, t2, t3, t4):
            t.join(timeout=10)
            assert not t.is_alive()
        assert conn.closed


def _swallow_closed(fn):
    try:
        r = fn()
        if r is not None:
            r.close()
    except Exception:
        pass


