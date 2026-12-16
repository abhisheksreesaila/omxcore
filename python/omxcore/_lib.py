"""omxcore._lib: zero-dependency ctypes loader for libomxcore.{so,dylib}."""
from __future__ import annotations

import ctypes as C
import os
import platform
import threading
from pathlib import Path

from ._errors import BudgetError, FileError, OmxError, from_status

CORE_ABI_VERSION = 1

OMX_OK = 0
OMX_DEVICE_AUTO = -1
OMX_DEVICE_CPU = 0
OMX_DEVICE_GPU = 1

OMX_KIND_INT = 0
OMX_KIND_DECIMAL = 1
OMX_KIND_TEXT = 2
OMX_KIND_DATE = 3
OMX_KIND_BOOL = 4
OMX_KIND_FLOAT = 5
OMX_KIND_VECTOR = 6
OMX_KIND_TIMESTAMP = 7

_DEVICES = {
    "auto": OMX_DEVICE_AUTO,
    "cpu": OMX_DEVICE_CPU,
    "gpu": OMX_DEVICE_GPU,
    "cuda": OMX_DEVICE_GPU,
    "cuda:0": OMX_DEVICE_GPU,
    "metal": OMX_DEVICE_GPU,
}

_lock = threading.Lock()
_cached_lib: C.CDLL | None = None
_cached_path: Path | None = None


def _lib_filename() -> str:
    return "libomxcore.dylib" if platform.system() == "Darwin" else "libomxcore.so"


def library_path() -> Path:
    """Locate libomxcore.{so,dylib}: OMXCORE_LIB -> wheel _libs/ -> package dir -> checkout build/."""
    env = os.environ.get("OMXCORE_LIB")
    if env:
        return Path(env).expanduser().resolve()
    name = _lib_filename()
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "_libs" / name,
        pkg_dir / name,
        pkg_dir.parent.parent / "build" / name,
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    return candidates[-1].resolve()


def configure_metal_env(lib_path: Path) -> Path | None:
    """On macOS arm64, point OMXCORE_METAL_LIB at the bundled libomxmetal.dylib beside libomxcore.dylib."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    if os.environ.get("OMXCORE_METAL_LIB"):
        return Path(os.environ["OMXCORE_METAL_LIB"])
    metal = lib_path.resolve().parent / "libomxmetal.dylib"
    if metal.exists():
        os.environ["OMXCORE_METAL_LIB"] = str(metal)
        return metal
    return None


def _bind_signatures(lib: C.CDLL) -> None:
    vp = C.c_void_p
    p_vp = C.POINTER(C.c_void_p)
    cp = C.c_char_p
    i32 = C.c_int32
    i64 = C.c_int64
    u8p = C.POINTER(C.c_uint8)
    i64p = C.POINTER(C.c_int64)
    f64p = C.POINTER(C.c_double)
    f32p = C.POINTER(C.c_float)

    sigs: dict[str, tuple[object, list[object]]] = {
        "omx_abi_version": (i32, []),
        "omx_status_name": (cp, [i32]),
        "omx_last_error": (cp, []),
        "omx_last_error_hint": (cp, []),
        "omx_last_error_budget": (i32, [i64p]),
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
        "omx_result_column_dim": (i64, [vp, i64]),
        "omx_result_column_is_wide": (i32, [vp, i64]),
        "omx_result_valid": (i32, [vp, i64, u8p, i64]),
        "omx_result_int64": (i32, [vp, i64, i64p, i64]),
        "omx_result_wide_int128": (i32, [vp, i64, i64p, i64p, i64]),
        "omx_result_float64": (i32, [vp, i64, f64p, i64]),
        "omx_result_vectors": (i32, [vp, i64, f32p, i64]),
        "omx_result_word_count": (i64, [vp, i64]),
        "omx_result_word": (cp, [vp, i64, i64]),
        "omx_result_column_data": (vp, [vp, i64]),
        "omx_result_arrow": (i32, [vp, vp, vp]),
        "omx_result_arrow_stream": (i32, [vp, i64, vp]),
        "omx_result_from_arrow_stream": (i32, [vp, p_vp]),
        "omx_sql": (i32, [cp, vp, vp, i64, vp, vp, i64, p_vp]),
        "omx_sql_device": (i32, [cp, vp, vp, i64, vp, vp, i64, i64, p_vp]),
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
    for name, (restype, argtypes) in sigs.items():
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = argtypes


def load_lib() -> C.CDLL:
    global _cached_lib, _cached_path
    with _lock:
        if _cached_lib is not None:
            return _cached_lib
        path = library_path()
        if not path.exists():
            raise FileError(
                f"omxcore shared library not found at {path}",
                hint="run `pixi run bash scripts/build_capi.sh` or set OMXCORE_LIB",
                status=-5,
            )
        configure_metal_env(path)
        lib = C.CDLL(str(path))
        try:
            abi_fn = lib.omx_abi_version
        except AttributeError as exc:
            raise OmxError(
                f"omxcore ABI mismatch: {path} does not export omx_abi_version (expected ABI {CORE_ABI_VERSION})",
                hint="rebuild libomxcore with `pixi run bash scripts/build_capi.sh`",
                status=-8,
            ) from exc
        abi_fn.restype = C.c_int32
        abi_fn.argtypes = []
        ver = int(abi_fn())
        if ver != CORE_ABI_VERSION:
            raise OmxError(
                f"omxcore ABI mismatch: library reports {ver}, Python expects {CORE_ABI_VERSION}",
                status=-8,
            )
        _bind_signatures(lib)
        _cached_lib = lib
        _cached_path = path
        return lib


def check(lib: C.CDLL, rc: int) -> None:
    if rc == OMX_OK:
        return
    raw_msg = lib.omx_last_error()
    raw_hint = lib.omx_last_error_hint()
    msg = raw_msg.decode("utf-8", errors="replace") if raw_msg else ""
    hint = raw_hint.decode("utf-8", errors="replace") if raw_hint else ""
    budget = None
    if rc == BudgetError.status:
        out3 = (C.c_int64 * 3)()
        if lib.omx_last_error_budget(out3):
            budget = (int(out3[0]), int(out3[1]), int(out3[2]))
    raise from_status(int(rc), msg, hint=hint, budget=budget)


def parse_device(device: str | int) -> int:
    if isinstance(device, int) and not isinstance(device, bool):
        if device in (OMX_DEVICE_AUTO, OMX_DEVICE_CPU, OMX_DEVICE_GPU):
            return device
        raise from_status(-1, f"invalid device code {device!r} (expected 'auto', 'cpu', or 'gpu')")
    if isinstance(device, str):
        key = device.strip().lower()
        if key in _DEVICES:
            return _DEVICES[key]
    raise from_status(-1, f"invalid device {device!r} (expected 'auto', 'cpu', or 'gpu')")
