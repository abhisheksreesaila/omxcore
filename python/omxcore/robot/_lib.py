"""The engine's robot primitives through their C interface (F-230): a thin ctypes layer over libomxcore.{so,dylib}.

The C library (include/omxcore.h + include/omxcore_robot.h, built by `pixi run bash scripts/build_capi.sh`) is the
engine's public API; this module is one client of it, with the same rules as any other (docs/c-api.md). No torch is
imported here.

    from omxcore.robot.native import VectorIndex, Video, UNIT_GROUP_MEAN
    idx = VectorIndex(768, model_id="google/embeddinggemma-2", normalized=True)
    idx.add_rows(vectors, groups)                    # float32 (n, 768), int64 (n,) or None
    idx.build(gpu=True)
    ids, scores = idx.search(q, k=10, unit=UNIT_GROUP_MEAN, keep=bool_mask, exclude=[3, 9])
    with Video(path) as v:
        frames = v.frames([0.0, 1.5])                # uint8 (2, 3, H, W) on the host (NumPy)
    with Dataset(lerobot_folder) as ds:              # F-227: a LeRobot v3 dataset opened where it sits
        ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task")     # a pyarrow Table
        ds.frames(3, [0.0, 0.5])                     # uint8 (2, 3, H, W): episode 3's first camera
        with v.frames_device([0.0, 1.5]) as dev:     # on the GPU: torch.as_tensor(dev, device="cuda") is zero copy
            ...                                      # leaving the block waits for torch's work on it, then frees it

The library is found at $OMXCORE_ROBOT_LIB, else $OMXCORE_LIB, else the bundled wheel library (`omxcore/_libs/libomxcore.{so,dylib}`)
or `build/libomxcore.{so,dylib}` of this checkout. Errors raise the
`omxcore.robot.errors` class of the C status (F-234: `ArgError` a ValueError, `FileError` a FileNotFoundError,
`BudgetError` a MemoryError with `.needed` / `.available` / `.max_frames`, ...; all `OmxError` with `.status`, `.code`,
`.message`, `.hint`). Every method of a closed object raises `ClosedError` (a ValueError), as a closed file does.
`EngineError` and `NoGPUError` stay importable from here (EngineError is OmxError).
"""
from __future__ import annotations

import ctypes as C
import contextlib
import sys
import os
import threading
from pathlib import Path

import numpy as np

from .errors import (STATUS, OmxError, EngineError, NoGPUError, ClosedError, ArgError, FileError, UnsupportedError,
                     from_status)

UNIT_ROWS, UNIT_GROUP_MAX, UNIT_GROUP_MEAN = 0, 1, 2
DEVICE_AUTO, DEVICE_CPU, DEVICE_GPU = -1, 0, 1
ASOF_BACKWARD, ASOF_FORWARD, ASOF_NEAREST = 0, 1, 2
MAX_K = 512
ABI_VERSION = 2
_UNITS = {"rows": UNIT_ROWS, "moment": UNIT_ROWS, "group_max": UNIT_GROUP_MAX, "max": UNIT_GROUP_MAX,
          "group_mean": UNIT_GROUP_MEAN, "mean": UNIT_GROUP_MEAN}
_DEVICES = {"auto": DEVICE_AUTO, "cpu": DEVICE_CPU, "gpu": DEVICE_GPU, "cuda": DEVICE_GPU, "cuda:0": DEVICE_GPU}
_DIRECTIONS = {"backward": ASOF_BACKWARD, "forward": ASOF_FORWARD, "nearest": ASOF_NEAREST}


class _Handle:
    """An owned C handle: `_live()` is it, or ClosedError once closed."""
    _h = None

    def _live(self) -> C.c_void_p:
        h = getattr(self, "_h", None)
        if h is None or not h.value:
            raise ClosedError(f"this {type(self).__name__} is closed")
        return h

    @property
    def closed(self) -> bool:
        h = getattr(self, "_h", None)
        return h is None or not h.value

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def library_path() -> Path:
    env = os.environ.get("OMXCORE_ROBOT_LIB")
    if env:
        return Path(env).expanduser().resolve()
    env_core = os.environ.get("OMXCORE_LIB")
    if env_core:
        return Path(env_core).expanduser().resolve()
    ext = "dylib" if sys.platform == "darwin" else "so"
    here = Path(__file__).resolve()
    pkg_parent = here.parent.parent  # python/omxcore/
    candidates = [
        pkg_parent / "_libs" / f"libomxcore.{ext}",
        pkg_parent / f"libomxcore.{ext}",
    ]
    checkout_root: Path | None = None
    for p in here.parents:
        if (p / "include" / "omxcore.h").exists():
            checkout_root = p
            candidates.append(p / "build" / f"libomxcore.{ext}")
            candidates.append(p / "build" / f"libomxcore_robot.{ext}")
            break
    for c in candidates:
        if c.exists():
            return c.resolve()
    if checkout_root is not None:
        return (checkout_root / "build" / f"libomxcore.{ext}").resolve()
    return (pkg_parent / "_libs" / f"libomxcore.{ext}").resolve()


_lib = None
_ARROW_SIG = {
    "omx_result_arrow": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_void_p]),
    "omx_result_arrow_stream": (C.c_int32, [C.c_void_p, C.c_int64, C.c_void_p]),
    "omx_dataset_table_arrow": (C.c_int32, [C.c_void_p, C.c_char_p, C.c_void_p, C.c_void_p]),
    "omx_dataset_table_arrow_stream": (C.c_int32, [C.c_void_p, C.c_char_p, C.c_int64, C.c_void_p]),
    "omx_result_column_data": (C.c_void_p, [C.c_void_p, C.c_int64]),
}
_STREAM_BYTES = 40                                     # sizeof(struct ArrowArrayStream)
# ---- plugins (F-238): the registry's calls (robot/plugins.py uses them); an ABI 2 library built before F-238 lacks them
_PLUGIN_SIG = {
    "omx_plugin_register": (C.c_int32, [C.c_void_p]),
    "omx_plugin_load": (C.c_int32, [C.c_char_p]),
    "omx_plugin_count": (C.c_int64, [C.c_int32]),
    "omx_plugin_at": (C.c_void_p, [C.c_int32, C.c_int64]),
    "omx_plugin_find": (C.c_void_p, [C.c_int32, C.c_char_p]),
    "omx_plugin_info_json": (C.c_char_p, [C.c_void_p]),
    "omx_plugin_registry_json": (C.c_char_p, []),
}
# ---- readers (F-241): a reader by name, its facts, and any Arrow stream in; a library built before F-241 lacks them
_READER_SIG = {
    "omx_dataset_open_with": (C.c_int32, [C.c_char_p, C.c_char_p, C.c_void_p]),
    "omx_dataset_reader": (C.c_char_p, [C.c_void_p]),
    "omx_dataset_info_json": (C.c_char_p, [C.c_void_p]),
    "omx_result_from_arrow_stream": (C.c_int32, [C.c_void_p, C.c_void_p]),
}
# ---- decoders (F-240): the decoder choice; a library built before F-240 lacks them (NVDEC only then)
_DECODER_SIG = {
    "omx_dataset_set_decoder": (C.c_int32, [C.c_void_p, C.c_char_p]),
    "omx_video_open_with": (C.c_int32, [C.c_char_p, C.c_char_p, C.c_void_p]),
    "omx_video_decoder": (C.c_char_p, [C.c_void_p]),
}
# ---- vectors in SQL & GPU vector handoff (F-245)
_F245_SIG = {
    "omx_vec_add_rows_device": (C.c_int32, [C.c_void_p, C.c_size_t, C.c_int64, C.c_int64, C.c_void_p]),
    "omx_sql": (C.c_int32, [C.c_char_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_void_p, C.c_void_p, C.c_int64, C.c_void_p]),
}
# ---- device-explicit SQL & delta_timestamps ASOF horizon windows (F-249)
_F249_SIG = {
    "omx_dataset_sql_device": (C.c_int32, [C.c_void_p, C.c_char_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_void_p]),
    "omx_sql_device": (C.c_int32, [C.c_char_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_void_p]),
    "omx_dataset_windows": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_int64, C.c_void_p, C.c_int64, C.c_void_p, C.c_char_p, C.c_char_p, C.c_double, C.c_int64, C.c_int64, C.c_void_p]),
    "omx_asof_windows": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_char_p, C.c_char_p, C.c_void_p, C.c_int64, C.c_double, C.c_int64, C.c_int64, C.c_void_p]),
}
# ---- native MCAP reader & reader options (F-250)
_F250_SIG = {
    "omx_dataset_open_options": (C.c_int32, [C.c_char_p, C.c_char_p, C.c_char_p, C.c_void_p]),
    "omx_mcap_topic_table": (C.c_int32, [C.c_char_p, C.c_char_p, C.c_int32, C.c_int64, C.c_int32, C.c_int64, C.c_void_p, C.c_void_p, C.c_void_p]),
}
# ---- streaming training DataLoader (F-251)
LOADER_DEVICE_AUTO, LOADER_DEVICE_CPU, LOADER_DEVICE_GPU = 0, 1, 2
LOADER_DTYPE_F32, LOADER_DTYPE_BF16, LOADER_DTYPE_I64, LOADER_DTYPE_F64, LOADER_DTYPE_BOOL = 0, 1, 2, 3, 4


class _LoaderOptions(C.Structure):
    _fields_ = [
        ("size", C.c_int64),
        ("batch_size", C.c_int64),
        ("has_cameras", C.c_int64),
        ("cameras", C.c_void_p),
        ("n_cameras", C.c_int64),
        ("cam_deltas", C.c_void_p),
        ("cam_n_deltas", C.c_void_p),
        ("n_cam_deltas", C.c_int64),
        ("disable_state", C.c_int64),
        ("state_col", C.c_char_p),
        ("state_deltas", C.c_void_p),
        ("n_state_deltas", C.c_int64),
        ("disable_action", C.c_int64),
        ("action_col", C.c_char_p),
        ("action_deltas", C.c_void_p),
        ("n_action_deltas", C.c_int64),
        ("has_crop", C.c_int64),
        ("crop_top", C.c_int64),
        ("crop_left", C.c_int64),
        ("crop_height", C.c_int64),
        ("crop_width", C.c_int64),
        ("resize_height", C.c_int64),
        ("resize_width", C.c_int64),
        ("dtype", C.c_int64),
        ("has_norm", C.c_int64),
        ("mean", C.c_double * 3),
        ("std", C.c_double * 3),
        ("episodes", C.c_void_p),
        ("n_episodes", C.c_int64),
        ("where", C.c_char_p),
        ("shuffle", C.c_int64),
        ("seed", C.c_uint64),
        ("drop_last", C.c_int64),
        ("prefetch", C.c_int64),
        ("device", C.c_int64),
        ("has_gpu_budget", C.c_int64),
        ("gpu_budget", C.c_int64),
        ("has_tolerance", C.c_int64),
        ("tolerance_sec", C.c_double),
        ("has_direction", C.c_int64),
        ("direction", C.c_int64),
        ("decoder", C.c_char_p),
    ]


_F251_SIG = {
    "omx_loader_create": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_void_p]),
    "omx_loader_free": (None, [C.c_void_p]),
    "omx_loader_anchor_count": (C.c_int64, [C.c_void_p]),
    "omx_loader_batch_count": (C.c_int64, [C.c_void_p]),
    "omx_loader_on_gpu": (C.c_int32, [C.c_void_p]),
    "omx_loader_epoch": (C.c_int64, [C.c_void_p]),
    "omx_loader_set_epoch": (C.c_int32, [C.c_void_p, C.c_int64]),
    "omx_loader_reset": (C.c_int32, [C.c_void_p]),
    "omx_loader_next": (C.c_int32, [C.c_void_p, C.c_void_p]),
    "omx_batch_free": (None, [C.c_void_p]),
    "omx_batch_size": (C.c_int64, [C.c_void_p]),
    "omx_batch_on_gpu": (C.c_int32, [C.c_void_p]),
    "omx_batch_device_id": (C.c_int64, [C.c_void_p]),
    "omx_batch_tensor_count": (C.c_int64, [C.c_void_p]),
    "omx_batch_tensor_name": (C.c_char_p, [C.c_void_p, C.c_int64]),
    "omx_batch_find_tensor": (C.c_int64, [C.c_void_p, C.c_char_p]),
    "omx_batch_tensor_ptr": (C.c_size_t, [C.c_void_p, C.c_int64]),
    "omx_batch_tensor_dtype": (C.c_int64, [C.c_void_p, C.c_int64]),
    "omx_batch_tensor_bytes": (C.c_int64, [C.c_void_p, C.c_int64]),
    "omx_batch_tensor_ndim": (C.c_int64, [C.c_void_p, C.c_int64]),
    "omx_batch_tensor_shape": (C.c_int32, [C.c_void_p, C.c_int64, C.c_void_p, C.c_int64]),
    "omx_batch_tensor_copy_to_host": (C.c_int32, [C.c_void_p, C.c_int64, C.c_void_p, C.c_int64]),
}


def has_readers() -> bool:
    """Whether the library opens datasets through reader plugins (F-241: omx_dataset_open_with)."""
    return hasattr(lib(), "omx_dataset_open_with")


def has_arrow() -> bool:
    """Whether the library exports tables through the Arrow C Data Interface (F-235); else Result copies column by column."""
    return hasattr(lib(), "omx_result_arrow_stream")


def _import_stream(export):
    """A pyarrow RecordBatchReader over the ArrowArrayStream that `export(address)` fills (pyarrow moves the struct out, so this
    buffer may go at once; the stream and every batch keep the engine's columns alive until pyarrow releases them)."""
    import pyarrow as pa
    st = (C.c_byte * _STREAM_BYTES)()
    _check(export(C.addressof(st)))
    return pa.RecordBatchReader._import_from_c(C.addressof(st))


def lib() -> C.CDLL:
    """The loaded C library, its signatures declared once."""
    global _lib
    if _lib is not None:
        return _lib
    p = library_path()
    if not p.exists():
        raise FileError(f"{p} is not built", hint="run `pixi run bash scripts/build_capi.sh` (or point "
                        "OMXCORE_ROBOT_LIB / OMXCORE_LIB at the library)")
    if sys.platform == "darwin" and not os.environ.get("OMXCORE_METAL_LIB"):
        metal = p.resolve().parent / "libomxmetal.dylib"
        if metal.exists():
            os.environ["OMXCORE_METAL_LIB"] = str(metal)
    L = C.CDLL(str(p))
    i32, i64, ptr, f64 = C.c_int32, C.c_int64, C.c_void_p, C.c_double
    sig = {
        "omx_robot_abi_version": (i32, []), "omx_last_error": (C.c_char_p, []),
        "omx_last_error_hint": (C.c_char_p, []), "omx_last_error_budget": (i32, [ptr]), "omx_status_name": (C.c_char_p, [i32]),
        "omx_gpu_available": (i32, []), "omx_nvdec_available": (i32, []),
        "omx_vec_create": (i32, [i64, ptr]), "omx_vec_free": (None, [ptr]),
        "omx_vec_add_rows": (i32, [ptr, ptr, i64, ptr]), "omx_vec_build": (i32, [ptr, i64]),
        "omx_vec_dim": (i64, [ptr]), "omx_vec_rows": (i64, [ptr]), "omx_vec_groups": (i64, [ptr]),
        "omx_vec_on_gpu": (i32, [ptr]), "omx_vec_group_vector": (i32, [ptr, ptr, i64, ptr]),
        "omx_vec_search": (i32, [ptr, ptr, i64, i64, i64, ptr, i64, ptr, i64, i64, ptr, ptr, ptr]),
        "omx_vec_set_embedder": (i32, [ptr, C.c_char_p, i64, i64]), "omx_vec_model_id": (C.c_char_p, [ptr]),
        "omx_vec_normalized": (i32, [ptr]),
        "omx_video_open": (i32, [C.c_char_p, ptr]), "omx_video_free": (None, [ptr]),
        "omx_video_width": (i64, [ptr]), "omx_video_height": (i64, [ptr]), "omx_video_frame_count": (i64, [ptr]),
        "omx_video_duration": (f64, [ptr]), "omx_video_frames": (i32, [ptr, ptr, i64, ptr, i64]),
        "omx_video_frames_device": (i32, [ptr, ptr, i64, ptr]), "omx_frames_device_ptr": (C.c_size_t, [ptr]),
        "omx_frames_shape": (i32, [ptr, ptr]), "omx_frames_device_id": (i64, [ptr]),
        "omx_frames_copy_to_host": (i32, [ptr, ptr, i64]), "omx_frames_free": (None, [ptr]),
        "omx_dataset_open": (i32, [C.c_char_p, ptr]), "omx_dataset_free": (None, [ptr]),
        "omx_dataset_episodes": (i64, [ptr]), "omx_dataset_frame_count": (i64, [ptr]), "omx_dataset_fps": (f64, [ptr]),
        "omx_dataset_robot": (C.c_char_p, [ptr]), "omx_dataset_camera_count": (i64, [ptr]),
        "omx_dataset_camera": (C.c_char_p, [ptr, i64]),
        "omx_dataset_decoders_open": (i64, [ptr]),
        "omx_dataset_decoders_made": (i64, [ptr]),
        "omx_dataset_sql": (i32, [ptr, C.c_char_p, ptr, ptr, i64, ptr]), "omx_dataset_table": (i32, [ptr, C.c_char_p, ptr]),
        "omx_dataset_frames": (i32, [ptr, C.c_char_p, ptr, ptr, i64, ptr, i64]),
        "omx_dataset_frames_device": (i32, [ptr, C.c_char_p, ptr, ptr, i64, ptr]),
        "omx_dataset_frame_size": (i32, [ptr, C.c_char_p, i64, ptr]),
        "omx_result_free": (None, [ptr]), "omx_result_rows": (i64, [ptr]), "omx_result_columns": (i64, [ptr]),
        "omx_result_column_name": (i64, [ptr, i64, ptr, i64]), "omx_result_column_kind": (i64, [ptr, i64]),
        "omx_result_column_scale": (i64, [ptr, i64]), "omx_result_column_dim": (i64, [ptr, i64]),
        "omx_result_valid": (i32, [ptr, i64, ptr, i64]), "omx_result_int64": (i32, [ptr, i64, ptr, i64]),
        "omx_result_float64": (i32, [ptr, i64, ptr, i64]), "omx_result_vectors": (i32, [ptr, i64, ptr, i64]),
        "omx_result_word_count": (i64, [ptr, i64]), "omx_result_word": (C.c_char_p, [ptr, i64, i64]),
        "omx_dataset_export": (i32, [ptr, ptr, i64, C.c_char_p]),
        "omx_dataset_export_moments": (i32, [ptr, ptr, ptr, ptr, i64, C.c_char_p]),
    }
    L.omx_robot_abi_version.restype, L.omx_robot_abi_version.argtypes = i32, []
    if L.omx_robot_abi_version() != ABI_VERSION:       # before the other names: an older library lacks some of them
        raise ImportError(f"{p}: ABI {L.omx_robot_abi_version()}, this module speaks {ABI_VERSION} (rebuild it: "
                          "`pixi run bash scripts/build_robot_capi.sh`)")
    for name, (res, args) in sig.items():
        f = getattr(L, name)
        f.restype, f.argtypes = res, args
    for name, (res, args) in _ARROW_SIG.items():       # F-235; an ABI 2 library built before it lacks them: the copy path then
        if hasattr(L, name):
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
    for name, (res, args) in (list(_PLUGIN_SIG.items()) + list(_DECODER_SIG.items()) + list(_READER_SIG.items())
                              + list(_F245_SIG.items()) + list(_F249_SIG.items()) + list(_F250_SIG.items())
                              + list(_F251_SIG.items())):
        if hasattr(L, name):
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
    _lib = L
    return L


def _c_device(device) -> int:
    """Map None / 'auto' / 'cpu' / 'gpu' / 'cuda' / 'cuda:0' (or OMX_DEVICE_* ints) to C OMX_DEVICE_*."""
    if device is None:
        return DEVICE_AUTO
    if isinstance(device, (int, np.integer)) and not isinstance(device, bool):
        d = int(device)
        if d in (DEVICE_AUTO, DEVICE_CPU, DEVICE_GPU):
            return d
        raise ArgError(f"device {device}: expected -1 (auto), 0 (cpu), or 1 (gpu)")
    s = str(device).strip().lower()
    if s in _DEVICES:
        return _DEVICES[s]
    if s.startswith("cuda:"):
        idx = s[5:]
        if idx.isdigit() and int(idx) != 0:
            raise UnsupportedError(f"device `{device}`: the engine runs on its first GPU only",
                                   hint="CUDA_VISIBLE_DEVICES=N picks the GPU the engine sees")
    raise ArgError(f"device `{device}`: expected 'auto', 'cpu', 'gpu', or 'cuda'")


def _c_direction(direction) -> int:
    """Map 'backward' / 'forward' / 'nearest' (or OMX_ASOF_* ints) to C OMX_ASOF_*."""
    if isinstance(direction, (int, np.integer)) and not isinstance(direction, bool):
        d = int(direction)
        if d in (ASOF_BACKWARD, ASOF_FORWARD, ASOF_NEAREST):
            return d
        raise ArgError(f"direction {direction}: expected 0 (backward), 1 (forward), or 2 (nearest)")
    s = str(direction).strip().lower()
    if s in _DIRECTIONS:
        return _DIRECTIONS[s]
    raise ArgError(f"direction `{direction}`: expected 'backward', 'forward', or 'nearest'")


# F-241c: a KeyboardInterrupt or SystemExit raised inside a plugin callback cannot cross the C call that ran the callback; the
# callback fails the call (OMX_E_PLUGIN) and holds the exception, and _check raises it, not the C error, once the call returns.
# F-241d: held per thread. The engine starts no thread (nothing in mojo/omxcore/robot or mojo/capi does): a callback runs on the
# thread that made the C call, so that thread's _check is the one to raise it, and another thread's calls never see it.
_held = threading.local()


def hold_interrupt(e: BaseException):
    """Keeps `e` (a KeyboardInterrupt or SystemExit from a plugin callback) for this thread's next _check; the first one wins."""
    if getattr(_held, "e", None) is None:
        _held.e = e


def raise_held():
    """Raises the exception hold_interrupt kept on this thread, if any (and forgets it)."""
    e = getattr(_held, "e", None)
    if e is not None:
        _held.e = None
        raise e


def _check(status: int):
    """Raise the errors-module class of a failing status, with the library's message and hint (and a budget's numbers); a
    KeyboardInterrupt or SystemExit a plugin callback raised during the call comes first (hold_interrupt)."""
    raise_held()
    if status == 0:
        return
    L = lib()
    msg = (L.omx_last_error() or b"").decode("utf-8", "replace")
    hint = (L.omx_last_error_hint() or b"").decode("utf-8", "replace")
    budget = {}
    if status == -9:
        b = (C.c_int64 * 3)()
        if L.omx_last_error_budget(b):
            budget = {"needed": b[0], "available": b[1], "max_frames": b[2]}
    raise from_status(status, msg, hint, **budget)


def _addr(a: np.ndarray) -> int:
    return a.ctypes.data if a.size else 0


def gpu_available() -> bool:
    return bool(lib().omx_gpu_available())


def nvdec_available() -> bool:
    return bool(lib().omx_nvdec_available())


def bitmap(mask) -> np.ndarray:
    """A boolean mask as the engine's filter bitmap (Arrow layout: bit i of byte i // 8)."""
    return np.packbits(np.asarray(mask, bool), bitorder="little")


def _keep_bitmap(keep, packed, ids):
    """`keep` (a boolean mask, one entry an id) or `packed` (a ready bitmap) as uint8 bytes, or None. Only a bool mask
    is packed here: a uint8 array of 0 / 1 and a packed bitmap look alike, so any other dtype is refused. The length
    must match the `ids` the unit has exactly (a mask one short packs into the same bytes and would drop the last id
    silently): `ids` entries for keep=, ceil(ids / 8) bytes for bitmap= (exactly: stricter on purpose than the C
    header's "must cover every id", so a bitmap built for another index is caught)."""
    if keep is not None and packed is not None:
        raise ArgError("pass keep= (a boolean mask) or bitmap= (packed bytes), not both")
    if packed is not None:
        b = np.asarray(packed)
        if b.dtype != np.uint8 or b.ndim != 1:
            raise TypeError(f"bitmap= is packed uint8 bytes (Arrow layout, see native.bitmap), got {b.dtype} {b.shape}")
        if ids is not None and b.size != (ids + 7) // 8:
            raise ArgError(f"bitmap= has {b.size} bytes, {(ids + 7) // 8} wanted for {ids} ids")
        return np.ascontiguousarray(b)
    if keep is None:
        return None
    m = np.asarray(keep)
    if m.dtype != np.bool_:
        raise TypeError(f"keep= is a boolean mask with one entry an id, got dtype {m.dtype}: for 0 / 1 values pass "
                        "keep=mask.astype(bool); for a packed bitmap pass bitmap=")
    m = m.reshape(-1)
    if ids is not None and m.size != ids:
        raise ArgError(f"keep= has {m.size} entries, {ids} wanted (one an id of the unit)")
    return bitmap(m)


def _cuda_vectors(vectors, dim: int, *, allow_1d: bool = False, mismatch_cls=ArgError):
    """F-245: extract `(device_ptr, device_id, n_rows)` from an object exposing `__cuda_array_interface__` (e.g. a CUDA
    `torch.Tensor` or `cupy.ndarray`) without importing torch or cupy, or `None` for host inputs."""
    cai = getattr(vectors, "__cuda_array_interface__", None)
    if cai is None or not isinstance(cai, dict):
        return None
    shape = tuple(int(x) for x in cai["shape"])
    if allow_1d and len(shape) == 1:
        shape = (1, shape[0])
    if len(shape) != 2:
        raise ArgError(f"rows of {dim} float32 wanted, got CUDA shape {shape}")
    if shape[1] != dim:
        raise mismatch_cls(f"rows of {dim} float32 wanted, got CUDA shape {shape}")
    typestr = cai.get("typestr")
    if typestr not in ("<f4", "=f4"):
        raise ArgError(f"float32 device vectors wanted (typestr '<f4'), got {typestr!r}")
    strides = cai.get("strides")
    if strides is not None:
        st = tuple(int(x) for x in strides)
        ok = st == (dim * 4, 4) or (shape[0] <= 1 and (dim <= 1 or (len(st) == 2 and st[1] == 4) or (len(st) == 1 and st[0] == 4)))
        if not ok:
            raise ArgError(f"device vectors must be C-contiguous float32, got strides {st} for shape {shape}")
    n = shape[0]
    ptr = int(cai["data"][0]) if n > 0 else 0
    dev_id = getattr(vectors, "device_id", None)
    if dev_id is None:
        dev = getattr(vectors, "device", None)
        if dev is not None:
            dev_id = getattr(dev, "index", None)
            if dev_id is None:
                dev_id = getattr(dev, "id", None)
    dev_id = 0 if dev_id is None else int(dev_id)
    stream = cai.get("stream")
    if stream not in (None, 0, 1, 2) and hasattr(stream, "synchronize"):
        stream.synchronize()
    else:
        _wait_for_consumers(dev_id)
    return ptr, dev_id, n


class VectorIndex(_Handle):
    """`omx_vec`: float32 rows, a group id per row (optional), exact top-k on the GPU or the CPU (`robot.VectorIndex`, the
    primitive under the moments index).

    >>> v = robot.VectorIndex(4, model_id="example/my-model@1")
    >>> v.add_rows(np.eye(4, dtype=np.float32)[[0, 0, 1, 2]], groups=[3, 3, 5, 8])
    >>> v.build()
    >>> ids, scores = v.search([1, 0, 0, 0], k=2)
    >>> ids.tolist(), scores.tolist()
    ([0, 1], [1.0, 1.0])
    >>> v.search(v.group_vector([3]), k=2, unit="group_mean", exclude=[3])[0].tolist()   # groups like group 3
    [5, 8]
    """

    def __init__(self, dim: int, model_id: str | None = None, normalized: bool = False):
        h = C.c_void_p()
        _check(lib().omx_vec_create(int(dim), C.byref(h)))
        self._h = h
        if model_id is not None:
            self.set_embedder(model_id, dim, normalized)

    @classmethod
    def for_embedder(cls, embedder: "object") -> "VectorIndex":
        """An index that records an embedder plugin's metadata (`model_id`, `dim`, `normalized`: the plugin contract).

        >>> v = robot.VectorIndex.for_embedder(robot.plugins.get("embedder", "meancolor"))
        >>> v.model_id, v.dim, v.normalized
        ('omxcore/meancolor-grid4@1', 48, True)
        """
        return cls(embedder.dim, model_id=embedder.model_id, normalized=embedder.normalized)

    def close(self) -> None:
        """Free the native index; a second call does nothing.

        >>> v = robot.VectorIndex(4)
        >>> v.close(); v.closed
        True
        """
        if not self.closed:
            lib().omx_vec_free(self._h)
            self._h = C.c_void_p()

    __del__ = close

    def set_embedder(self, model_id: str, dim: int, normalized: bool) -> None:
        """Record the embedder (before any rows: the engine refuses it on an index that holds rows, OMX_E_STATE).

        >>> v = robot.VectorIndex(4)
        >>> v.set_embedder("example/my-model@1", 4, False)
        >>> v.model_id
        'example/my-model@1'
        """
        _check(lib().omx_vec_set_embedder(self._live(), model_id.encode(), int(dim), int(bool(normalized))))

    @property
    def model_id(self) -> str:
        """The recorded model ("" before `set_embedder`)."""
        return lib().omx_vec_model_id(self._live()).decode()

    @property
    def normalized(self) -> bool:
        """Whether the recorded embedder makes unit-length rows (the engine then checks each row added)."""
        return bool(lib().omx_vec_normalized(self._live()))

    @property
    def dim(self) -> int:
        """The rows' width."""
        return lib().omx_vec_dim(self._live())

    @property
    def groups(self) -> int:
        """After `build`: the largest group id + 1 (0 without groups, or before the build)."""
        return lib().omx_vec_groups(self._live())

    @property
    def on_gpu(self) -> bool:
        """True when the last `build` uploaded the index to the GPU."""
        return bool(lib().omx_vec_on_gpu(self._live()))

    def __len__(self) -> int:
        return lib().omx_vec_rows(self._live())

    def add_rows(self, vectors: "np.ndarray | object", groups: "np.ndarray | list[int] | None" = None) -> None:
        """Append float32 rows (n, dim) (copied on host, or D2D on GPU when `vectors` has `__cuda_array_interface__`), each
        with a group id (an episode) when `groups` is given.

        >>> v = robot.VectorIndex(2)
        >>> v.add_rows(np.array([[1, 0], [0, 1]], np.float32), groups=[7, 9])
        >>> len(v)
        2
        """
        h = self._live()
        dev = _cuda_vectors(vectors, self.dim, allow_1d=True)
        if dev is not None:
            ptr, dev_id, n = dev
            g = None if groups is None else np.ascontiguousarray(groups, dtype=np.int64)
            if g is not None and g.shape != (n,):
                raise ArgError(f"{n} rows but {g.shape} group ids")
            _check(lib().omx_vec_add_rows_device(h, ptr, dev_id, n, None if g is None else _addr(g)))
            return
        v = np.ascontiguousarray(vectors, dtype=np.float32)
        if v.ndim == 1:
            v = v.reshape(1, -1)
        if v.ndim != 2 or v.shape[1] != self.dim:
            raise ArgError(f"rows of {self.dim} float32 wanted, got shape {v.shape}")
        g = None if groups is None else np.ascontiguousarray(groups, dtype=np.int64)
        if g is not None and g.shape != (len(v),):
            raise ArgError(f"{len(v)} rows but {g.shape} group ids")
        _check(lib().omx_vec_add_rows(h, _addr(v), len(v), None if g is None else _addr(g)))

    def build(self, gpu: bool = True) -> None:
        """Make the index searchable after rows were added: on the GPU when `gpu` and there is one (`on_gpu` says).

        >>> v = robot.VectorIndex(2)
        >>> v.add_rows(np.array([[1, 0]], np.float32), groups=[4])
        >>> v.build(); v.groups
        5
        """
        _check(lib().omx_vec_build(self._live(), int(bool(gpu))))

    def group_vector(self, groups: "np.ndarray | list[int]") -> np.ndarray:
        """After `build`: the normalised mean of the groups' mean rows, the "like these groups" query.

        >>> v = robot.VectorIndex(2)
        >>> v.add_rows(np.array([[1, 0], [0, 1]], np.float32), groups=[0, 1])
        >>> v.build(); [round(float(x), 4) for x in v.group_vector([0, 1])]
        [0.7071, 0.7071]
        """
        g = np.ascontiguousarray(groups, dtype=np.int64)
        out = np.empty(self.dim, np.float32)
        _check(lib().omx_vec_group_vector(self._live(), _addr(g), len(g), _addr(out)))
        return out

    def search(self, q: "np.ndarray | list[float]", k: int = 10, unit: "int | str" = UNIT_ROWS,
               keep: "np.ndarray | None" = None, exclude: "np.ndarray | list[int] | None" = None,
               device: "int | str" = "auto", bitmap: "np.ndarray | None" = None) -> "tuple[np.ndarray, np.ndarray]":
        """(ids int64, scores float32), best first. `unit`: UNIT_* or "rows" / "group_max" / "group_mean"; `keep` a
        boolean mask over the unit's ids (rows, or groups for group_mean), or `bitmap` the same filter already packed
        (uint8, Arrow layout: `native.bitmap(mask)`); any non-bool `keep` raises TypeError, and a length other than
        the unit's id count (rows for "rows" and "group_max", groups for "group_mean") ValueError. `exclude` group
        ids.

        >>> v = robot.VectorIndex(2)
        >>> v.add_rows(np.array([[1, 0], [0.6, 0.8], [0, 1]], np.float32), groups=[0, 0, 1])
        >>> v.build()
        >>> v.search([1, 0], k=2)[0].tolist(), v.search([1, 0], k=2, unit="group_max")[0].tolist()
        ([0, 1], [0, 1])
        """
        h = self._live()
        unit = _UNITS[unit] if isinstance(unit, str) else int(unit)
        device = _DEVICES[device] if isinstance(device, str) else int(device)
        qv = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        kb = None
        if keep is not None or bitmap is not None:
            if unit not in (UNIT_ROWS, UNIT_GROUP_MAX, UNIT_GROUP_MEAN):
                raise ArgError(f"unknown unit {unit} (0 rows, 1 group max, 2 group mean)")
            ids_n = self.groups if unit == UNIT_GROUP_MEAN else len(self)
            kb = _keep_bitmap(keep, bitmap, ids_n if ids_n > 0 else None)   # 0 groups: not built, the engine says so
        ex = np.ascontiguousarray([] if exclude is None else exclude, dtype=np.int64)
        ids = np.empty(max(int(k), 1), np.int64)
        scores = np.empty(max(int(k), 1), np.float32)
        n = C.c_int64(0)
        _check(lib().omx_vec_search(h, _addr(qv), qv.size, int(k), unit, None if kb is None else _addr(kb),
                                    0 if kb is None else kb.size, _addr(ex), ex.size, device, _addr(ids),
                                    _addr(scores), C.byref(n)))
        return ids[:n.value].copy(), scores[:n.value].copy()


METAL = sys.platform == "darwin"         # the engine's GPU is Apple's there: no other library can read its device memory by address
if METAL:
    _DEVICES.update({"metal": DEVICE_GPU, "metal:0": DEVICE_GPU})
_NO_HANDOFF = "GPU memory on a Mac cannot be handed to another library without a copy: use .numpy(), or .torch() for a host tensor"


def gpu_label(device_id: int) -> str:
    """What `device` says for the engine's GPU memory: "cuda:N", or "metal:0" on a Mac (F-253)."""
    return "metal:0" if METAL else f"cuda:{device_id}"


def _wait_for_consumers(device_id: int):
    """Wait for the work torch and CuPy queued on this device, when either has started CUDA in this process (neither
    is imported here). torch.cuda.synchronize waits for every stream of the device, so a kernel still reading the
    frames on a side stream finishes before the memory goes back to the engine."""
    t = sys.modules.get("torch")
    if t is not None and t.cuda.is_initialized():
        t.cuda.synchronize(device_id)
    cp = sys.modules.get("cupy")
    if cp is not None:
        try:
            cp.cuda.Device(device_id).synchronize()
        except Exception:                     # CuPy imported but without a working CUDA: it queued nothing
            pass


class DeviceFrames(_Handle):
    """`omx_frames`: uint8 (n, 3, H, W) in GPU memory, owned by this object. Exposes `__cuda_array_interface__`, so
    `torch.as_tensor(f, device="cuda")` or `cupy.asarray(f)` reads it without a copy; keep this object alive while
    such a view is used.

    The memory belongs to the engine's caching allocator: once freed, the next `frames_device` call may decode into
    the same block at once. So the release waits for consumers first (the C rule, docs/c-api.md): `release()` /
    `close()` / leaving a `with` block / garbage collection synchronise every stream torch or CuPy used on the device;
    `release(stream=s)` waits on just that stream (anything with `.synchronize()`: a torch.cuda.Stream, a CuPy
    stream, an event), for a consumer that knows the one stream it read the frames on."""

    def __init__(self, handle: C.c_void_p):
        self._h = handle
        s = (C.c_int64 * 4)()
        _check(lib().omx_frames_shape(self._h, s))
        self.shape = tuple(s)
        self.device_id = lib().omx_frames_device_id(self._h)
        self.ptr = lib().omx_frames_device_ptr(self._h)

    @property
    def __cuda_array_interface__(self):
        self._live()
        # the frames are complete when omx_video_frames_device returns: no stream to wait on before reading
        return {"shape": self.shape, "typestr": "|u1", "data": (self.ptr, False), "version": 3, "strides": None,
                "stream": None}

    def numpy(self) -> np.ndarray:
        out = np.empty(self.shape, np.uint8)
        _check(lib().omx_frames_copy_to_host(self._live(), _addr(out), out.size))
        return out

    def release(self, stream=None):
        """Wait until consumers are done with the frames (`stream`, or every torch / CuPy stream on the device), then
        hand the memory back to the engine. A second call does nothing."""
        if self.closed:
            return
        if stream is not None:
            stream.synchronize()
        else:
            _wait_for_consumers(self.device_id)
        lib().omx_frames_free(self._h)
        self._h = C.c_void_p()

    def close(self):
        self.release()

    def __del__(self):
        try:
            self.release()
        except Exception:                     # interpreter shutdown: torch may be half torn down
            pass


class Video(_Handle):
    """`omx_video`: one MP4 file, decoded on the GPU (NVDEC), or by `decoder` ("auto", "nvdec", a decoder plugin's name such as
    "dav1d": omx_video_open_with, F-240); the session is kept between calls (`robot.Video`, the primitive under decode).

    >>> v = robot.Video(ds.video_path(3))          # ds = robot.open("lerobot/svla_so100_pickplace")
    >>> v.width, v.height, v.frame_count, v.decoder
    (640, 480, 19631, 'nvdec')
    >>> v.frames([0.0, 1.5]).shape
    (2, 3, 480, 640)
    """

    def __init__(self, path: "str | os.PathLike", decoder: str | None = None):
        h = C.c_void_p()
        if decoder is None:
            _check(lib().omx_video_open(str(path).encode(), C.byref(h)))
        else:
            _check(lib().omx_video_open_with(str(path).encode(), str(decoder).encode(), C.byref(h)))
        self._h = h
        self.path = str(path)

    @property
    def decoder(self) -> str:
        """The decoder this video runs ("nvdec", "dav1d", ...)."""
        if not hasattr(lib(), "omx_video_decoder"):
            return "nvdec"
        return lib().omx_video_decoder(self._live()).decode()

    def close(self) -> None:
        """Close the file and its decoder session; a second call does nothing.

        >>> v = robot.Video(ds.video_path(3))
        >>> v.close(); v.closed
        True
        """
        if not self.closed:
            lib().omx_video_free(self._h)
            self._h = C.c_void_p()

    __del__ = close

    @property
    def width(self) -> int:
        """Pixels across (the decoder's size once a frame was decoded)."""
        return lib().omx_video_width(self._live())

    @property
    def height(self) -> int:
        """Pixels down."""
        return lib().omx_video_height(self._live())

    @property
    def frame_count(self) -> int:
        """Samples in the video track."""
        return lib().omx_video_frame_count(self._live())

    @property
    def duration(self) -> float:
        """Seconds: the latest time `frames` accepts."""
        return lib().omx_video_duration(self._live())

    def frames(self, times: "np.ndarray | list[float]") -> np.ndarray:
        """The frame played at each time (seconds in the file), uint8 (n, 3, H, W) on the host, in the order asked.

        >>> robot.Video(ds.video_path(3)).frames([0.0, 0.5]).shape
        (2, 3, 480, 640)
        """
        t = np.ascontiguousarray(times, dtype=np.float64).reshape(-1)
        for _ in range(2):                    # a file whose header states another size: the first call learns it and
                                              # is OMX_E_ARG ("picture size changed"); ask again at the real size
            out = np.empty((t.size, 3, self.height, self.width), np.uint8)
            try:
                _check(lib().omx_video_frames(self._live(), _addr(t), t.size, _addr(out), out.size))
                return out
            except ArgError:
                if out.shape[2:] == (self.height, self.width):
                    raise
        raise AssertionError("unreachable")

    def frames_device(self, times: "np.ndarray | list[float]") -> DeviceFrames:
        """As `frames`, left in GPU memory: wrap them as `robot.Frames` for DLPack / CUDA array interface handoff.

        >>> robot.Frames(robot.Video(ds.video_path(3)).frames_device([0.0, 0.5]))
        <Frames (2, 3, 480, 640) uint8 on cuda:0>
        """
        t = np.ascontiguousarray(times, dtype=np.float64).reshape(-1)
        f = C.c_void_p()
        _check(lib().omx_video_frames_device(self._live(), _addr(t), t.size, C.byref(f)))
        return DeviceFrames(f)


KIND_INT, KIND_DECIMAL, KIND_TEXT, KIND_DATE, KIND_BOOL, KIND_FLOAT, KIND_VECTOR, KIND_TIMESTAMP = range(8)


class Result(_Handle):
    """`omx_result`: a result table. `to_arrow()` is a pyarrow Table through the Arrow C Data Interface (F-235: INT, FLOAT,
    TIMESTAMP, VECTOR and TEXT's codes are the engine's own buffers, zero copy, kept alive by the table after this result and
    its dataset are closed; TEXT is a dictionary column, BOOL / DATE / DECIMAL converted once). `to_reader(chunk_rows)` streams it in batches,
    and `__arrow_c_stream__` hands it to any Arrow consumer (Polars, DuckDB). `column(c)` / `to_arrow(copy=True)` are the
    column-by-column copy of ABI 2 before F-235, kept for one release (and used by a library without the Arrow functions)."""

    def __init__(self, handle: C.c_void_p):
        self._h = handle

    def close(self):
        if not self.closed:
            lib().omx_result_free(self._h)
            self._h = C.c_void_p()

    __del__ = close

    @property
    def num_rows(self) -> int:
        return lib().omx_result_rows(self._live())

    @property
    def column_names(self) -> list:
        h = self._live()
        out = []
        for c in range(lib().omx_result_columns(h)):
            need = lib().omx_result_column_name(h, c, None, 0)
            buf = C.create_string_buffer(need)
            lib().omx_result_column_name(h, c, buf, need)
            out.append(buf.value.decode())
        return out

    def column(self, c: int):
        """Column c as a pyarrow Array (TEXT as strings, VECTOR as fixed_size_list<float32, dim>, DATE as date32, TIMESTAMP as timestamp[ns], DECIMAL as decimal128)."""
        import pyarrow as pa
        h = self._live()
        n = self.num_rows
        kind = lib().omx_result_column_kind(h, c)
        valid = np.empty(max(n, 1), np.uint8)
        _check(lib().omx_result_valid(h, c, _addr(valid), valid.size))
        mask = valid[:n] == 0
        if kind == KIND_VECTOR:
            dim = lib().omx_result_column_dim(h, c)
            v = np.empty(max(n * dim, 1), np.float32)
            _check(lib().omx_result_vectors(h, c, _addr(v), v.size))
            flat = pa.array(v[:n * dim])
            arr = pa.FixedSizeListArray.from_arrays(flat, dim)
            if mask.any():
                arr = pa.FixedSizeListArray.from_arrays(flat, dim, mask=pa.array(mask))
            return arr
        if kind == KIND_FLOAT:
            v = np.empty(max(n, 1), np.float64)
            _check(lib().omx_result_float64(h, c, _addr(v), v.size))
            return pa.array(v[:n], mask=mask)
        v = np.empty(max(n, 1), np.int64)
        _check(lib().omx_result_int64(h, c, _addr(v), v.size))
        v = v[:n]
        if kind == KIND_TEXT:
            words = [lib().omx_result_word(h, c, k).decode() for k in range(lib().omx_result_word_count(h, c))]
            return pa.array([None if m else words[k] for k, m in zip(v.tolist(), mask.tolist())], pa.string())
        if kind == KIND_BOOL:
            return pa.array(v.astype(bool), mask=mask)
        if kind == KIND_DATE:
            return pa.array(v.astype(np.int32), mask=mask).cast(pa.date32())
        if kind == KIND_TIMESTAMP:
            s = lib().omx_result_column_scale(h, c)
            return pa.array(v, mask=mask).cast(pa.timestamp("ns", tz="UTC" if s == 1 else None))
        if kind == KIND_DECIMAL:
            import decimal
            s = lib().omx_result_column_scale(h, c)
            return pa.array([None if m else decimal.Decimal(int(x)).scaleb(-s) for x, m in zip(v.tolist(), mask.tolist())],
                            pa.decimal128(19, s))
        return pa.array(v, mask=mask)

    def to_arrow(self, copy: bool = False):
        """The result as a pyarrow Table (zero copy where the layouts match; `copy=True`: the old column-by-column copy)."""
        if copy or not has_arrow():
            return self.to_arrow_copy()
        return self.to_reader().read_all()

    def to_arrow_copy(self):
        import pyarrow as pa
        names = self.column_names
        return pa.table({name: self.column(c) for c, name in enumerate(names)})

    def to_reader(self, chunk_rows: int = 0):
        """The result as a pyarrow RecordBatchReader of `chunk_rows` rows a batch (0: one batch), zero copy as `to_arrow`."""
        h = self._live()
        return _import_stream(lambda addr: lib().omx_result_arrow_stream(h, int(chunk_rows), addr))

    def __arrow_c_stream__(self, requested_schema=None):
        """The Arrow PyCapsule stream interface: `polars.DataFrame(result)`, `duckdb.sql("FROM result")`, `pa.table(result)`."""
        return self.to_reader().__arrow_c_stream__(requested_schema)

    def column_data(self, c: int) -> int:
        """The address of the engine's own storage of column c (`omx_result_column_data`): what a zero-copy Arrow buffer points at;
        0 for a column with no rows, and for one kept in values narrower than 8 bytes (small numbers read from Parquet)."""
        h, c = self._live(), int(c)
        n = len(self.column_names)
        if not 0 <= c < n:
            raise ArgError(f"column {c}: the result has {n} columns")
        return lib().omx_result_column_data(h, c) or 0


def result_from_arrow(data) -> Result:
    """Any Arrow data (a pyarrow Table, RecordBatch or RecordBatchReader, or an object with `__arrow_c_stream__`: Polars, DuckDB)
    imported into an engine result through `omx_result_from_arrow_stream` (F-241: the values copied into the engine's columns)."""
    import pyarrow as pa
    if isinstance(data, pa.RecordBatch):
        data = pa.Table.from_batches([data])
    if isinstance(data, pa.Table):
        data = data.to_reader()
    elif not isinstance(data, pa.RecordBatchReader):
        data = pa.RecordBatchReader.from_stream(data)
    st = (C.c_byte * _STREAM_BYTES)()
    data._export_to_c(C.addressof(st))
    r = C.c_void_p()
    _check(lib().omx_result_from_arrow_stream(C.addressof(st), C.byref(r)))     # the engine releases the stream either way
    return Result(r)


def _prep_windows_args(deltas, by, time, columns, tolerance, direction, device):
    try:
        ds = np.ascontiguousarray(deltas, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise ArgError(f"deltas must be a sequence of float seconds, got {deltas!r}") from None
    if ds.size < 1 or ds.size > 4096:
        raise ArgError(f"deltas needs 1 .. 4096 offsets in seconds, got {ds.size}")
    if not np.all(np.isfinite(ds)):
        raise ArgError("deltas offsets must all be finite")
    if tolerance is None:
        tol_s = -1.0
    else:
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float, np.integer, np.floating)):
            raise ArgError(f"tolerance must be a non-negative float in seconds or None, got {tolerance!r}")
        tol_s = float(tolerance)
        if not np.isfinite(tol_s) or tol_s < 0.0:
            raise ArgError(f"tolerance must be a finite number >= 0 (or None), got {tolerance!r}")
    if by is None or by == "":
        by_b = None
    elif isinstance(by, str):
        by_b = by.encode()
    else:
        parts = [str(p).strip() for p in by]
        if not parts or any(not p for p in parts):
            raise ArgError(f"by columns must be non-empty strings, got {by!r}")
        by_b = ",".join(parts).encode()
    if not isinstance(time, str) or not time:
        raise ArgError(f"time column must be a non-empty str, got {time!r}")
    time_b = time.encode()
    cols_b: list[bytes] = []
    if columns is not None:
        if isinstance(columns, (str, bytes)):
            raise ArgError("columns must be a sequence of column names (e.g. ['action']), not a single string")
        for c in columns:
            if not isinstance(c, str) or not c:
                raise ArgError(f"column name must be a non-empty str, got {c!r}")
            cols_b.append(c.encode())
    n_c = len(cols_b)
    c_cols = (C.c_char_p * n_c)(*cols_b) if n_c else None
    c_dir = _c_direction(direction)
    c_dev = _c_device(device)
    return ds, by_b, time_b, cols_b, c_cols, n_c, tol_s, c_dir, c_dev


def _vectors(params) -> list[np.ndarray]:
    """The `?` vectors as float32. A string is a value, not a vector: say where values go instead of numpy's cast error."""
    for p in params or []:
        if isinstance(p, (str, bytes)) or np.ndim(p) == 0:
            raise ArgError(f"a `?` takes a vector only, a list of numbers for dot(column, ?), not {p!r}",
                           hint="put ordinary values in the query text")
    return [np.ascontiguousarray(p, dtype=np.float32).reshape(-1) for p in (params or [])]


def sql_result(query: str, tables: dict | None = None, params=None, device: str | None = None) -> Result:
    """F-245 / F-249: run one SQL query over named tables (`Result`, `pyarrow.Table` / `RecordBatch` / `RecordBatchReader`, or
    any object with `__arrow_c_stream__`) and/or Parquet / CSV / TSV files named directly in FROM / JOIN (`omx_sql` / `omx_sql_device`)."""
    L = lib()
    if not hasattr(L, "omx_sql"):
        raise ImportError(f"{library_path()} has no omx_sql (built before F-245): rebuild it with "
                          "`pixi run bash scripts/build_robot_capi.sh`")
    if not isinstance(query, str):
        raise ArgError(f"query must be str, got {type(query).__name__}")
    if tables is not None and not hasattr(tables, "items"):
        raise ArgError(f"tables must be a dict mapping table names to Arrow tables or Results, got {type(tables).__name__}")
    c_dev = _c_device(device)
    ps = _vectors(params)
    flat = np.concatenate(ps) if ps else np.empty(0, np.float32)
    lens = np.array([p.size for p in ps], np.int64)
    owned: list[Result] = []
    kept: list = []
    names_b: list[bytes] = []
    handles: list[int] = []
    try:
        for raw_name, tbl in (tables or {}).items():
            if not isinstance(raw_name, str) or not raw_name:
                raise ArgError(f"table name must be a non-empty str, got {raw_name!r}")
            names_b.append(raw_name.encode())
            if isinstance(tbl, Result):
                handles.append(int(tbl._live().value))
                kept.append(tbl)
            else:
                res = result_from_arrow(tbl)
                owned.append(res)
                handles.append(int(res._live().value))
        n_t = len(names_b)
        c_names = (C.c_char_p * n_t)(*names_b) if n_t else None
        c_tables = (C.c_void_p * n_t)(*handles) if n_t else None
        out = C.c_void_p()
        if hasattr(L, "omx_sql_device"):
            _check(L.omx_sql_device(query.encode(), C.cast(c_names, C.c_void_p) if n_t else None,
                                    C.cast(c_tables, C.c_void_p) if n_t else None, n_t,
                                    _addr(flat) if ps else None, _addr(lens) if ps else None, len(ps), c_dev, C.byref(out)))
        else:
            if c_dev != DEVICE_AUTO:
                raise ImportError(f"{library_path()} has no omx_sql_device (built before F-249): rebuild it with "
                                  "`pixi run bash scripts/build_robot_capi.sh`")
            _check(L.omx_sql(query.encode(), C.cast(c_names, C.c_void_p) if n_t else None,
                             C.cast(c_tables, C.c_void_p) if n_t else None, n_t,
                             _addr(flat) if ps else None, _addr(lens) if ps else None, len(ps), C.byref(out)))
        return Result(out)
    finally:
        for res in owned:
            res.close()


def sql(query: str, tables: dict | None = None, params=None, copy: bool = False, device: str | None = None):
    """F-245 / F-249: run one SQL query through `omx_sql` / `omx_sql_device` and return a `pyarrow.Table` (zero copy where layouts match)."""
    with sql_result(query, tables=tables, params=params, device=device) as r:
        return r.to_arrow(copy=copy)


def windows_result(source, deltas, *, anchors=None, by=None, time: str = "timestamp", columns=None,
                   tolerance: float | None = None, direction: str = "backward", device: str | None = None) -> Result:
    """F-249: episode-clamped `delta_timestamps` horizon gather over `source` (`omx_asof_windows`), returning a `Result`."""
    L = lib()
    if not hasattr(L, "omx_asof_windows"):
        raise ImportError(f"{library_path()} has no omx_asof_windows (built before F-249): rebuild it with "
                          "`pixi run bash scripts/build_robot_capi.sh`")
    ds, by_b, time_b, _cols_b, c_cols, n_c, tol_s, c_dir, c_dev = _prep_windows_args(
        deltas, by, time, columns, tolerance, direction, device
    )
    owned: list[Result] = []
    try:
        if isinstance(source, Result):
            src_h = source._live()
        else:
            src_r = result_from_arrow(source)
            owned.append(src_r)
            src_h = src_r._live()
        if anchors is None:
            anc_h = None
        elif isinstance(anchors, Result):
            anc_h = anchors._live()
        else:
            anc_r = result_from_arrow(anchors)
            owned.append(anc_r)
            anc_h = anc_r._live()
        out = C.c_void_p()
        _check(L.omx_asof_windows(src_h, anc_h, _addr(ds), ds.size, by_b, time_b,
                                  C.cast(c_cols, C.c_void_p) if n_c else None, n_c,
                                  tol_s, c_dir, c_dev, C.byref(out)))
        return Result(out)
    finally:
        for res in owned:
            res.close()


def windows(source, deltas, *, anchors=None, by=None, time: str = "timestamp", columns=None,
            tolerance: float | None = None, direction: str = "backward", device: str | None = None, copy: bool = False):
    """F-249: episode-clamped `delta_timestamps` horizon gather over `source`, returning a `pyarrow.Table`."""
    with windows_result(source, deltas, anchors=anchors, by=by, time=time, columns=columns,
                        tolerance=tolerance, direction=direction, device=device) as r:
        return r.to_arrow(copy=copy)


def read_mcap_result(path, topic: str, *, start_ns: int | None = None, end_ns: int | None = None) -> tuple[Result, int, int]:
    """F-250: read one ROS 2 topic from an `.mcap` bag (`omx_mcap_topic_table`), returning `(Result, chunks_total, chunks_read)`."""
    L = lib()
    if not hasattr(L, "omx_mcap_topic_table"):
        raise ImportError(f"{library_path()} has no omx_mcap_topic_table (built before F-250): rebuild it with "
                          "`pixi run bash scripts/build_robot_capi.sh`")
    if not isinstance(topic, str) or not topic:
        raise ArgError(f"topic must be a non-empty str, got {topic!r}")
    has_s = 0 if start_ns is None else 1
    has_e = 0 if end_ns is None else 1
    s_ns = 0 if start_ns is None else int(start_ns)
    e_ns = 0 if end_ns is None else int(end_ns)
    tot = C.c_int64(0)
    rd = C.c_int64(0)
    out = C.c_void_p()
    _check(L.omx_mcap_topic_table(os.fsencode(path), topic.encode(), has_s, s_ns, has_e, e_ns,
                                  C.byref(tot), C.byref(rd), C.byref(out)))
    return Result(out), int(tot.value), int(rd.value)


def read_mcap_topic(path, topic: str, *, start_ns: int | None = None, end_ns: int | None = None,
                    copy: bool = False, return_stats: bool = False):
    """F-250: read one ROS 2 topic from an `.mcap` bag as a `pyarrow.Table` (or `(table, {"chunks_total", "chunks_read"})`)."""
    res, tot, rd = read_mcap_result(path, topic, start_ns=start_ns, end_ns=end_ns)
    with res:
        tbl = res.to_arrow(copy=copy)
    if return_stats:
        return tbl, {"chunks_total": tot, "chunks_read": rd}
    return tbl


class Dataset(_Handle):
    """`omx_dataset`: a robot dataset opened where it sits (LeRobot v3 and MCAP built in, or a reader plugin's, F-241/F-250); SQL over its tables
    ("episodes", "frames", "tasks") and frames decoded through its video reference columns (or by the reader plugin, OWN_FRAMES).
    One decoder per MP4 file is kept (at most 16 at once, the least recently used closed first) until close().

    The C handle is one thread at a time (docs/c-api.md): every C call on it, close() too, runs under this object's lock
    (`locked()`), so threads may share one Dataset (F-239b: two threads' embeds on one handle crashed the process)."""

    def __init__(self, path, reader: str | None = None, options: str | dict | None = None):
        self._mutex = threading.RLock()
        h = C.c_void_p()
        opts_b: bytes | None = None
        if options is not None:
            if isinstance(options, str):
                opts_b = options.encode()
            elif isinstance(options, dict):
                import json
                opts_b = json.dumps(options).encode()
            else:
                raise ArgError(f"options must be a dict, JSON string, or None, got {type(options).__name__}")
        L = lib()
        if opts_b:
            if not hasattr(L, "omx_dataset_open_options"):
                raise ImportError(f"{library_path()} has no omx_dataset_open_options (built before F-250): rebuild it with "
                                  "`pixi run bash scripts/build_robot_capi.sh`")
            r_b = b"auto" if reader is None else str(reader).encode()
            _check(L.omx_dataset_open_options(str(path).encode(), r_b, opts_b, C.byref(h)))
        elif reader is None or reader == "auto" and not hasattr(L, "omx_dataset_open_with"):
            _check(L.omx_dataset_open(str(path).encode(), C.byref(h)))
        else:
            if not hasattr(L, "omx_dataset_open_with"):
                raise ArgError(f"this library predates reader plugins (F-241): reader `{reader}`")
            _check(L.omx_dataset_open_with(str(path).encode(), str(reader).encode(), C.byref(h)))
        self._h = h
        self.path = str(path)
        self.name = None                      # the name errors use for the dataset (the facade's repo id), else the folder's
        self._reader_name = self.reader

    @property
    def reader(self) -> str:
        """The reader that filled the dataset: "lerobot", "mcap", or a reader plugin's name."""
        if not hasattr(lib(), "omx_dataset_reader"):
            return "lerobot"
        with self.locked() as h:
            return lib().omx_dataset_reader(h).decode()

    @property
    def info_json(self) -> str | None:
        """The reader's info JSON (LeRobot: meta/info.json as read at open); None from a library before F-241."""
        if not hasattr(lib(), "omx_dataset_info_json"):
            return None
        with self.locked() as h:
            return lib().omx_dataset_info_json(h).decode("utf-8", "replace")

    @contextlib.contextmanager
    def locked(self):
        """Hold the handle's lock and give the live handle (ClosedError once closed): wrap every C call on it."""
        with self._mutex:
            h = self._live()
            try:
                yield h
            except OmxError as e:
                self._rename(e)
                raise

    def _rename(self, e: OmxError):
        """The engine names a dataset by its folder (`dataset `<commit hash>``for a Hugging Face snapshot): say `name` instead
        (F-236c; omx_dataset_* takes no name to report, so the message is re-worded here)."""
        folder = Path(self.path).name
        if not self.name or self.name == folder:
            return
        changed = False
        for attr in ("message", "hint"):
            text = getattr(e, attr, "")
            if text and f"dataset `{folder}`" in text:
                setattr(e, attr, text.replace(f"dataset `{folder}`", f"dataset `{self.name}`"))
                changed = True
        if changed:                           # args untouched when nothing was re-worded (F-236c review)
            e.args = (e.message,)

    def close(self):
        with self._mutex:                     # waits for a call in another thread (F-236c: close during a C call)
            if not self.closed:
                lib().omx_dataset_free(self._h)
                self._h = C.c_void_p()
                raise_held()                  # a reader's close() interrupted (F-241d): raised here, not by a later call

    def __del__(self, _finalizing=sys.is_finalizing):
        if _finalizing() and not self.closed and self._python_reader():
            return                            # freeing would call the reader's Python close() from a finalizing interpreter
        try:
            self.close()
        except Exception:                     # interpreter exit: ctypes or the library may already be torn down
            pass

    def _python_reader(self) -> bool:
        try:
            return self._reader_name not in ("lerobot", "mcap")  # (read at open: nothing is imported while the interpreter exits)
        except Exception:
            return True

    @property
    def episodes(self) -> int:
        with self.locked() as h:
            return lib().omx_dataset_episodes(h)

    @property
    def frame_count(self) -> int:
        with self.locked() as h:
            return lib().omx_dataset_frame_count(h)

    @property
    def fps(self) -> float:
        with self.locked() as h:
            return lib().omx_dataset_fps(h)

    @property
    def robot(self) -> str:
        with self.locked() as h:
            return lib().omx_dataset_robot(h).decode()

    @property
    def cameras(self) -> list:
        with self.locked() as h:
            return [lib().omx_dataset_camera(h, i).decode() for i in range(lib().omx_dataset_camera_count(h))]

    def _camera(self, camera: str | None) -> str:
        """`camera`, or the first camera; ArgError for a dataset without one."""
        if camera:
            return camera
        cams = self.cameras
        if not cams:
            raise ArgError(f"{self.name or self.path}: the dataset has no camera (no video feature)")
        return cams[0]

    @property
    def decoders_open(self) -> int:
        """Video decoders held open now (at most 16: one more takes the least recently used one's place)."""
        with self.locked() as h:
            return lib().omx_dataset_decoders_open(h)

    @property
    def decoders_made(self) -> int:
        """NVDEC decoders created since the dataset was opened (a file past the 16th takes over another's: F-263)."""
        with self.locked() as h:
            return lib().omx_dataset_decoders_made(h)

    def set_decoder(self, name: str):
        """The decoder the frames calls use: "auto" (NVDEC on the GPU, else the best registered plugin), "nvdec", or a decoder
        plugin's name (PluginNotFoundError for none of that name). A new choice closes the decoders open (F-240)."""
        with self.locked() as h:
            if not hasattr(lib(), "omx_dataset_set_decoder"):
                if name not in ("auto", "nvdec"):
                    raise ArgError(f"this library predates decoder plugins (F-240): decoder `{name}`")
                return
            _check(lib().omx_dataset_set_decoder(h, str(name).encode()))

    def result(self, query: str, params=None, device: str | None = None) -> Result:
        L = lib()
        c_dev = _c_device(device)
        ps = _vectors(params)
        flat = np.concatenate(ps) if ps else np.empty(0, np.float32)
        lens = np.array([p.size for p in ps], np.int64)
        r = C.c_void_p()
        with self.locked() as h:
            if hasattr(L, "omx_dataset_sql_device"):
                _check(L.omx_dataset_sql_device(h, query.encode(), _addr(flat) if ps else None,
                                                _addr(lens) if ps else None, len(ps), c_dev, C.byref(r)))
            else:
                if c_dev != DEVICE_AUTO:
                    raise ImportError(f"{library_path()} has no omx_dataset_sql_device (built before F-249): rebuild it with "
                                      "`pixi run bash scripts/build_robot_capi.sh`")
                _check(L.omx_dataset_sql(h, query.encode(), _addr(flat) if ps else None,
                                         _addr(lens) if ps else None, len(ps), C.byref(r)))
        return Result(r)

    def sql(self, query: str, params=None, copy: bool = False, device: str | None = None):
        """The query's rows as a pyarrow Table (zero copy as `Result.to_arrow`); `params` the `?` vectors in order (float32)."""
        with self.result(query, params, device=device) as r:
            return r.to_arrow(copy=copy)

    def windows_result(self, deltas, *, columns=None, anchors=None, by="episode_index", time: str = "timestamp",
                       tolerance: float | None = None, direction: str = "nearest", device: str | None = None) -> Result:
        """F-249: episode-clamped `delta_timestamps` horizon gather over `frames` (`omx_dataset_windows`), returning a `Result`."""
        L = lib()
        if not hasattr(L, "omx_dataset_windows"):
            raise ImportError(f"{library_path()} has no omx_dataset_windows (built before F-249): rebuild it with "
                              "`pixi run bash scripts/build_robot_capi.sh`")
        ds, by_b, time_b, _cols_b, c_cols, n_c, tol_s, c_dir, c_dev = _prep_windows_args(
            deltas, "" if by is None else by, time, columns, tolerance, direction, device
        )
        owned: list[Result] = []
        try:
            if anchors is None:
                anc_h = None
            elif isinstance(anchors, Result):
                anc_h = anchors._live()
            else:
                anc_r = result_from_arrow(anchors)
                owned.append(anc_r)
                anc_h = anc_r._live()
            r = C.c_void_p()
            with self.locked() as h:
                _check(L.omx_dataset_windows(h, _addr(ds), ds.size,
                                             C.cast(c_cols, C.c_void_p) if n_c else None, n_c,
                                             anc_h, b"" if not by_b else by_b, time_b,
                                             tol_s, c_dir, c_dev, C.byref(r)))
            return Result(r)
        finally:
            for res in owned:
                res.close()

    def windows(self, deltas, *, columns=None, anchors=None, by="episode_index", time: str = "timestamp",
                tolerance: float | None = None, direction: str = "nearest", device: str | None = None, copy: bool = False):
        """F-249: episode-clamped `delta_timestamps` horizon gather over `frames`, returning a `pyarrow.Table`."""
        with self.windows_result(deltas, columns=columns, anchors=anchors, by=by, time=time,
                                 tolerance=tolerance, direction=direction, device=device) as r:
            return r.to_arrow(copy=copy)

    def table(self, name: str, copy: bool = False):
        """The dataset's table `name` ("episodes", "frames", "tasks") as a pyarrow Table, zero copy as `Result.to_arrow` (it stays
        valid after this dataset is closed); `copy=True` the old column-by-column copy."""
        if not copy and has_arrow():
            return self.table_reader(name).read_all()
        with self.table_result(name) as res:
            return res.to_arrow(copy=True)

    def table_result(self, name: str) -> Result:
        """The dataset's table `name` as a Result handle (shared with the dataset, no copy)."""
        r = C.c_void_p()
        with self.locked() as h:
            _check(lib().omx_dataset_table(h, name.encode(), C.byref(r)))
        return Result(r)

    def table_reader(self, name: str, chunk_rows: int = 0):
        """The dataset's table `name` as a pyarrow RecordBatchReader of `chunk_rows` rows a batch (0: one batch)."""
        with self.locked() as h:
            return _import_stream(lambda addr: lib().omx_dataset_table_arrow_stream(h, name.encode(), int(chunk_rows), addr))

    def frame_size(self, camera: str | None = None, episode: int = 0) -> tuple:
        out = (C.c_int64 * 2)()
        camera = self._camera(camera)
        with self.locked() as h:
            _check(lib().omx_dataset_frame_size(h, camera.encode(), int(episode), out))
        return out[0], out[1]

    def frames_at(self, rows, camera: str | None = None) -> np.ndarray:
        """Frames for (episode, seconds) rows, uint8 (n, 3, H, W) on the host, in the order given."""
        camera = self._camera(camera)
        e = np.ascontiguousarray([r[0] for r in rows], dtype=np.int64)
        t = np.ascontiguousarray([r[1] for r in rows], dtype=np.float64)
        if e.size == 0:
            raise ArgError("no rows")
        with self.locked() as hd:                # the size and the decode under one hold (a decoder choice between them)
            h, w = self.frame_size(camera, int(e[0]))
            out = np.empty((e.size, 3, h, w), np.uint8)
            _check(lib().omx_dataset_frames(hd, camera.encode(), _addr(e), _addr(t), e.size, _addr(out), out.size))
        return out

    def frames(self, episode: int, times, camera: str | None = None) -> np.ndarray:
        """Episode `episode`'s frames at `times` (seconds from its start), uint8 (n, 3, H, W) on the host."""
        return self.frames_at([(episode, float(t)) for t in times], camera)

    def export(self, out, episodes=None, ranges=None) -> Path:
        """Writes a LeRobot v3 dataset that `lerobot` loads unchanged into folder `out` (new or empty; not inside this dataset), from
        exactly one of: `episodes`, episode_index values (a list, or a table with an `episode_index` column: a search result's rows),
        whole and renumbered 0..n-1 in that order; or `ranges`, [(episode, t0, t1), ...]: the rows with t0 <= timestamp < t1 of each,
        re-based as a new episode. Video is hard-linked (else copied) byte for byte, never re-encoded (F-229, docs/omxcore-mojo-api.md 8f).
        Raises FileExistsError for a non-empty `out`, ValueError for any other refusal."""
        if (episodes is None) == (ranges is None):
            raise ValueError("OMX_E_ARG: export takes exactly one of episodes= and ranges=")
        out = Path(out)
        if out.exists() and out.is_dir() and any(out.iterdir()):
            raise FileExistsError(f"{out} is not empty")
        self._live()
        if episodes is not None:
            if hasattr(episodes, "column_names") and "episode_index" in episodes.column_names:
                episodes = episodes.column("episode_index").to_pylist()
            e = np.ascontiguousarray([int(x) for x in episodes], dtype=np.int64)
            if e.size == 0:
                raise ValueError("OMX_E_ARG: no episodes to export")
            with self.locked() as h:
                _check(lib().omx_dataset_export(h, _addr(e), e.size, str(out).encode()))
        else:
            rows = [tuple(r) for r in ranges]
            if not rows:
                raise ValueError("OMX_E_ARG: no ranges to export")
            e = np.ascontiguousarray([int(r[0]) for r in rows], dtype=np.int64)
            a = np.ascontiguousarray([float(r[1]) for r in rows], dtype=np.float64)
            b = np.ascontiguousarray([float(r[2]) for r in rows], dtype=np.float64)
            with self.locked() as h:
                _check(lib().omx_dataset_export_moments(h, _addr(e), _addr(a), _addr(b), e.size, str(out).encode()))
        return out

    def frames_device(self, rows, camera: str | None = None) -> DeviceFrames:
        camera = self._camera(camera)
        e = np.ascontiguousarray([r[0] for r in rows], dtype=np.int64)
        t = np.ascontiguousarray([r[1] for r in rows], dtype=np.float64)
        f = C.c_void_p()
        with self.locked() as h:
            _check(lib().omx_dataset_frames_device(h, camera.encode(), _addr(e), _addr(t), e.size, C.byref(f)))
        return DeviceFrames(f)
