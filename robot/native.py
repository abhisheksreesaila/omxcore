"""The engine's robot primitives through their C interface (F-230): a thin ctypes layer over libomxcore_robot.so.

The C library (include/omxcore_robot.h, built by `pixi run bash scripts/build_robot_capi.sh`) is the engine's public
API; this module is one client of it, with the same rules as any other (docs/c-api.md). No torch is imported here.

    from omxcore.robot.native import VectorIndex, Video, UNIT_GROUP_MEAN
    idx = VectorIndex(768, model_id="google/embeddinggemma-2", normalized=True)
    idx.add_rows(vectors, groups)                    # float32 (n, 768), int64 (n,) or None
    idx.build(gpu=True)
    ids, scores = idx.search(q, k=10, unit=UNIT_GROUP_MEAN, keep=bool_mask, exclude=[3, 9])
    with Video(path) as v:
        frames = v.frames([0.0, 1.5])                # uint8 (2, 3, H, W) on the host (NumPy)
        dev = v.frames_device([0.0, 1.5])            # on the GPU: torch.as_tensor(dev, device="cuda") is zero copy

The library is found at $OMXCORE_ROBOT_LIB, else build/libomxcore_robot.so of this checkout. Errors raise
`EngineError` (a RuntimeError) with the C status and the library's message; FileNotFoundError for OMX_E_IO,
ValueError for OMX_E_ARG.
"""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np

UNIT_ROWS, UNIT_GROUP_MAX, UNIT_GROUP_MEAN = 0, 1, 2
DEVICE_AUTO, DEVICE_CPU, DEVICE_GPU = -1, 0, 1
MAX_K = 512
ABI_VERSION = 1
STATUS = {0: "OMX_OK", -1: "OMX_E_ARG", -2: "OMX_E_HANDLE", -3: "OMX_E_STATE", -4: "OMX_E_NO_GPU", -5: "OMX_E_IO",
          -6: "OMX_E_FORMAT", -7: "OMX_E_UNSUPPORTED", -8: "OMX_E_FAILED"}
_UNITS = {"rows": UNIT_ROWS, "moment": UNIT_ROWS, "group_max": UNIT_GROUP_MAX, "max": UNIT_GROUP_MAX,
          "group_mean": UNIT_GROUP_MEAN, "mean": UNIT_GROUP_MEAN}
_DEVICES = {"auto": DEVICE_AUTO, "cpu": DEVICE_CPU, "gpu": DEVICE_GPU, "cuda": DEVICE_GPU}


class EngineError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"{STATUS.get(status, status)}: {message}")
        self.status = status


class NoGPUError(EngineError):
    pass


def library_path() -> Path:
    env = os.environ.get("OMXCORE_ROBOT_LIB")
    return Path(env) if env else Path(__file__).resolve().parent.parent / "build" / "libomxcore_robot.so"


_lib = None


def lib() -> C.CDLL:
    """The loaded C library, its signatures declared once."""
    global _lib
    if _lib is not None:
        return _lib
    p = library_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} is not built: run `pixi run bash scripts/build_robot_capi.sh` "
                                "(or point OMXCORE_ROBOT_LIB at the library)")
    L = C.CDLL(str(p))
    i32, i64, ptr, f64 = C.c_int32, C.c_int64, C.c_void_p, C.c_double
    sig = {
        "omx_robot_abi_version": (i32, []), "omx_last_error": (C.c_char_p, []),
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
    }
    for name, (res, args) in sig.items():
        f = getattr(L, name)
        f.restype, f.argtypes = res, args
    if L.omx_robot_abi_version() != ABI_VERSION:
        raise ImportError(f"{p}: ABI {L.omx_robot_abi_version()}, this module speaks {ABI_VERSION}")
    _lib = L
    return L


def _check(status: int):
    if status == 0:
        return
    msg = (lib().omx_last_error() or b"").decode("utf-8", "replace")
    if status == -1:
        raise ValueError(f"OMX_E_ARG: {msg}")
    if status == -5:
        raise FileNotFoundError(msg)
    if status == -4:
        raise NoGPUError(status, msg)
    raise EngineError(status, msg)


def _addr(a: np.ndarray) -> int:
    return a.ctypes.data if a.size else 0


def gpu_available() -> bool:
    return bool(lib().omx_gpu_available())


def nvdec_available() -> bool:
    return bool(lib().omx_nvdec_available())


def bitmap(mask) -> np.ndarray:
    """A boolean mask as the engine's filter bitmap (Arrow layout: bit i of byte i // 8)."""
    return np.packbits(np.asarray(mask, bool), bitorder="little")


class VectorIndex:
    """`omx_vec`: float32 rows, a group id per row (optional), exact top-k on the GPU or the CPU."""

    def __init__(self, dim: int, model_id: str | None = None, normalized: bool = False):
        h = C.c_void_p()
        _check(lib().omx_vec_create(int(dim), C.byref(h)))
        self._h = h
        if model_id is not None:
            self.set_embedder(model_id, dim, normalized)

    @classmethod
    def for_embedder(cls, embedder) -> "VectorIndex":
        """An index that records an embedder plugin's metadata (`model_id`, `dim`, `normalized`: the plugin contract)."""
        return cls(embedder.dim, model_id=embedder.model_id, normalized=embedder.normalized)

    def close(self):
        if getattr(self, "_h", None) and self._h.value:
            lib().omx_vec_free(self._h)
            self._h = C.c_void_p()

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def set_embedder(self, model_id: str, dim: int, normalized: bool):
        _check(lib().omx_vec_set_embedder(self._h, model_id.encode(), int(dim), int(bool(normalized))))

    @property
    def model_id(self) -> str:
        return lib().omx_vec_model_id(self._h).decode()

    @property
    def normalized(self) -> bool:
        return bool(lib().omx_vec_normalized(self._h))

    @property
    def dim(self) -> int:
        return lib().omx_vec_dim(self._h)

    @property
    def groups(self) -> int:
        return lib().omx_vec_groups(self._h)

    @property
    def on_gpu(self) -> bool:
        return bool(lib().omx_vec_on_gpu(self._h))

    def __len__(self):
        return lib().omx_vec_rows(self._h)

    def add_rows(self, vectors, groups=None):
        v = np.ascontiguousarray(vectors, dtype=np.float32)
        if v.ndim == 1:
            v = v.reshape(1, -1)
        if v.ndim != 2 or v.shape[1] != self.dim:
            raise ValueError(f"OMX_E_ARG: rows of {self.dim} float32 wanted, got shape {v.shape}")
        g = None if groups is None else np.ascontiguousarray(groups, dtype=np.int64)
        if g is not None and g.shape != (len(v),):
            raise ValueError(f"OMX_E_ARG: {len(v)} rows but {g.shape} group ids")
        _check(lib().omx_vec_add_rows(self._h, _addr(v), len(v), None if g is None else _addr(g)))

    def build(self, gpu: bool = True):
        _check(lib().omx_vec_build(self._h, int(bool(gpu))))

    def group_vector(self, groups) -> np.ndarray:
        g = np.ascontiguousarray(groups, dtype=np.int64)
        out = np.empty(self.dim, np.float32)
        _check(lib().omx_vec_group_vector(self._h, _addr(g), len(g), _addr(out)))
        return out

    def search(self, q, k: int = 10, unit=UNIT_ROWS, keep=None, exclude=None, device="auto"):
        """(ids int64, scores float32), best first. `unit`: UNIT_* or "rows" / "group_max" / "group_mean"; `keep` a
        boolean mask over the unit's ids (rows, or groups for group_mean) or a ready bitmap (uint8); `exclude` group ids."""
        unit = _UNITS[unit] if isinstance(unit, str) else int(unit)
        device = _DEVICES[device] if isinstance(device, str) else int(device)
        qv = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        kb = None
        if keep is not None:
            keep = np.asarray(keep)
            kb = np.ascontiguousarray(keep if keep.dtype == np.uint8 else bitmap(keep))
        ex = np.ascontiguousarray([] if exclude is None else exclude, dtype=np.int64)
        ids = np.empty(max(int(k), 1), np.int64)
        scores = np.empty(max(int(k), 1), np.float32)
        n = C.c_int64(0)
        _check(lib().omx_vec_search(self._h, _addr(qv), qv.size, int(k), unit, None if kb is None else _addr(kb),
                                    0 if kb is None else kb.size, _addr(ex), ex.size, device, _addr(ids),
                                    _addr(scores), C.byref(n)))
        return ids[:n.value].copy(), scores[:n.value].copy()


class DeviceFrames:
    """`omx_frames`: uint8 (n, 3, H, W) in GPU memory, owned by this object (freed with it). Exposes
    `__cuda_array_interface__`, so `torch.as_tensor(f, device="cuda")` or `cupy.asarray(f)` reads it without a copy;
    keep this object alive while such a view is used."""

    def __init__(self, handle: C.c_void_p):
        self._h = handle
        s = (C.c_int64 * 4)()
        _check(lib().omx_frames_shape(self._h, s))
        self.shape = tuple(s)
        self.device_id = lib().omx_frames_device_id(self._h)
        self.ptr = lib().omx_frames_device_ptr(self._h)

    @property
    def __cuda_array_interface__(self):
        # the frames are complete when omx_video_frames_device returns: no stream to wait on
        return {"shape": self.shape, "typestr": "|u1", "data": (self.ptr, False), "version": 3, "strides": None,
                "stream": None}

    def numpy(self) -> np.ndarray:
        out = np.empty(self.shape, np.uint8)
        _check(lib().omx_frames_copy_to_host(self._h, _addr(out), out.size))
        return out

    def close(self):
        if getattr(self, "_h", None) and self._h.value:
            lib().omx_frames_free(self._h)
            self._h = C.c_void_p()

    __del__ = close


class Video:
    """`omx_video`: one MP4 file, decoded on the GPU (NVDEC); the session is kept between calls."""

    def __init__(self, path):
        h = C.c_void_p()
        _check(lib().omx_video_open(str(path).encode(), C.byref(h)))
        self._h = h
        self.path = str(path)

    def close(self):
        if getattr(self, "_h", None) and self._h.value:
            lib().omx_video_free(self._h)
            self._h = C.c_void_p()

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def width(self) -> int:
        return lib().omx_video_width(self._h)

    @property
    def height(self) -> int:
        return lib().omx_video_height(self._h)

    @property
    def frame_count(self) -> int:
        return lib().omx_video_frame_count(self._h)

    @property
    def duration(self) -> float:
        return lib().omx_video_duration(self._h)

    def frames(self, times) -> np.ndarray:
        """The frame played at each time (seconds in the file), uint8 (n, 3, H, W) on the host, in the order asked."""
        t = np.ascontiguousarray(times, dtype=np.float64).reshape(-1)
        for _ in range(2):                    # a file whose header states another size: the first call learns it
            out = np.empty((t.size, 3, self.height, self.width), np.uint8)
            try:
                _check(lib().omx_video_frames(self._h, _addr(t), t.size, _addr(out), out.size))
                return out
            except ValueError:
                if out.shape[2:] == (self.height, self.width):
                    raise
        raise AssertionError("unreachable")

    def frames_device(self, times) -> DeviceFrames:
        t = np.ascontiguousarray(times, dtype=np.float64).reshape(-1)
        f = C.c_void_p()
        _check(lib().omx_video_frames_device(self._h, _addr(t), t.size, C.byref(f)))
        return DeviceFrames(f)
