"""`Frames`, the one pixel type (F-236, docs/design/robot-api.md 1.2-1.3, D-W05): uint8 (n, 3, H, W), on the host or the GPU.

    px = ds.decode(3, [0.0, 0.5])            # Frames, on the GPU when there is one
    t = torch.from_dlpack(px)                # zero copy: torch reads the engine's GPU memory (CuPy, JAX the same)
    a = px.numpy()                           # a NumPy copy on the host (for host frames: the array itself)

Device frames own the engine's `omx_frames` handle. They hand the memory on without a copy through DLPack (`__dlpack__`,
`__dlpack_device__`) and the CUDA array interface (`__cuda_array_interface__`). A DLPack consumer keeps the memory alive: the
engine gets it back only when this object is closed *and* every DLPack tensor made from it is gone, and the release waits for
the consumers' streams first (`_lib.DeviceFrames.release`: the engine's caching allocator reuses a freed block at once). A
`__cuda_array_interface__` view (`torch.as_tensor(px, device="cuda")`, `cupy.asarray(px)`) does not hold the memory: keep `px`
open while it is used. Host frames own a NumPy array the decoder wrote into. Nothing here imports torch at import time.
"""
from __future__ import annotations

import atexit
import ctypes as C
import itertools
import sys
import threading

import numpy as np

from . import _lib
from .errors import ArgError, ClosedError, UnsupportedError

_KDL_CPU, _KDL_CUDA, _KDL_METAL, _KDL_UINT = 1, 2, 8, 1


class _DLDevice(C.Structure):
    _fields_ = [("device_type", C.c_int32), ("device_id", C.c_int32)]


class _DLDataType(C.Structure):
    _fields_ = [("code", C.c_uint8), ("bits", C.c_uint8), ("lanes", C.c_uint16)]


class _DLTensor(C.Structure):
    _fields_ = [("data", C.c_void_p), ("device", _DLDevice), ("ndim", C.c_int32), ("dtype", _DLDataType),
                ("shape", C.POINTER(C.c_int64)), ("strides", C.POINTER(C.c_int64)), ("byte_offset", C.c_uint64)]


class _DLManagedTensor(C.Structure):
    pass


_DELETER = C.CFUNCTYPE(None, C.c_void_p)
_DLManagedTensor._fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", C.c_void_p), ("deleter", _DELETER)]
_CAPSULE_DESTRUCTOR = C.CFUNCTYPE(None, C.c_void_p)
_NAME = b"dltensor"                       # kept alive by the module: the capsule keeps a pointer to it
# our own handle on the interpreter: `ctypes.pythonapi` caches one function object per name, and torch sets its own argtypes
# on PyCapsule_IsValid (after `import torch` our raw-address call failed inside the destructor and the frames leaked)
_api = C.PyDLL(C.pythonapi._name, handle=C.pythonapi._handle)
_api.PyCapsule_New.restype, _api.PyCapsule_New.argtypes = C.py_object, [C.c_void_p, C.c_char_p, C.c_void_p]
_api.PyCapsule_IsValid.restype, _api.PyCapsule_IsValid.argtypes = C.c_int, [C.c_void_p, C.c_char_p]
_api.PyCapsule_GetPointer.restype, _api.PyCapsule_GetPointer.argtypes = C.c_void_p, [C.c_void_p, C.c_char_p]

_exports: dict = {}                       # key -> (Frames, the managed tensor struct, its shape array): alive until the deleter
_exports_lock = threading.Lock()
_keys = itertools.count(1)


@_DELETER
def _deleter(addr, _finalizing=sys.is_finalizing):
    """The consumer is done with one DLPack export: drop its hold on the frames (and free them if they were closed).

    At interpreter exit (a tensor outliving its closed Frames to the end) nothing is done: the process gives the memory back,
    and torch, the engine and this module's globals may already be torn down (F-236c: a traceback was printed there)."""
    if _finalizing():
        return
    key = _DLManagedTensor.from_address(addr).manager_ctx
    with _exports_lock:
        held = _exports.pop(key, None)
    if held is not None:
        held[0]._export_done()


@_CAPSULE_DESTRUCTOR
def _capsule_destructor(capsule, _finalizing=sys.is_finalizing):
    """A capsule nobody consumed (still named "dltensor") is the producer's to delete, as the DLPack spec says."""
    if _finalizing():
        return
    if _api.PyCapsule_IsValid(capsule, _NAME):
        _deleter(_api.PyCapsule_GetPointer(capsule, _NAME))


def _pin_for_exit():
    """At exit, keep what a live DLPack consumer still points at (F-236c review): the managed tensor structs (in `_exports`), the
    two C callbacks and the capsule name. A tensor held in a reference cycle is freed by the last collection, after the module's
    globals are cleared; without this pin torch read `m->deleter` from freed memory and the process crashed (exit 139). atexit runs
    before `sys.is_finalizing()` turns True, so the guards above still see their globals. The process gives the memory back."""
    _api.Py_IncRef(C.py_object((_exports, _deleter, _capsule_destructor, _NAME, _api)))


_api.Py_IncRef.restype, _api.Py_IncRef.argtypes = None, [C.py_object]
atexit.register(_pin_for_exit)


def _parse_device(device: str) -> tuple[str, int]:
    d = str(device).lower()
    if d == "cpu":
        return "cpu", 0
    if d in ("cuda", "gpu"):
        return "cuda", 0
    if d.startswith("cuda:") and d[5:].isdigit():
        return "cuda", int(d[5:])
    raise ArgError(f"device `{device}`: \"auto\", \"cpu\", \"cuda\" or \"cuda:N\"")


class Frames:
    """Decoded frames, uint8 (n, 3, H, W) planar RGB, on the host (`device == "cpu"`) or the GPU (`"cuda:N"`).

    >>> px = ds.decode(3, [0.0, 0.5])               # ds = robot.open("lerobot/svla_so100_pickplace")
    >>> px.shape, px.dtype, px.device, len(px)
    ((2, 3, 480, 640), dtype('uint8'), 'cuda:0', 2)
    >>> import torch
    >>> t = torch.from_dlpack(px)                   # zero copy: a CUDA tensor over the engine's memory
    >>> tuple(t.shape), t.dtype, t.data_ptr() == px.__cuda_array_interface__["data"][0]
    ((2, 3, 480, 640), torch.uint8, True)

    Members: `shape`, `dtype`, `device`, `len()`, `numpy()`, `torch()`, `to(device)`, `__array__`, `__dlpack__`,
    `__dlpack_device__`, `__cuda_array_interface__` (device frames only), `close()` and the context manager.
    """

    def __init__(self, data: "np.ndarray | _lib.DeviceFrames"):
        """Wrap host frames (a uint8 NumPy array (n, 3, H, W)) or device frames (an `_lib.DeviceFrames`); made by
        `Dataset.decode`, not usually by hand.

        >>> robot.Frames(np.zeros((2, 3, 4, 4), np.uint8))
        <Frames (2, 3, 4, 4) uint8 on cpu>
        >>> robot.Frames(np.zeros((2, 4, 4), np.uint8))
        Traceback (most recent call last):
        omxcore.robot.errors.ArgError: OMX_E_ARG: frames are uint8 (n, 3, H, W), got uint8 (2, 4, 4)
        """
        self._host = self._dev = None
        self._closed = False
        self._live_exports = 0
        self._lock = threading.Lock()
        if isinstance(data, _lib.DeviceFrames):
            self._dev = data
            self.shape = tuple(int(x) for x in data.shape)
            self._device_id = int(data.device_id)
        else:
            a = np.asarray(data)
            if a.dtype != np.uint8 or a.ndim != 4 or a.shape[1] != 3:
                raise ArgError(f"frames are uint8 (n, 3, H, W), got {a.dtype} {a.shape}")
            self._host = a
            self.shape = tuple(a.shape)
            self._device_id = 0

    # --- what they are ---------------------------------------------------------------------------------------------
    dtype = np.dtype(np.uint8)

    @property
    def device(self) -> str:
        """`"cpu"` or `"cuda:N"` (`"metal:0"` on a Mac)."""
        return _lib.gpu_label(self._device_id) if self._dev is not None else "cpu"

    @property
    def on_gpu(self) -> bool:
        """True for device frames (on a CUDA device), False for host frames."""
        return self._dev is not None

    @property
    def ndim(self) -> int:
        """Always 4: (n, 3, H, W)."""
        return 4

    @property
    def nbytes(self) -> int:
        """The frames' size in bytes, n * 3 * H * W."""
        return int(np.prod(self.shape))

    @property
    def closed(self) -> bool:
        """True once `close()` ran (or the `with` block ended)."""
        return self._closed

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return f"<Frames {self.shape} uint8 on {self.device}{' (closed)' if self._closed else ''}>"

    def _check(self):
        if self._closed:
            raise ClosedError("these Frames are closed")

    # --- copies ----------------------------------------------------------------------------------------------------
    def numpy(self) -> np.ndarray:
        """The frames as a NumPy array on the host: device frames are copied (one device-to-host copy); host frames return
        their own array (no copy).

        >>> a = ds.decode(3, [0.0, 0.5]).numpy()
        >>> type(a).__name__, a.shape, a.dtype
        ('ndarray', (2, 3, 480, 640), dtype('uint8'))
        """
        self._check()
        if self._dev is None:
            return self._host
        from .dataset import _check_host_budget         # device -> host copy: the same 90%-of-available check as decode
        n, c, hh, ww = self.shape
        _check_host_budget(n, c * hh * ww, ww, hh, copy=True)
        return self._dev.numpy()

    def __array__(self, dtype=None, copy=None):
        if self._dev is not None and copy is False:
            raise ValueError("device Frames cannot be viewed as a NumPy array without a copy: use .numpy()")
        a = self.numpy()
        if dtype is not None and np.dtype(dtype) != a.dtype:
            return a.astype(dtype)
        return a.copy() if copy else a

    def to(self, device: str) -> "Frames":
        """These frames on `device`: `self` when they are there already; `"cpu"` copies device frames to the host. Host to
        GPU is not offered yet (no upload in the C library: decode with `device="cuda"` instead).

        >>> ds.decode(3, [0.0, 0.5]).to("cpu")
        <Frames (2, 3, 480, 640) uint8 on cpu>
        """
        self._check()
        kind, idx = _parse_device(device)
        if kind == "cpu":
            return self if self._dev is None else Frames(self.numpy())   # numpy() checks the host budget
        if self._dev is not None and idx == self._device_id:
            return self
        raise UnsupportedError(f"Frames.to(\"{device}\") from {self.device}: the C library has no upload or device-to-device "
                               "copy (a gap recorded under F-236)", hint="decode on that device: ds.decode(..., device=\"cuda\")")

    def torch(self) -> "torch.Tensor":  # noqa: F821 (torch is imported here only)
        """A torch tensor over the same memory (zero copy: `torch.from_dlpack` for device frames, `torch.from_numpy` for host
        frames). Imports torch.

        >>> t = ds.decode(3, [0.0, 0.5]).torch()
        >>> tuple(t.shape), str(t.device), t.dtype
        ((2, 3, 480, 640), 'cuda:0', torch.uint8)
        """
        self._check()
        import torch
        if self._dev is None or _lib.METAL:
            return torch.from_numpy(self.numpy())
        return torch.from_dlpack(self)

    # --- zero-copy handoff -----------------------------------------------------------------------------------------
    def __dlpack_device__(self) -> tuple[int, int]:
        return (_KDL_METAL if _lib.METAL else _KDL_CUDA, self._device_id) if self._dev is not None else (_KDL_CPU, 0)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """A DLPack capsule over the frames (no copy). The frames are complete when `decode` returns, so `stream` needs no
        wait. Legacy (unversioned) capsules, which every consumer accepts."""
        self._check()
        if self._dev is None:
            return self._host.__dlpack__() if copy is None else self._host.__dlpack__(copy=copy)
        if _lib.METAL:
            raise BufferError(_lib._NO_HANDOFF)
        if copy:
            raise BufferError("device Frames are exported without a copy only (copy=True asked)")
        if dl_device is not None and tuple(dl_device) != self.__dlpack_device__():
            raise BufferError(f"Frames on {self.device} cannot be exported to DLPack device {tuple(dl_device)}")
        with self._lock:
            self._live_exports += 1
        shape = (C.c_int64 * 4)(*self.shape)
        m = _DLManagedTensor()
        m.dl_tensor.data = self._dev.ptr
        m.dl_tensor.device = _DLDevice(_KDL_CUDA, self._device_id)
        m.dl_tensor.ndim = 4
        m.dl_tensor.dtype = _DLDataType(_KDL_UINT, 8, 1)
        m.dl_tensor.shape = C.cast(shape, C.POINTER(C.c_int64))
        m.dl_tensor.strides = None                      # compact row-major
        m.dl_tensor.byte_offset = 0
        key = next(_keys)
        m.manager_ctx = key
        m.deleter = _deleter
        with _exports_lock:
            _exports[key] = (self, m, shape)
        return _api.PyCapsule_New(C.addressof(m), _NAME, C.cast(_capsule_destructor, C.c_void_p))

    @property
    def __cuda_array_interface__(self) -> dict:
        if self._dev is None:
            raise AttributeError("host Frames have no __cuda_array_interface__ (use __array__ / numpy())")
        if _lib.METAL:
            raise AttributeError(_lib._NO_HANDOFF)
        self._check()
        return self._dev.__cuda_array_interface__

    # --- lifetime --------------------------------------------------------------------------------------------------
    def _export_done(self):
        with self._lock:
            self._live_exports -= 1
            free = self._closed and self._live_exports == 0
        if free:
            self._dev.release()

    def close(self) -> None:
        """Give the memory back. Device frames go back to the engine once every DLPack tensor made from them is gone too,
        after waiting for torch's / CuPy's work on the device. A second call does nothing.

        >>> with ds.decode(3, [0.0]) as px:
        ...     a = px.numpy()
        >>> px.closed, a.shape
        (True, (1, 3, 480, 640))
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            free = self._live_exports == 0
        if self._dev is not None and free:
            self._dev.release()
        self._host = None if self._dev is None else self._host

    def __enter__(self) -> "Frames":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:                     # interpreter shutdown: torch may be half torn down
            pass
