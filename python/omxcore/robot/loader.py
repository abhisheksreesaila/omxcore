"""F-251: Zero-copy GPU / CPU streaming training `DataLoader` (`ds.loader`, `Loader`, `Batch`, `BatchTensor`).

Streams shuffled or sequential policy training batches directly from a `Dataset` without copying tables or intermediate
host pixel buffers:
  - filters anchor frames by `episodes=` and SQL `where=` (`frames`, `episodes`, `tasks`, and attached `moments`);
  - permutes anchor indices deterministically per `(seed, epoch)` (`loader.set_epoch(epoch)`);
  - expands `delta_timestamps` horizons for cameras, `state`, and `action` with LeRobot episode clamping and `pad_mask`;
  - deduplicates repeated frames within each batch, decodes unique frames in GOP order on an isolated `FrameDecoder`
    cache, and fuses `crop + align_corners=False bilinear resize + (px / 255 - mean) / std` into contiguous `[B, T, 3, H, W]`
    `float32` or `bfloat16` tensors;
  - prefetches batches on a dedicated background pthread (`prefetch=2`) bounded by `gpu_budget` (`BudgetError`).

Nothing in this module imports `torch` at module import time.
"""
from __future__ import annotations

import atexit
from collections.abc import Iterator, Mapping, Sequence
import ctypes as C
import itertools
import sys
import threading
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _lib
from .errors import ArgError, ClosedError

if TYPE_CHECKING:
    from .dataset import Dataset, Episodes

_KDL_CPU, _KDL_CUDA, _KDL_METAL = 1, 2, 8
# DLDataType codes: 0 = kDLInt, 1 = kDLUInt, 2 = kDLFloat, 4 = kDLBfloat, 6 = kDLBool
_DTYPE_SPEC: dict[int, tuple[str, tuple[int, int, int], Any, str, int]] = {
    _lib.LOADER_DTYPE_F32:  ("float32",  (2, 32, 1), np.dtype(np.float32), "<f4", 4),
    _lib.LOADER_DTYPE_BF16: ("bfloat16", (4, 16, 1), None,                 "<V2", 2),
    _lib.LOADER_DTYPE_I64:  ("int64",    (0, 64, 1), np.dtype(np.int64),   "<i8", 8),
    _lib.LOADER_DTYPE_F64:  ("float64",  (2, 64, 1), np.dtype(np.float64), "<f8", 8),
    _lib.LOADER_DTYPE_BOOL: ("bool",     (6, 8, 1),  np.dtype(np.bool_),   "|b1", 1),
}


class _DLDevice(C.Structure):
    _fields_ = [("device_type", C.c_int32), ("device_id", C.c_int32)]


class _DLDataType(C.Structure):
    _fields_ = [("code", C.c_uint8), ("bits", C.c_uint8), ("lanes", C.c_uint16)]


class _DLTensor(C.Structure):
    _fields_ = [
        ("data", C.c_void_p),
        ("device", _DLDevice),
        ("ndim", C.c_int32),
        ("dtype", _DLDataType),
        ("shape", C.POINTER(C.c_int64)),
        ("strides", C.POINTER(C.c_int64)),
        ("byte_offset", C.c_uint64),
    ]


class _DLManagedTensor(C.Structure):
    pass


_DELETER = C.CFUNCTYPE(None, C.c_void_p)
_DLManagedTensor._fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", C.c_void_p), ("deleter", _DELETER)]
_CAPSULE_DESTRUCTOR = C.CFUNCTYPE(None, C.c_void_p)
_NAME = b"dltensor"

_api = C.PyDLL(C.pythonapi._name, handle=C.pythonapi._handle)
_api.PyCapsule_New.restype, _api.PyCapsule_New.argtypes = C.py_object, [C.c_void_p, C.c_char_p, C.c_void_p]
_api.PyCapsule_IsValid.restype, _api.PyCapsule_IsValid.argtypes = C.c_int, [C.c_void_p, C.c_char_p]
_api.PyCapsule_GetPointer.restype, _api.PyCapsule_GetPointer.argtypes = C.c_void_p, [C.c_void_p, C.c_char_p]
_api.Py_IncRef.restype, _api.Py_IncRef.argtypes = None, [C.py_object]

_exports: dict[int, tuple[_BatchOwner, _DLManagedTensor, Any]] = {}
_exports_lock = threading.Lock()
_keys = itertools.count(1)


@_DELETER
def _deleter(addr, _finalizing=sys.is_finalizing):
    if _finalizing():
        return
    key = _DLManagedTensor.from_address(addr).manager_ctx
    with _exports_lock:
        held = _exports.pop(key, None)
    if held is not None:
        held[0]._export_done()


@_CAPSULE_DESTRUCTOR
def _capsule_destructor(capsule, _finalizing=sys.is_finalizing):
    if _finalizing():
        return
    if _api.PyCapsule_IsValid(capsule, _NAME):
        _deleter(_api.PyCapsule_GetPointer(capsule, _NAME))


def _pin_for_exit():
    _api.Py_IncRef(C.py_object((_exports, _deleter, _capsule_destructor, _NAME, _api)))


atexit.register(_pin_for_exit)


def _torch_loaded() -> bool:
    """True when the caller has already imported `torch` in this process (`output='auto'` never imports `torch` on its own)."""
    return sys.modules.get("torch") is not None


class _BatchOwner:
    """Reference-counted owner of an `omx_batch *`: freed only once `Batch.close()` ran AND all DLPack views are released."""

    def __init__(self, handle: C.c_void_p):
        L = _lib.lib()
        self._h = handle
        self.batch_size = int(L.omx_batch_size(handle))
        self.on_gpu = bool(L.omx_batch_on_gpu(handle))
        self.device_id = int(L.omx_batch_device_id(handle))
        self._closed = False
        self._freed = False
        self._live_exports = 0
        self._lock = threading.Lock()

    def _check_open(self) -> C.c_void_p:
        with self._lock:
            if self._closed or self._freed or not self._h:
                raise ClosedError("this Batch is closed")
            return self._h

    def _begin_export(self) -> C.c_void_p:
        with self._lock:
            if self._closed or self._freed or not self._h:
                raise ClosedError("this Batch is closed")
            self._live_exports += 1
            return self._h

    def _export_done(self) -> None:
        with self._lock:
            self._live_exports -= 1
            do_free = self._closed and not self._freed and self._live_exports == 0
            if do_free:
                self._freed = True
                h = self._h
                self._h = C.c_void_p()
            else:
                h = None
        if h:
            if self.on_gpu:
                _lib._wait_for_consumers(self.device_id)
            _lib.lib().omx_batch_free(h)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            do_free = not self._freed and self._live_exports == 0
            if do_free:
                self._freed = True
                h = self._h
                self._h = C.c_void_p()
            else:
                h = None
        if h:
            if self.on_gpu:
                _lib._wait_for_consumers(self.device_id)
            _lib.lib().omx_batch_free(h)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class BatchTensor:
    """One named contiguous tensor inside a training `Batch`, on the GPU (`"cuda:N"`) or host (`"cpu"`).

    Supports zero-copy handoff via `__dlpack__` / `__dlpack_device__` (`torch.from_dlpack(t)`, `np.from_dlpack(t)`),
    `__cuda_array_interface__` (GPU tensors), `.torch()`, and `.numpy()`.

    >>> with ds.loader(batch_size=2, episodes=[0], prefetch=0, output="tensor") as ldr:
    ...     b = ldr.next()
    ...     t = b["frames"]
    ...     (t.dtype, t.ndim, t.shape[:3], t.numpy().shape[:3])
    ('float32', 5, (2, 1, 3), (2, 1, 3))
    """

    def __init__(self, owner: _BatchOwner, index: int, name: str, ptr: int, dtype_code: int, nbytes: int, shape: tuple[int, ...]):
        spec = _DTYPE_SPEC[dtype_code]
        self._owner = owner
        self._index = index
        self.name = name
        self._ptr = ptr
        self._dtype_code = dtype_code
        self.dtype = spec[0]
        self._dl_dtype = spec[1]
        self._np_dtype = spec[2]
        self._cai_typestr = spec[3]
        self._itemsize = spec[4]
        self.nbytes = nbytes
        self.shape = shape

    @property
    def ndim(self) -> int:
        """Number of dimensions (`len(shape)`)."""
        return len(self.shape)

    @property
    def on_gpu(self) -> bool:
        """True when the tensor resides in GPU memory, False on host CPU."""
        return self._owner.on_gpu

    @property
    def device(self) -> str:
        """`"cuda:N"` on GPU (`"metal:0"` on a Mac) or `"cpu"` on host."""
        return _lib.gpu_label(self._owner.device_id) if self._owner.on_gpu else "cpu"

    @property
    def data_ptr(self) -> int:
        """Raw device (`CUdeviceptr`) or host memory address of the tensor."""
        self._owner._check_open()
        return self._ptr

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __repr__(self) -> str:
        closed = " (closed)" if self._owner._closed else ""
        return f"<BatchTensor {self.name!r} {self.shape} {self.dtype} on {self.device}{closed}>"

    def __dlpack_device__(self) -> tuple[int, int]:
        return (_KDL_METAL if _lib.METAL else _KDL_CUDA, self._owner.device_id) if self._owner.on_gpu else (_KDL_CPU, 0)

    def __dlpack__(self, *, stream: Any = None, max_version: Any = None, dl_device: Any = None, copy: bool | None = None) -> Any:
        if self._owner.on_gpu and _lib.METAL:
            raise BufferError(_lib._NO_HANDOFF)
        if copy:
            raise BufferError("BatchTensor exports without a copy only (copy=True requested)")
        if dl_device is not None and tuple(dl_device) != self.__dlpack_device__():
            raise BufferError(f"BatchTensor on {self.device} cannot export to DLPack device {tuple(dl_device)}")
        self._owner._begin_export()
        ndim = len(self.shape)
        c_shape = (C.c_int64 * max(ndim, 1))(*self.shape) if ndim > 0 else (C.c_int64 * 1)(0)
        m = _DLManagedTensor()
        m.dl_tensor.data = self._ptr
        m.dl_tensor.device = _DLDevice(*self.__dlpack_device__())
        m.dl_tensor.ndim = ndim
        m.dl_tensor.dtype = _DLDataType(*self._dl_dtype)
        m.dl_tensor.shape = C.cast(c_shape, C.POINTER(C.c_int64))
        m.dl_tensor.strides = None
        m.dl_tensor.byte_offset = 0
        key = next(_keys)
        m.manager_ctx = key
        m.deleter = _deleter
        with _exports_lock:
            _exports[key] = (self._owner, m, c_shape)
        return _api.PyCapsule_New(C.addressof(m), _NAME, C.cast(_capsule_destructor, C.c_void_p))

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        if not self._owner.on_gpu:
            raise AttributeError("host BatchTensor has no __cuda_array_interface__ (use __dlpack__ / numpy())")
        if _lib.METAL:
            raise AttributeError(_lib._NO_HANDOFF)
        self._owner._check_open()
        return {
            "shape": self.shape,
            "typestr": self._cai_typestr,
            "data": (self._ptr, False),
            "version": 3,
            "strides": None,
            "stream": None,
        }

    def numpy(self) -> np.ndarray:
        """Return the tensor on the host as a `numpy.ndarray` (`bfloat16` promoted losslessly to `float32`).

        >>> with ds.loader(batch_size=2, episodes=[0], prefetch=0, output="tensor") as ldr:
        ...     a = ldr.next()["state"].numpy()
        ...     (type(a).__name__, a.dtype.name, a.shape[0])
        ('ndarray', 'float32', 2)
        """
        h = self._owner._check_open()
        if self._dtype_code == _lib.LOADER_DTYPE_BF16:
            return (self._bf16_bits().astype(np.uint32) << 16).view(np.float32)
        if not self._owner.on_gpu:
            return np.from_dlpack(self)
        out = np.empty(self.shape, dtype=self._np_dtype)
        if self.nbytes > 0:
            _lib._check(_lib.lib().omx_batch_tensor_copy_to_host(h, self._index, _lib._addr(out), self.nbytes))
        return out

    def _bf16_bits(self) -> np.ndarray:
        """A host copy of a `bfloat16` tensor's bits (NumPy has no such type)."""
        u16 = np.empty(self.shape, dtype=np.uint16)
        if self.nbytes > 0:
            _lib._check(_lib.lib().omx_batch_tensor_copy_to_host(self._owner._check_open(), self._index, _lib._addr(u16), self.nbytes))
        return u16

    def __array__(self, dtype=None, copy=None):
        if self._owner.on_gpu and copy is False:
            raise ValueError("GPU BatchTensor cannot be viewed as a NumPy array without a copy: use .numpy()")
        a = self.numpy()
        if dtype is not None and np.dtype(dtype) != a.dtype:
            return a.astype(dtype)
        return a.copy() if copy else a

    def torch(self) -> "torch.Tensor":  # noqa: F821
        """Return a zero-copy `torch.Tensor` over the engine's GPU or host buffer via DLPack. Imports `torch`.

        >>> import torch
        >>> with ds.loader(batch_size=2, episodes=[0], prefetch=0, output="tensor") as ldr:
        ...     t = ldr.next()["frames"].torch()
        ...     (isinstance(t, torch.Tensor), t.dtype, tuple(t.shape[:3]))
        (True, torch.float32, (2, 1, 3))
        """
        self._owner._check_open()
        import torch
        if self._owner.on_gpu and _lib.METAL:
            if self._dtype_code == _lib.LOADER_DTYPE_BF16:
                return torch.from_numpy(self._bf16_bits()).view(torch.bfloat16)
            return torch.from_numpy(self.numpy())
        return torch.from_dlpack(self)


class Batch(Mapping[str, Any]):
    """One materialized training batch yielded by `Loader` (`Mapping` of tensor names to `torch.Tensor`, `BatchTensor`, or `np.ndarray`).

    Keys include each requested camera name (plus alias `"frames"` for the first camera), `"state"` (when present),
    `"action"` (when present), `"pad_mask"`, `"episode_index"`, `"frame_index"`, `"timestamp"`, and per-modality
    `"<key>_is_pad"` masks whenever modalities use distinct `delta_timestamps` horizons.

    >>> with ds.loader(batch_size=4, episodes=[0], prefetch=0, output="numpy") as ldr:
    ...     b = ldr.next()
    ...     (b.batch_size, "frames" in b, b.frames.shape[:3], b.pad_mask.shape)
    (4, True, (4, 1, 3), (4, 1))
    """

    def __init__(self, owner: _BatchOwner, raw_tensors: dict[str, BatchTensor], primary_camera: str | None,
                 state_alias: str | None, action_alias: str | None, output: str):
        self._owner = owner
        self._raw = raw_tensors
        self._primary_camera = primary_camera
        self._aliases: dict[str, str] = {}
        if primary_camera is not None and "frames" not in raw_tensors:
            self._aliases["frames"] = primary_camera
            if f"{primary_camera}_is_pad" in raw_tensors and "frames_is_pad" not in raw_tensors:
                self._aliases["frames_is_pad"] = f"{primary_camera}_is_pad"
        if state_alias and state_alias not in raw_tensors and "state" in raw_tensors:
            self._aliases[state_alias] = "state"
        if action_alias and action_alias not in raw_tensors and "action" in raw_tensors:
            self._aliases[action_alias] = "action"
        self._output = output
        self._views: dict[str, Any] = {}
        if output == "torch" or (output == "auto" and _torch_loaded()):
            for k, bt in raw_tensors.items():
                self._views[k] = bt.torch()
        elif output == "numpy":
            for k, bt in raw_tensors.items():
                self._views[k] = bt.numpy()
        else:
            self._views = dict(raw_tensors)

    def _resolve(self, key: str) -> str:
        if key in self._raw:
            return key
        if key in self._aliases:
            return self._aliases[key]
        raise KeyError(f"Batch has no tensor {key!r} (keys: {', '.join(self._raw)})")

    def __getitem__(self, key: str) -> Any:
        return self._views[self._resolve(key)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._raw)

    def __len__(self) -> int:
        return len(self._raw)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key in self._raw or key in self._aliases)

    @property
    def batch_size(self) -> int:
        """Number of anchor items in this batch (`1 .. loader.batch_size`)."""
        return self._owner.batch_size

    @property
    def on_gpu(self) -> bool:
        """True when batch tensors reside in CUDA device memory, False on host CPU."""
        return self._owner.on_gpu

    @property
    def device(self) -> str:
        """`"cuda:N"` on GPU (`"metal:0"` on a Mac) or `"cpu"` on host."""
        return _lib.gpu_label(self._owner.device_id) if self._owner.on_gpu else "cpu"

    @property
    def closed(self) -> bool:
        """True once `close()` has been called on this batch."""
        return self._owner._closed

    @property
    def frames(self) -> Any:
        """Primary camera tensor `[B, T, 3, H, W]`, or `None` when `cameras=[]`."""
        return self._views[self._primary_camera] if self._primary_camera in self._views else None

    @property
    def state(self) -> Any:
        """Proprioceptive state tensor `[B, T_state, D_state]` (`float32`), or `None`."""
        return self._views.get("state")

    @property
    def action(self) -> Any:
        """Action horizon tensor `[B, T_act, D_act]` (`float32`), or `None`."""
        return self._views.get("action")

    @property
    def pad_mask(self) -> Any:
        """Primary horizon boolean padding mask `[B, T]` (`True` where clamped or outside tolerance)."""
        return self._views["pad_mask"]

    @property
    def episode_index(self) -> Any:
        """Anchor episode indices `[B]` (`int64`)."""
        return self._views["episode_index"]

    @property
    def frame_index(self) -> Any:
        """Anchor frame indices within each episode `[B]` (`int64`)."""
        return self._views["frame_index"]

    @property
    def timestamp(self) -> Any:
        """Anchor relative timestamps in seconds from episode start `[B]` (`float64`)."""
        return self._views["timestamp"]

    def tensor(self, name: str) -> BatchTensor:
        """Return the underlying `BatchTensor` for `name` regardless of the loader's `output=` mode.

        >>> with ds.loader(batch_size=2, episodes=[0], prefetch=0) as ldr:
        ...     bt = ldr.next().tensor("frames")
        ...     (type(bt).__name__, bt.shape[:3])
        ('BatchTensor', (2, 1, 3))
        """
        return self._raw[self._resolve(name)]

    def numpy(self) -> dict[str, np.ndarray]:
        """Return all tensors in the batch copied (or viewed on CPU) as a `dict[str, np.ndarray]`.

        >>> with ds.loader(batch_size=2, episodes=[0], prefetch=0) as ldr:
        ...     d = ldr.next().numpy()
        ...     sorted(k for k in ("action", "episode_index", "pad_mask", "state") if k in d)
        ['action', 'episode_index', 'pad_mask', 'state']
        """
        return {k: bt.numpy() for k, bt in self._raw.items()}

    def close(self) -> None:
        """Mark the batch closed; device memory returns to the engine once any live DLPack tensors are released.

        >>> with ds.loader(batch_size=2, episodes=[0], prefetch=0, output="tensor") as ldr:
        ...     b = ldr.next()
        ...     b.close()
        ...     b.closed
        True
        """
        self._owner.close()

    def __enter__(self) -> "Batch":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        keys = ", ".join(self._raw)
        closed = " (closed)" if self.closed else ""
        return f"<Batch size={self.batch_size} on {self.device} [{keys}]{closed}>"


def _parse_loader_dtype(dtype: Any) -> int:
    if isinstance(dtype, (int, np.integer)) and not isinstance(dtype, bool):
        d = int(dtype)
        if d in (_lib.LOADER_DTYPE_F32, _lib.LOADER_DTYPE_BF16):
            return d
        raise ArgError(f"loader dtype {dtype}: expected 'float32' or 'bfloat16'")
    s = str(dtype).strip().lower()
    if s in ("float32", "f32", "torch.float32", "<class 'numpy.float32'>"):
        return _lib.LOADER_DTYPE_F32
    if s in ("bfloat16", "bf16", "torch.bfloat16"):
        return _lib.LOADER_DTYPE_BF16
    raise ArgError(f"loader dtype {dtype!r}: expected 'float32' or 'bfloat16'")


def _parse_loader_device(device: str | None, ds_device: str) -> int:
    if device is None:
        return _lib.LOADER_DEVICE_CPU if ds_device == "cpu" else _lib.LOADER_DEVICE_AUTO
    s = str(device).strip().lower()
    if s == "auto":
        return _lib.LOADER_DEVICE_AUTO
    if s == "cpu":
        return _lib.LOADER_DEVICE_CPU
    if s in ("gpu", "metal", "metal:0") if _lib.METAL else s in ("gpu", "cuda", "cuda:0"):
        return _lib.LOADER_DEVICE_GPU
    if _lib.METAL:
        raise ArgError(f"loader device {device!r}: expected 'auto', 'cpu', 'gpu', or 'metal:0' on a Mac")
    if s.startswith("cuda:") and s[5:].isdigit() and int(s[5:]) != 0:
        from .errors import UnsupportedError
        raise UnsupportedError(f"device `{device}`: the engine runs on its first GPU only",
                               hint="CUDA_VISIBLE_DEVICES=N picks the GPU the engine sees")
    raise ArgError(f"loader device {device!r}: expected 'auto', 'cpu', 'gpu', or 'cuda'")


def _as_f64_deltas(seq: Any, label: str) -> np.ndarray:
    if isinstance(seq, (str, bytes)) or not isinstance(seq, (Sequence, np.ndarray)):
        raise ArgError(f"loader: delta_timestamps for {label!r} must be a non-empty sequence of floats")
    arr = np.ascontiguousarray([float(x) for x in seq], dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ArgError(f"loader: delta_timestamps for {label!r} must have at least 1 step")
    if not np.all(np.isfinite(arr)):
        raise ArgError(f"loader: delta_timestamps for {label!r} must be finite")
    return arr


class Loader:
    """Zero-copy GPU / CPU streaming training batch loader over a `Dataset` (`ds.loader(...)`).

    >>> with ds.loader(batch_size=8, episodes=[0], shuffle=True, seed=42, prefetch=1, output="numpy") as ldr:
    ...     b = next(iter(ldr))
    ...     (len(ldr) >= 1, b.batch_size, b.frames.dtype.name)
    (True, 8, 'float32')
    """

    def __init__(
        self,
        ds: "Dataset",
        *,
        batch_size: int = 32,
        cameras: Sequence[str] | str | None = None,
        delta_timestamps: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
        state: str | bool | None = True,
        action: str | bool | None = True,
        crop: tuple[int, int, int, int] | None = None,
        resize: tuple[int, int] | int | None = None,
        dtype: Any = "float32",
        mean: Sequence[float] | str | None = None,
        std: Sequence[float] | None = None,
        episodes: "Episodes | None" = None,
        where: str | None = None,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
        prefetch: int = 2,
        tolerance: float | None = None,
        direction: str = "nearest",
        decoder: str | None = None,
        device: str | None = None,
        gpu_budget: int | str | None = None,
        output: str = "auto",
    ):
        import importlib.util
        from .dataset import _episode_list, parse_budget

        h_ds = ds._live()
        out_mode = str(output).strip().lower()
        if out_mode not in ("auto", "torch", "tensor", "numpy"):
            raise ArgError(f"loader output={output!r}: expected 'auto', 'torch', 'tensor', or 'numpy'")
        if out_mode == "torch" and not _torch_loaded() and importlib.util.find_spec("torch") is None:
            raise ModuleNotFoundError("No module named 'torch' (install torch or pass output='tensor' / 'numpy')")
        if isinstance(batch_size, bool) or int(batch_size) < 1 or int(batch_size) > 65536:
            raise ArgError(f"loader: batch_size must be 1 .. 65536, not {batch_size!r}")
        if isinstance(prefetch, bool) or int(prefetch) < 0 or int(prefetch) > 16:
            raise ArgError(f"loader: prefetch must be 0 .. 16, not {prefetch!r}")
        if int(seed) < 0 or int(seed) >= (1 << 64):
            raise ArgError(f"loader: seed must be in 0 .. 2^64 - 1, not {seed!r}")

        opts = _lib._LoaderOptions()
        opts.size = C.sizeof(_lib._LoaderOptions)
        opts.batch_size = int(batch_size)
        keep_refs: list[Any] = []

        # Resolve cameras
        resolved_cams: list[str]
        if cameras is None:
            opts.has_cameras = 0
            resolved_cams = [ds.cameras[0]] if ds.cameras else []
        else:
            opts.has_cameras = 1
            if isinstance(cameras, str):
                resolved_cams = [cameras]
            else:
                resolved_cams = [str(c) for c in cameras]
            opts.n_cameras = len(resolved_cams)
            if resolved_cams:
                cam_bytes = [c.encode("utf-8") for c in resolved_cams]
                c_cams = (C.c_char_p * len(cam_bytes))(*cam_bytes)
                keep_refs.extend((cam_bytes, c_cams))
                opts.cameras = C.cast(c_cams, C.c_void_p)

        # Resolve state & action columns
        state_col_name: str | None = None
        if state is None or state is False:
            opts.disable_state = 1
        elif state is True:
            opts.disable_state = 0
            state_col_name = "observation.state"
        elif isinstance(state, str) and state:
            opts.disable_state = 0
            state_col_name = state
            sb = state.encode("utf-8")
            keep_refs.append(sb)
            opts.state_col = sb
        else:
            raise ArgError(f"loader: state must be True, False/None, or a column name string, not {state!r}")

        action_col_name: str | None = None
        if action is None or action is False:
            opts.disable_action = 1
        elif action is True:
            opts.disable_action = 0
            action_col_name = "action"
        elif isinstance(action, str) and action:
            opts.disable_action = 0
            action_col_name = action
            ab = action.encode("utf-8")
            keep_refs.append(ab)
            opts.action_col = ab
        else:
            raise ArgError(f"loader: action must be True, False/None, or a column name string, not {action!r}")

        # Resolve delta_timestamps (sequence broadcast OR LeRobot dict per key)
        if delta_timestamps is not None:
            if isinstance(delta_timestamps, Mapping):
                cam_d_map: dict[str, np.ndarray] = {}
                broadcast_cam: np.ndarray | None = None
                st_arr: np.ndarray | None = None
                ac_arr: np.ndarray | None = None
                for k, v in delta_timestamps.items():
                    arr = _as_f64_deltas(v, str(k))
                    if k in resolved_cams:
                        cam_d_map[k] = arr
                    elif k in ("frames", "cameras") and resolved_cams:
                        broadcast_cam = arr
                    elif opts.disable_state == 0 and k in ("state", state_col_name):
                        st_arr = arr
                    elif opts.disable_action == 0 and k in ("action", action_col_name):
                        ac_arr = arr
                    else:
                        raise ArgError(
                            f"loader: delta_timestamps key {k!r} matches no requested camera {resolved_cams}, "
                            f"state ({state_col_name!r}), or action ({action_col_name!r})"
                        )
                if cam_d_map or broadcast_cam is not None:
                    per_cam: list[np.ndarray] = []
                    default_1 = np.array([0.0], dtype=np.float64)
                    for cname in resolved_cams:
                        if cname in cam_d_map:
                            per_cam.append(cam_d_map[cname])
                        elif broadcast_cam is not None:
                            per_cam.append(broadcast_cam)
                        else:
                            per_cam.append(default_1)
                    n_cd = len(per_cam)
                    c_ptrs = (C.c_void_p * n_cd)(*(_lib._addr(a) for a in per_cam))
                    c_lens = (C.c_int64 * n_cd)(*(int(a.size) for a in per_cam))
                    keep_refs.extend((per_cam, c_ptrs, c_lens))
                    opts.cam_deltas = C.cast(c_ptrs, C.c_void_p)
                    opts.cam_n_deltas = C.cast(c_lens, C.c_void_p)
                    opts.n_cam_deltas = n_cd
                if st_arr is not None:
                    keep_refs.append(st_arr)
                    opts.state_deltas = _lib._addr(st_arr)
                    opts.n_state_deltas = int(st_arr.size)
                if ac_arr is not None:
                    keep_refs.append(ac_arr)
                    opts.action_deltas = _lib._addr(ac_arr)
                    opts.n_action_deltas = int(ac_arr.size)
            else:
                arr = _as_f64_deltas(delta_timestamps, "delta_timestamps")
                keep_refs.append(arr)
                if resolved_cams:
                    c_ptrs = (C.c_void_p * 1)(_lib._addr(arr))
                    c_lens = (C.c_int64 * 1)(int(arr.size))
                    keep_refs.extend((c_ptrs, c_lens))
                    opts.cam_deltas = C.cast(c_ptrs, C.c_void_p)
                    opts.cam_n_deltas = C.cast(c_lens, C.c_void_p)
                    opts.n_cam_deltas = 1
                if opts.disable_state == 0:
                    opts.state_deltas = _lib._addr(arr)
                    opts.n_state_deltas = int(arr.size)
                if opts.disable_action == 0:
                    opts.action_deltas = _lib._addr(arr)
                    opts.n_action_deltas = int(arr.size)

        # Crop & resize
        if crop is not None:
            if not isinstance(crop, Sequence) or len(crop) != 4:
                raise ArgError(f"loader: crop must be (top, left, height, width), got {crop!r}")
            opts.has_crop = 1
            opts.crop_top, opts.crop_left, opts.crop_height, opts.crop_width = (int(x) for x in crop)
        if resize is not None:
            if isinstance(resize, (int, np.integer)) and not isinstance(resize, bool):
                opts.resize_height = opts.resize_width = int(resize)
            elif isinstance(resize, Sequence) and len(resize) == 2:
                opts.resize_height, opts.resize_width = int(resize[0]), int(resize[1])
            else:
                raise ArgError(f"loader: resize must be an int or (height, width), got {resize!r}")

        opts.dtype = _parse_loader_dtype(dtype)

        # Normalization mean / std
        if isinstance(mean, str):
            if mean.strip().lower() == "imagenet":
                mean = (0.485, 0.456, 0.406)
                if std is None:
                    std = (0.229, 0.224, 0.225)
            else:
                raise ArgError(f"loader: unknown normalization preset {mean!r} (supported: 'imagenet', or 3-tuple)")
        if mean is not None or std is not None:
            m_vals = (0.0, 0.0, 0.0) if mean is None else tuple(float(x) for x in mean)
            s_vals = (1.0, 1.0, 1.0) if std is None else tuple(float(x) for x in std)
            if len(m_vals) != 3 or len(s_vals) != 3:
                raise ArgError("loader: mean and std must each have 3 RGB channel values")
            opts.has_norm = 1
            for c_i in range(3):
                opts.mean[c_i] = m_vals[c_i]
                opts.std[c_i] = s_vals[c_i]

        # Episodes & SQL where
        if episodes is not None:
            ep_list = _episode_list(episodes)
            if not ep_list:
                raise ArgError("loader: episodes is empty")
            ep_arr = np.ascontiguousarray(ep_list, dtype=np.int64)
            keep_refs.append(ep_arr)
            opts.episodes = _lib._addr(ep_arr)
            opts.n_episodes = int(ep_arr.size)
        if where is not None:
            wb = str(where).encode("utf-8")
            keep_refs.append(wb)
            opts.where = wb

        opts.shuffle = 1 if shuffle else 0
        opts.seed = int(seed)
        opts.drop_last = 1 if drop_last else 0
        pf = int(prefetch)
        opts.prefetch = -1 if pf == 0 else pf
        opts.device = _parse_loader_device(device, ds.device)

        bud = parse_budget(gpu_budget) if gpu_budget is not None else ds.gpu_budget
        if bud is not None:
            opts.has_gpu_budget = 1
            opts.gpu_budget = int(bud)

        if tolerance is not None:
            opts.has_tolerance = 1
            opts.tolerance_sec = float(tolerance)
        opts.has_direction = 1
        opts.direction = _lib._c_direction(direction)

        if decoder is not None:
            db = str(decoder).encode("utf-8")
            keep_refs.append(db)
            opts.decoder = db

        L = _lib.lib()
        out_h = C.c_void_p()
        with h_ds.locked() as raw_ds:
            _lib._check(L.omx_loader_create(raw_ds, C.byref(opts), C.byref(out_h)))

        self._ds = ds
        self._h = out_h
        self._lock = threading.Lock()
        self._batch_size = int(batch_size)
        self._primary_camera = resolved_cams[0] if resolved_cams else None
        self._state_alias = state_col_name
        self._action_alias = action_col_name
        self._output = out_mode
        self._shuffle = bool(shuffle)
        self._anchor_count = int(L.omx_loader_anchor_count(out_h))
        self._batch_count = int(L.omx_loader_batch_count(out_h))
        self._on_gpu = bool(L.omx_loader_on_gpu(out_h))
        self._at_start = True
        self._epoch_armed = True

    def _live(self) -> C.c_void_p:
        if not self._h:
            raise ClosedError("this Loader is closed")
        return self._h

    @property
    def closed(self) -> bool:
        """True once `close()` has been called on this loader."""
        return not bool(self._h)

    @property
    def batch_size(self) -> int:
        """Configured maximum number of anchor items per batch."""
        return self._batch_size

    @property
    def anchor_count(self) -> int:
        """Total number of filtered anchor frames per epoch."""
        return self._anchor_count

    @property
    def on_gpu(self) -> bool:
        """True when batches are decoded and transformed on GPU, False on host CPU."""
        return self._on_gpu

    @property
    def device(self) -> str:
        """`"cuda:0"` on GPU or `"cpu"` on host."""
        return _lib.gpu_label(0) if self._on_gpu else "cpu"

    @property
    def epoch(self) -> int:
        """Current epoch index used for deterministic `(seed, epoch)` shuffling."""
        with self._lock:
            return int(_lib.lib().omx_loader_epoch(self._live()))

    def __len__(self) -> int:
        return self._batch_count

    def __repr__(self) -> str:
        state = " (closed)" if self.closed else f", epoch={self.epoch}"
        return (
            f"<Loader {self._ds.repo}: {self._batch_count} batches of {self._batch_size} "
            f"({self._anchor_count} anchors) on {self.device}{state}>"
        )

    def set_epoch(self, epoch: int) -> "Loader":
        """Set the epoch number and rewind to batch 0 (re-permuting deterministically when `shuffle=True`).

        >>> with ds.loader(batch_size=4, episodes=[0], shuffle=True, seed=7, prefetch=0, output="numpy") as ldr:
        ...     e0 = ldr.set_epoch(0).next().frame_index.tolist()
        ...     e0_again = ldr.set_epoch(0).next().frame_index.tolist()
        ...     e0 == e0_again
        True
        """
        with self._lock:
            _lib._check(_lib.lib().omx_loader_set_epoch(self._live(), int(epoch)))
            self._at_start = True
            self._epoch_armed = True
        return self

    def reset(self) -> "Loader":
        """Rewind iteration to batch 0 of the current epoch.

        >>> with ds.loader(batch_size=4, episodes=[0], prefetch=0, output="numpy") as ldr:
        ...     first = ldr.next().frame_index.tolist()
        ...     again = ldr.reset().next().frame_index.tolist()
        ...     first == again
        True
        """
        with self._lock:
            _lib._check(_lib.lib().omx_loader_reset(self._live()))
            self._at_start = True
            self._epoch_armed = True
        return self

    def next(self) -> Batch | None:
        """Pull the next `Batch` from the loader, or `None` at end of epoch.

        >>> with ds.loader(batch_size=4, episodes=[0], prefetch=0, output="tensor") as ldr:
        ...     b = ldr.next()
        ...     isinstance(b, robot.Batch) and b.batch_size == 4
        True
        """
        L = _lib.lib()
        bh = C.c_void_p()
        with self._lock:
            h = self._live()
            self._at_start = False
            self._epoch_armed = False
            _lib._check(L.omx_loader_next(h, C.byref(bh)))
        if not bh:
            return None
        owner = _BatchOwner(bh)
        try:
            n_t = int(L.omx_batch_tensor_count(bh))
            raw: dict[str, BatchTensor] = {}
            dims_buf = (C.c_int64 * 8)()
            for i in range(n_t):
                name = (L.omx_batch_tensor_name(bh, i) or b"").decode("utf-8", "replace")
                ptr = int(L.omx_batch_tensor_ptr(bh, i))
                dt = int(L.omx_batch_tensor_dtype(bh, i))
                nb = int(L.omx_batch_tensor_bytes(bh, i))
                nd = int(L.omx_batch_tensor_ndim(bh, i))
                if nd > len(dims_buf):
                    dims_buf = (C.c_int64 * nd)()
                if nd > 0:
                    _lib._check(L.omx_batch_tensor_shape(bh, i, dims_buf, nd))
                    shape = tuple(int(dims_buf[k]) for k in range(nd))
                else:
                    shape = ()
                raw[name] = BatchTensor(owner, i, name, ptr, dt, nb, shape)
            return Batch(owner, raw, self._primary_camera, self._state_alias, self._action_alias, self._output)
        except BaseException:
            owner.close()
            raise

    def __iter__(self) -> Iterator[Batch]:
        with self._lock:
            h = self._live()
            if self._at_start and self._epoch_armed:
                self._epoch_armed = False
                action = "none"
                next_ep = 0
            elif self._shuffle:
                action = "advance"
                next_ep = int(_lib.lib().omx_loader_epoch(h)) + 1
            else:
                action = "reset"
                next_ep = 0
        if action == "advance":
            self.set_epoch(next_ep)
            with self._lock:
                self._epoch_armed = False
        elif action == "reset":
            self.reset()
            with self._lock:
                self._epoch_armed = False
        while True:
            b = self.next()
            if b is None:
                return
            yield b

    def close(self) -> None:
        """Stop any background prefetcher thread and release the loader handle. Already yielded `Batch`es stay valid.

        >>> ldr = ds.loader(batch_size=2, episodes=[0], prefetch=0)
        >>> ldr.close()
        >>> ldr.closed
        True
        """
        with self._lock:
            if not self._h:
                return
            h = self._h
            self._h = C.c_void_p()
        _lib.lib().omx_loader_free(h)

    def __enter__(self) -> "Loader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
