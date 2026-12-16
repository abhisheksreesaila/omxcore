"""omxcore._arrow: zero-dependency Arrow PyCapsule protocol in pure ctypes.

Implements `__arrow_c_schema__`, `__arrow_c_array__`, and `__arrow_c_stream__` export and import without
requiring `pyarrow` or `numpy`. Uses a private `ctypes.PyDLL` handle so third-party libraries (such as
`torch`) mutating `ctypes.pythonapi.PyCapsule_*` argtypes cannot break capsule creation or destruction.
"""
from __future__ import annotations

import atexit
import ctypes as C
import itertools
import sys
import threading

from ._lib import check, load_lib

# Private handles on the Python C API (safe alongside torch / other libraries mutating ctypes.pythonapi).
# `_py` takes raw `c_void_p` capsule addresses (for C destructor callbacks); `_py_obj` takes `py_object`
# (for Python-side capsule inspection without relying on CPython's `id()`).
_py = C.PyDLL(C.pythonapi._name, handle=C.pythonapi._handle)
_py.PyCapsule_New.restype = C.py_object
_py.PyCapsule_New.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p]
_py.PyCapsule_IsValid.restype = C.c_int
_py.PyCapsule_IsValid.argtypes = [C.c_void_p, C.c_char_p]
_py.PyCapsule_GetPointer.restype = C.c_void_p
_py.PyCapsule_GetPointer.argtypes = [C.c_void_p, C.c_char_p]
_py.Py_IncRef.restype = None
_py.Py_IncRef.argtypes = [C.py_object]

_py_obj = C.PyDLL(C.pythonapi._name, handle=C.pythonapi._handle)
_py_obj.PyCapsule_IsValid.restype = C.c_int
_py_obj.PyCapsule_IsValid.argtypes = [C.py_object, C.c_char_p]
_py_obj.PyCapsule_GetPointer.restype = C.c_void_p
_py_obj.PyCapsule_GetPointer.argtypes = [C.py_object, C.c_char_p]

# C heap allocator for Arrow C Data Interface structs (freed safely inside PyCapsule destructors).
_libc = C.CDLL(None)
_libc.calloc.restype = C.c_void_p
_libc.calloc.argtypes = [C.c_size_t, C.c_size_t]
_libc.free.restype = None
_libc.free.argtypes = [C.c_void_p]

_RELEASE_FN = C.CFUNCTYPE(None, C.c_void_p)
_CAPSULE_DESTRUCTOR = C.CFUNCTYPE(None, C.c_void_p)
_GET_SCHEMA_FN = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p)
_GET_NEXT_FN = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p)
_GET_LAST_ERROR_FN = C.CFUNCTYPE(C.c_char_p, C.c_void_p)

_SCHEMA_NAME = b"arrow_schema"
_ARRAY_NAME = b"arrow_array"
_STREAM_NAME = b"arrow_array_stream"


class ArrowSchema(C.Structure):
    _fields_ = [
        ("format", C.c_char_p),
        ("name", C.c_char_p),
        ("metadata", C.c_char_p),
        ("flags", C.c_int64),
        ("n_children", C.c_int64),
        ("children", C.c_void_p),
        ("dictionary", C.c_void_p),
        ("release", C.c_void_p),
        ("private_data", C.c_void_p),
    ]


class ArrowArray(C.Structure):
    _fields_ = [
        ("length", C.c_int64),
        ("null_count", C.c_int64),
        ("offset", C.c_int64),
        ("n_buffers", C.c_int64),
        ("n_children", C.c_int64),
        ("buffers", C.c_void_p),
        ("children", C.c_void_p),
        ("dictionary", C.c_void_p),
        ("release", C.c_void_p),
        ("private_data", C.c_void_p),
    ]


class ArrowArrayStream(C.Structure):
    _fields_ = [
        ("get_schema", C.c_void_p),
        ("get_next", C.c_void_p),
        ("get_last_error", C.c_void_p),
        ("release", C.c_void_p),
        ("private_data", C.c_void_p),
    ]


_SCHEMA_SIZE = C.sizeof(ArrowSchema)
_ARRAY_SIZE = C.sizeof(ArrowArray)
_STREAM_SIZE = C.sizeof(ArrowArrayStream)
_SCHEMA_RELEASE_OFF = ArrowSchema.release.offset
_ARRAY_RELEASE_OFF = ArrowArray.release.offset
_STREAM_RELEASE_OFF = ArrowArrayStream.release.offset


def _release_and_free(ptr: int, release_offset: int) -> None:
    if not ptr:
        return
    rel = C.c_void_p.from_address(ptr + release_offset).value
    if rel:
        _RELEASE_FN(rel)(ptr)
    _libc.free(ptr)


@_CAPSULE_DESTRUCTOR
def _destroy_schema(capsule, _finalizing=sys.is_finalizing):
    if _finalizing():
        return
    if _py.PyCapsule_IsValid(capsule, _SCHEMA_NAME):
        ptr = _py.PyCapsule_GetPointer(capsule, _SCHEMA_NAME)
        _release_and_free(ptr, _SCHEMA_RELEASE_OFF)


@_CAPSULE_DESTRUCTOR
def _destroy_array(capsule, _finalizing=sys.is_finalizing):
    if _finalizing():
        return
    if _py.PyCapsule_IsValid(capsule, _ARRAY_NAME):
        ptr = _py.PyCapsule_GetPointer(capsule, _ARRAY_NAME)
        _release_and_free(ptr, _ARRAY_RELEASE_OFF)


@_CAPSULE_DESTRUCTOR
def _destroy_stream(capsule, _finalizing=sys.is_finalizing):
    if _finalizing():
        return
    if _py.PyCapsule_IsValid(capsule, _STREAM_NAME):
        ptr = _py.PyCapsule_GetPointer(capsule, _STREAM_NAME)
        _release_and_free(ptr, _STREAM_RELEASE_OFF)


def _alloc_zero(size: int) -> int:
    ptr = _libc.calloc(1, size)
    if not ptr:
        raise MemoryError(f"failed to allocate {size} bytes for Arrow C struct")
    return int(ptr)


def export_schema_capsule(result_handle: C.c_void_p) -> object:
    lib = load_lib()
    s_ptr = _alloc_zero(_SCHEMA_SIZE)
    try:
        rc = lib.omx_result_arrow(result_handle, s_ptr, None)
        check(lib, rc)
        return _py.PyCapsule_New(s_ptr, _SCHEMA_NAME, C.cast(_destroy_schema, C.c_void_p))
    except Exception:
        _release_and_free(s_ptr, _SCHEMA_RELEASE_OFF)
        raise


def export_array_capsules(result_handle: C.c_void_p) -> tuple[object, object]:
    lib = load_lib()
    s_ptr = _alloc_zero(_SCHEMA_SIZE)
    a_ptr = _alloc_zero(_ARRAY_SIZE)
    try:
        rc = lib.omx_result_arrow(result_handle, s_ptr, a_ptr)
        check(lib, rc)
        s_cap = _py.PyCapsule_New(s_ptr, _SCHEMA_NAME, C.cast(_destroy_schema, C.c_void_p))
        s_ptr = 0  # owned by s_cap now
        a_cap = _py.PyCapsule_New(a_ptr, _ARRAY_NAME, C.cast(_destroy_array, C.c_void_p))
        a_ptr = 0  # owned by a_cap now
        return s_cap, a_cap
    except Exception:
        if s_ptr:
            _release_and_free(s_ptr, _SCHEMA_RELEASE_OFF)
        if a_ptr:
            _release_and_free(a_ptr, _ARRAY_RELEASE_OFF)
        raise


def export_stream_capsule(result_handle: C.c_void_p, chunk_rows: int = 0) -> object:
    lib = load_lib()
    st_ptr = _alloc_zero(_STREAM_SIZE)
    try:
        rc = lib.omx_result_arrow_stream(result_handle, int(chunk_rows), st_ptr)
        check(lib, rc)
        return _py.PyCapsule_New(st_ptr, _STREAM_NAME, C.cast(_destroy_stream, C.c_void_p))
    except Exception:
        _release_and_free(st_ptr, _STREAM_RELEASE_OFF)
        raise


def capsule_pointer(capsule: object, name: bytes) -> int:
    """Validate and extract the raw C pointer from an Arrow PyCapsule without mutating global ctypes.pythonapi."""
    if not _py_obj.PyCapsule_IsValid(capsule, name):
        raise ValueError(f"expected valid PyCapsule named {name.decode()!r}")
    ptr = _py_obj.PyCapsule_GetPointer(capsule, name)
    if not ptr:
        raise ValueError(f"PyCapsule {name.decode()!r} holds a NULL pointer")
    return int(ptr)


# ---- Single-batch ArrowArrayStream wrapper for objects exposing only __arrow_c_array__ -----------------------------


class _SingleBatchState:
    __slots__ = ("schema_cap", "array_cap", "schema_ptr", "array_ptr", "sent_schema", "sent_array")

    def __init__(self, schema_cap: object, array_cap: object):
        self.schema_cap = schema_cap
        self.array_cap = array_cap
        self.schema_ptr = capsule_pointer(schema_cap, _SCHEMA_NAME)
        self.array_ptr = capsule_pointer(array_cap, _ARRAY_NAME)
        self.sent_schema = False
        self.sent_array = False


_single_batch_live: dict[int, _SingleBatchState] = {}
_single_batch_lock = threading.Lock()
_single_batch_keys = itertools.count(1)


def _sb_key(stream_ptr: int) -> int:
    return int(ArrowArrayStream.from_address(int(stream_ptr)).private_data or 0)


@_GET_SCHEMA_FN
def _sb_get_schema(stream_ptr, out_ptr):
    key = _sb_key(stream_ptr)
    with _single_batch_lock:
        st = _single_batch_live.get(key)
        if st is None or st.sent_schema or not st.schema_ptr:
            return 22  # EINVAL
        C.memmove(out_ptr, st.schema_ptr, _SCHEMA_SIZE)
        C.memset(st.schema_ptr, 0, _SCHEMA_SIZE)
        st.sent_schema = True
    return 0


@_GET_NEXT_FN
def _sb_get_next(stream_ptr, out_ptr):
    key = _sb_key(stream_ptr)
    with _single_batch_lock:
        st = _single_batch_live.get(key)
        if st is None:
            return 22
        if st.sent_array:
            C.memset(out_ptr, 0, _ARRAY_SIZE)  # end of stream: release == NULL
            return 0
        C.memmove(out_ptr, st.array_ptr, _ARRAY_SIZE)
        C.memset(st.array_ptr, 0, _ARRAY_SIZE)
        st.sent_array = True
    return 0


@_GET_LAST_ERROR_FN
def _sb_get_last_error(stream_ptr):
    return None


@_RELEASE_FN
def _sb_release(stream_ptr):
    key = _sb_key(stream_ptr)
    with _single_batch_lock:
        _single_batch_live.pop(key, None)
    C.c_void_p.from_address(int(stream_ptr) + _STREAM_RELEASE_OFF).value = 0


def wrap_array_as_stream(schema_cap: object, array_cap: object) -> object:
    """Wrap an (__arrow_c_array__) pair into a 1-batch ArrowArrayStream PyCapsule (zero dependencies).
    Keys state by `private_data` so consumers may move the ArrowArrayStream struct freely."""
    state = _SingleBatchState(schema_cap, array_cap)
    key = next(_single_batch_keys)
    st_ptr = _alloc_zero(_STREAM_SIZE)
    try:
        stream = ArrowArrayStream.from_address(st_ptr)
        stream.get_schema = C.cast(_sb_get_schema, C.c_void_p).value
        stream.get_next = C.cast(_sb_get_next, C.c_void_p).value
        stream.get_last_error = C.cast(_sb_get_last_error, C.c_void_p).value
        stream.release = C.cast(_sb_release, C.c_void_p).value
        stream.private_data = key
        with _single_batch_lock:
            _single_batch_live[key] = state
        return _py.PyCapsule_New(st_ptr, _STREAM_NAME, C.cast(_destroy_stream, C.c_void_p))
    except Exception:
        with _single_batch_lock:
            _single_batch_live.pop(key, None)
        _libc.free(st_ptr)
        raise


def _pin_for_exit() -> None:
    """Keep C destructor callbacks, capsule names, and PyDLL handles alive through interpreter shutdown (lesson #173)."""
    _py.Py_IncRef(
        C.py_object(
            (
                _py,
                _py_obj,
                _libc,
                _destroy_schema,
                _destroy_array,
                _destroy_stream,
                _SCHEMA_NAME,
                _ARRAY_NAME,
                _STREAM_NAME,
                _sb_get_schema,
                _sb_get_next,
                _sb_get_last_error,
                _sb_release,
                _single_batch_live,
                _single_batch_lock,
                _single_batch_keys,
            )
        )
    )


atexit.register(_pin_for_exit)
