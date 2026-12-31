"""Plugins: embedders, dataset readers and video decoders, in one registry (F-238, docs/design/robot-api.md 4.1-4.2, D-W07).

The registry lives in the engine (include/omxcore_robot.h, "plugins"); this module is its Python front end. One call lists
everything, one call gets a plugin by kind and name:

    import omxcore.robot as robot
    robot.plugins.list()                       # [PluginInfo(kind="reader", name="lerobot", source="builtin", ...), ...]
    e = robot.plugins.get("embedder", "embeddinggemma")      # a Python plugin (an object with the kind's methods)
    m = robot.plugins.get("embedder", "meancolor")           # a native one: NativePlugin, its table callable from Python
    robot.plugins.register(MyEmbedder())       # an object of your own, adapted into the engine's registry
    robot.plugins.load_library("build/libmyplugin.so")       # a native library now (else found on OMXCORE_PLUGIN_PATH)

>>> robot.plugins.get("embedder", "meancolor").model_id
'omxcore/meancolor-grid4@1'
>>> sorted({p.kind for p in robot.plugins.list()})
['decoder', 'embedder', 'reader']

Where plugins come from:
- native: the engine's built-ins (readers `lerobot` and `mcap`, decoder `nvdec`) and shared libraries exporting `omx_plugin_entry`,
  found in the folders of OMXCORE_PLUGIN_PATH, `<library folder>/omxcore/plugins/` and a checkout's `plugins/*/build/`
  (the C side scans them once a process, on the registry's first use), or loaded with `load_library(path)`;
- Python: the entry point group **`omxcore.plugins`**. Each entry point loads to a factory `plugin(**options)` that returns a
  plugin object, or to a string, the path of a native library (passed to `load_library`). The older group
  `omxcore.embedders` is still read as embedders, for one release (`DeprecationWarning`); in a source checkout,
  plugins/<name>/ (package `omx_<name>`, factory `plugin`) is found without installing it.

A Python plugin object declares `kind` ("embedder" / "reader" / "decoder"), `name` (1 .. 64 of a-z, 0-9, _), `version`
(text), `abi` (1) and `caps` (a set of names: "thread_safe", "text", "device_input", "host_input", "video_refs",
"own_frames", "vectors", "host_output", "device_output"), plus its kind's methods. An embedder written before F-238 (only
`model_id`, `dim`, `normalized`, `embed_frames`, `embed_text`) still works: its kind is embedder, its name the entry point's,
and `text` is in its caps. Factories should be cheap (load a model on first use), since `list()` makes one of each.

Python plugins are registered into the engine's registry when first made (by `get`, `list` or `register`), so C and the
engine's pipelines see them too: an embedder through a full function table (`omx_embedder`) whose functions are ctypes
callbacks into the object, a reader likewise (`omx_reader`, F-241: its tables cross as Arrow C streams through pyarrow);
decoders as header-only entries for now.

The reader contract (F-241, docs/design/robot-api.md 4.5): `probe(path) -> int` (0 .. 100, cheap: names, magic bytes),
`open(path, options) -> source`; the source has `info() -> dict` (`fps` required; `repo`, `robot`, `cameras`, `license`,
`source_format`), `table(name) -> pyarrow.Table` (or a RecordBatchReader) for "episodes", "frames" and "tasks", and with
caps `own_frames` `decode(camera, episodes, times) -> uint8 (n, 3, H, W)` and `frame_size(camera, episode) -> (H, W)`;
`close()` optional. `robot.open(path, reader="auto" | name)` registers the Python readers first. plugins/aloha_hdf5 is one.

Calls into a native plugin: one thread at a time unless it declares `thread_safe` (ctypes releases the GIL around a C call,
so without this, threads overlapped inside a plugin that never promised to cope). NativePlugin's methods take the engine's
own guard of the plugin (`NativePlugin.lock()`, a context manager, for code calling `.table` directly: omx_plugin_call_begin /
_end, the mutex the engine's embed and decode calls hold), so Python's and the engine's calls never overlap inside it. A library's constructors
run when it is opened, before any check: plugins are code you trust (docs/c-api.md, "Where plugins come from").
`mx` (no Python) sees native plugins only.

The embedder contract (unchanged from F-230; the C side is `omx_embedder` and `omx_embedder_info`):
    model_id: str        a stable model name (and revision), recorded with the index
    dim: int             the width of every vector it makes
    normalized: bool     every vector has unit length (the engine then checks each row it is given)
    embed_frames(frames) -> float32 (n, dim)     frames: uint8 (n, 3, H, W), on the GPU or the host
    embed_text(texts)    -> float32 (n, dim)     (optional: a frames-only model may raise NotImplementedError)
and the engine side is always the same: `VectorIndex.for_embedder(plugin)`, then `add_rows(plugin.embed_frames(frames),
group_ids)`, `build()`, `search(plugin.embed_text([phrase])[0], ...)`. The engine never imports a model.

Deprecated (one release): `load_embedder(name)` (use `get("embedder", name)`), the `omxcore.embedders` group.
"""
from __future__ import annotations

import ctypes as C
import importlib
import json
import re
import sys
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .dataset import Dataset

import numpy as np

from .errors import OmxError, PluginError, PluginNotFoundError, PluginContractError, FileError, from_status

GROUP = "omxcore.plugins"
OLD_GROUP = "omxcore.embedders"
def _find_checkout_plugins() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "plugins").is_dir() and (p / "include" / "omxcore.h").exists():
            return p / "plugins"
    return (here.parents[3] if len(here.parents) > 3 else here.parent.parent) / "plugins"


CHECKOUT_PLUGINS = _find_checkout_plugins()
DEFAULT = "embeddinggemma"
ABI_VERSION = 1                                     # OMX_PLUGIN_ABI_VERSION
KINDS = {"embedder": 1, "reader": 2, "decoder": 3}
KIND_NAMES = {v: k for k, v in KINDS.items()}
CAPS = {"thread_safe": 1 << 0, "text": 1 << 8, "device_input": 1 << 9, "host_input": 1 << 10, "video_refs": 1 << 16,
        "own_frames": 1 << 17, "vectors": 1 << 18, "host_output": 1 << 24, "device_output": 1 << 25}
_NAME = re.compile(r"[a-z0-9_]{1,64}\Z")
_builtin_list = list


# ---- the C descriptors (include/omxcore_robot.h; tests/test_robot_plugin_registry.py checks every offset against offsetof) ----

LAST_ERROR = C.CFUNCTYPE(C.c_void_p, C.c_void_p)


class PluginHeader(C.Structure):
    _fields_ = [("size", C.c_int64), ("abi", C.c_int32), ("kind", C.c_int32), ("name", C.c_char_p), ("version", C.c_char_p),
                ("caps", C.c_uint64), ("self", C.c_void_p), ("last_error", LAST_ERROR)]


class EmbedderInfo(C.Structure):
    _fields_ = [("model_id", C.c_char_p), ("dim", C.c_int64), ("normalized", C.c_int64),
                ("plugin", C.c_char_p), ("plugin_version", C.c_char_p)]          # F-237's two fields: the header's 40-byte omx_embedder_info


class FramesView(C.Structure):
    _fields_ = [("n", C.c_int64), ("channels", C.c_int64), ("height", C.c_int64), ("width", C.c_int64),
                ("on_device", C.c_int32), ("device_id", C.c_int64), ("data", C.c_void_p)]


EMBED_FRAMES = C.CFUNCTYPE(C.c_int32, C.c_void_p, C.POINTER(FramesView), C.POINTER(C.c_float))
EMBED_TEXT = C.CFUNCTYPE(C.c_int32, C.c_void_p, C.POINTER(C.c_char_p), C.c_int64, C.POINTER(C.c_float))


class EmbedderTable(C.Structure):
    _fields_ = [("base", PluginHeader), ("info", EmbedderInfo), ("embed_frames", EMBED_FRAMES), ("embed_text", EMBED_TEXT)]


class Picture(C.Structure):
    _fields_ = [("width", C.c_int64), ("height", C.c_int64), ("on_device", C.c_int32), ("device_id", C.c_int64),
                ("plane", C.c_void_p * 3), ("pitch", C.c_int64 * 3), ("layout", C.c_int32), ("pts", C.c_int64)]


class DecoderTable(C.Structure):
    _fields_ = [("base", PluginHeader), ("codecs", C.c_char_p),
                ("open", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_char_p, C.c_void_p, C.c_int64, C.c_int64, C.c_int64, C.c_int64,
                                     C.POINTER(C.c_void_p))),
                ("send", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_int32)),
                ("receive", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_void_p, C.POINTER(Picture))),
                ("flush", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_void_p)),
                ("close", C.CFUNCTYPE(None, C.c_void_p, C.c_void_p))]


class ReaderTable(C.Structure):
    _fields_ = [("base", PluginHeader),
                ("probe", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_char_p)),
                ("open", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p))),
                ("info", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_void_p, C.POINTER(C.c_char_p))),
                ("table", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_void_p, C.c_char_p, C.c_void_p)),
                ("decode", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_void_p, C.c_char_p, C.c_void_p, C.c_void_p, C.c_int64,
                                       C.c_void_p, C.c_int64)),
                ("frame_size", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_void_p, C.c_char_p, C.c_int64, C.POINTER(C.c_int64))),
                ("close", C.CFUNCTYPE(None, C.c_void_p, C.c_void_p))]


TABLES = {"embedder": EmbedderTable, "reader": ReaderTable, "decoder": DecoderTable}


# ---- facts ------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PluginInfo:
    """One registry entry. `source`: "builtin", "library" (a native shared library), "registered" (a C program's in-process
    descriptor) or "python" (a Python object adapted into the registry). `facts`: the kind's (embedder model_id / dim /
    normalized, decoder codecs). `address`: the C descriptor (`const omx_plugin *`).

    >>> info = next(p for p in robot.plugins.list("embedder") if p.name == "meancolor")
    >>> info.source, info.facts["dim"], sorted(info.caps)
    ('library', 48, ['host_input', 'thread_safe'])
    """
    kind: str
    name: str
    version: str
    abi: int
    caps: frozenset
    source: str
    path: str | None = None
    table: bool = False
    facts: dict = field(default_factory=dict, compare=False)
    address: int | None = None


@dataclass(frozen=True)
class Refusal:
    """A plugin the registry refused, with the reason (a library on the path, an entry point, a registration).

    >>> all(isinstance(r, robot.plugins.Refusal) and r.reason for r in robot.plugins.refused())
    True
    """
    path: str | None
    kind: str | None
    name: str | None
    reason: str


def _caps_set(caps) -> frozenset:
    if caps is None:
        return frozenset()
    if isinstance(caps, int):
        return frozenset(n for n, b in CAPS.items() if caps & b)
    if isinstance(caps, str):
        caps = {caps}
    out = frozenset(str(c).lower() for c in caps)
    unknown = sorted(out - set(CAPS))
    if unknown:
        raise PluginContractError(f"unknown capability {unknown[0]!r} (known: {', '.join(CAPS)})")
    return out


def _caps_bits(caps) -> int:
    bits = 0
    for c in _caps_set(caps):
        bits |= CAPS[c]
    return bits


def _info_from_json(d: dict, address: int | None, python_names: set) -> PluginInfo:
    facts = {k: d[k] for k in ("model_id", "dim", "normalized", "codecs") if k in d}
    source = "python" if (d["kind"], d["name"]) in python_names and d["source"] == "registered" else d["source"]
    return PluginInfo(d["kind"], d["name"], d["version"], int(d["abi"]), frozenset(d["caps"]), source, d.get("path"),
                      bool(d.get("table")), facts, address)


# ---- the native registry ------------------------------------------------------------------------------------------------

_lock = threading.RLock()
_python: dict = {}            # (kind, name) -> the Python object registered into the native registry
_keep: _builtin_list = []     # ctypes descriptors and callbacks handed to C: alive for the process (C keeps their addresses)
_refused: _builtin_list = []  # Refusal of Python plugins (entry points that failed, contracts broken)
_scanned = False
_call_locks: dict = {}        # descriptor address -> threading.Lock: calls into a plugin without thread_safe, one at a time
_call_locks_guard = threading.Lock()
_checked: set = set()         # descriptor addresses whose first embed_frames batch was checked (dim, finite, unit length)
_libc = C.CDLL(None)
_libc.strnlen.restype = C.c_size_t
_libc.strnlen.argtypes = [C.c_void_p, C.c_size_t]
MAX_PLUGIN_MESSAGE = 4096     # bytes of a plugin's last_error read (it is the plugin's memory: never read unbounded)


def _call_lock(address: int):
    """The lock serialising calls into the plugin at `address` (one per descriptor, shared by every NativePlugin of it)."""
    with _call_locks_guard:
        lk = _call_locks.get(address)
        if lk is None:
            lk = _call_locks[address] = threading.Lock()
        return lk


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _EngineGuard:
    """The engine's own call guard of the plugin at `address` (omx_plugin_call_begin / _end, D-W238-12): the mutex the engine holds
    around its calls into the plugin (embed, decode), so a Python call and an engine call never overlap inside it. One object a
    `with`; not re-entrant (as the engine's guard: an engine call into the same plugin while holding it deadlocks)."""

    def __init__(self, L, address: int):
        self._L, self.address, self._token = L, address, None

    def __enter__(self):
        tok = C.c_void_p()
        _check(self._L.omx_plugin_call_begin(self.address, C.byref(tok)))     # ctypes drops the GIL while it waits
        self._token = tok
        return self

    def __exit__(self, *exc):
        tok, self._token = self._token, None
        _check(self._L.omx_plugin_call_end(tok))
        return False


def _engine_guard_lib():
    """The library when it exports the call guard (F-239b), its signatures set; None for an older build."""
    L = _native()
    if L is None or not hasattr(L, "omx_plugin_call_begin"):
        return None
    if L.omx_plugin_call_begin.argtypes is None:
        L.omx_plugin_call_begin.restype, L.omx_plugin_call_begin.argtypes = C.c_int32, [C.c_void_p, C.c_void_p]
        L.omx_plugin_call_end.restype, L.omx_plugin_call_end.argtypes = C.c_int32, [C.c_void_p]
    return L


def _c_message(address: int, limit: int = MAX_PLUGIN_MESSAGE) -> str:
    """A C string from a plugin, at most `limit` bytes (strnlen: a missing NUL never reads past them)."""
    if not address:
        return ""
    n = _libc.strnlen(address, limit)
    return C.string_at(address, n).decode("utf-8", "replace")


def _native():
    """The C library with the registry calls, or None (not built, or built before F-238)."""
    try:
        from . import _lib
        L = _lib.lib()
    except (FileError, ImportError, OSError):
        return None
    return L if hasattr(L, "omx_plugin_find") else None


def _require_native():
    L = _native()
    if L is None:
        from . import _lib
        raise FileError(f"{_lib.library_path()} is not built (or predates the plugin registry)",
                        hint="run `pixi run bash scripts/build_robot_capi.sh`")
    return L


def _check(status: int):
    from . import _lib
    _lib._check(status)


def _last_error(L) -> tuple:
    msg = (L.omx_last_error() or b"").decode("utf-8", "replace")
    hint = (L.omx_last_error_hint() or b"").decode("utf-8", "replace")
    return msg, hint


def _registry() -> dict:
    L = _require_native()
    raw = L.omx_plugin_registry_json()
    if raw is None:
        msg, hint = _last_error(L)
        raise from_status(-11, msg, hint)
    return json.loads(raw.decode("utf-8", "replace"))


def _addresses(L) -> dict:
    """(kind, name) -> descriptor address of every registered plugin."""
    out = {}
    for i in range(L.omx_plugin_count(0)):
        a = L.omx_plugin_at(0, i)
        if a:
            p = PluginHeader.from_address(a)
            out[(KIND_NAMES.get(p.kind, "?"), p.name.decode())] = a
    return out


def load_library(path: str | Path) -> "_builtin_list[PluginInfo]":
    """Load a native plugin library now (every descriptor it returns, or none); returns the PluginInfo of its plugins.
    `FileError` for a missing file, `PluginError` (the reason from the engine) for one that does not load or breaks a rule.
    A library already registered (the same real path) loads once.

    >>> path = robot.plugins.get("embedder", "meancolor").info.path      # plugins/meancolor/build/libomx_meancolor.so
    >>> [p.name for p in robot.plugins.load_library(path)]
    ['meancolor']
    >>> robot.plugins.load_library("/no/such/libplugin.so")
    Traceback (most recent call last):
    omxcore.robot.errors.FileError: OMX_E_IO: ...
    """
    L = _require_native()
    with _lock:
        _check(L.omx_plugin_load(str(path).encode()))
    real = str(Path(path).resolve())
    return [p for p in list() if p.source == "library" and p.path == real]


# ---- Python plugins: the contract and the adapter -------------------------------------------------------------------------

@runtime_checkable
class Embedder(Protocol):
    """The embedder contract (F-230): `model_id`, `dim`, `normalized`, `embed_frames(frames) -> float32 (n, dim)` for uint8
    (n, 3, H, W) frames, `embed_text(texts) -> float32 (n, dim)`. A Protocol: `isinstance` checks the names.

    >>> isinstance(robot.plugins.get("embedder", "meancolor"), robot.plugins.Embedder)
    True
    """
    model_id: str
    dim: int
    normalized: bool

    def embed_frames(self, frames: np.ndarray) -> np.ndarray: ...

    def embed_text(self, texts: "_builtin_list[str]") -> np.ndarray: ...


def check_embedder(e: Any) -> Any:
    """Refuse an embedder that does not meet the contract, with the reason (PluginContractError); returns it unchanged.

    >>> robot.plugins.check_embedder(robot.plugins.get("embedder", "meancolor")).dim
    48
    >>> robot.plugins.check_embedder(object())
    Traceback (most recent call last):
    omxcore.robot.errors.PluginContractError: OMX_E_PLUGIN: embedder <object object at ...> has no `model_id` ...
    """
    for attr in ("model_id", "dim", "normalized", "embed_frames", "embed_text"):
        if not hasattr(e, attr):
            raise PluginContractError(f"embedder {e!r} has no `{attr}` (see omxcore.robot.plugins)")
    if not isinstance(e.model_id, str) or not e.model_id:
        raise PluginContractError("embedder model_id must be a non-empty string")
    if not isinstance(e.dim, int) or isinstance(e.dim, bool) or not 1 <= e.dim <= 65536:
        raise PluginContractError(f"embedder dim must be an int 1 .. 65536, not {e.dim!r}")
    if not isinstance(e.normalized, bool):
        raise PluginContractError("embedder normalized must be a bool")
    return e


def _meta(obj, kind: str | None = None, name: str | None = None) -> dict:
    """The common facts of a Python plugin object (an F-230 embedder gets kind, name, version and caps by default)."""
    k = getattr(obj, "kind", kind)
    n = getattr(obj, "name", name)
    if k not in KINDS:
        raise PluginContractError(f"plugin {obj!r}: kind must be one of {', '.join(KINDS)}, not {k!r}")
    if kind is not None and k != kind:
        raise PluginContractError(f"plugin {n!r} is a {k}, not a {kind}")
    if not isinstance(n, str) or not _NAME.match(n):
        raise PluginContractError(f"{k} plugin {obj!r}: name must be 1 .. 64 characters of a-z, 0-9 and _, not {n!r}")
    v = getattr(obj, "version", "unknown")
    if not isinstance(v, str) or not v or len(v.encode()) > 256 or any(ord(c) < 32 for c in v):
        raise PluginContractError(f"{k} plugin `{n}`: version must be 1 .. 256 bytes of text, not {v!r}")
    abi = getattr(obj, "abi", ABI_VERSION)
    if abi != ABI_VERSION:
        raise PluginContractError(f"{k} plugin `{n}` was written for plugin ABI {abi!r}; this engine speaks plugin ABI {ABI_VERSION}")
    if hasattr(obj, "caps"):
        caps = _caps_set(obj.caps)
    else:
        caps = frozenset({"text", "host_input", "device_input"} if k == "embedder" else set())
    if k == "embedder":
        check_embedder(obj)
    elif k == "reader":
        for attr in ("probe", "open"):
            if not callable(getattr(obj, attr, None)):
                raise PluginContractError(f"reader plugin `{n}` has no `{attr}` method")
        if "own_frames" in caps and "video_refs" in caps:
            raise PluginContractError(f"reader plugin `{n}` declares both own_frames and video_refs: one way to its pixels")
    else:
        if not isinstance(getattr(obj, "codecs", None), str) or not obj.codecs:
            raise PluginContractError(f"decoder plugin `{n}` has no `codecs` (a string such as \"av01\")")
        if not callable(getattr(obj, "open", None)):
            raise PluginContractError(f"decoder plugin `{n}` has no `open` method")
    return {"kind": k, "name": n, "version": v, "caps": caps}


_STATUS_OF = ((NotImplementedError, -7), (MemoryError, -9), (FileNotFoundError, -5), (ValueError, -1), (TypeError, -11))


def _status_of(e: BaseException) -> int:
    if isinstance(e, OmxError):
        return e.status
    for cls, status in _STATUS_OF:
        if isinstance(e, cls):
            return status
    return -8


class _Adapter:
    """A Python plugin behind a C descriptor: the ctypes struct, its callbacks and the message of the last failure."""

    def __init__(self, obj, meta: dict):
        self.obj, self.meta = obj, meta
        self._errs = threading.local()      # one message buffer per thread: a failure on one thread never overwrites another's
        self.strings = []                   # the C strings the descriptor points at
        kind = meta["kind"]
        self.last_error = LAST_ERROR(lambda _self: C.addressof(self._err()))
        if kind == "embedder":
            d = EmbedderTable()
            d.base = self._header(C.sizeof(EmbedderTable))
            d.info = EmbedderInfo(self._c(obj.model_id), int(obj.dim), int(bool(obj.normalized)))
            self.cb_frames = EMBED_FRAMES(self._embed_frames)
            self.cb_text = EMBED_TEXT(self._embed_text)
            d.embed_frames = self.cb_frames
            if "text" in meta["caps"]:
                d.embed_text = self.cb_text
        elif kind == "reader":              # F-241: the whole omx_reader table, each function a callback into the object
            d = ReaderTable()
            d.base = self._header(C.sizeof(ReaderTable))
            f = dict(ReaderTable._fields_)
            self.sources: dict = {}         # source handle (1, 2, ...) -> [the object's source, its info JSON bytes]
            self._next = 0
            self._sources_lock = threading.Lock()
            self.cb_probe = f["probe"](self._probe)
            self.cb_open = f["open"](self._open)
            self.cb_info = f["info"](self._info)
            self.cb_table = f["table"](self._table)
            self.cb_decode = f["decode"](self._decode)
            self.cb_frame_size = f["frame_size"](self._frame_size)
            self.cb_close = f["close"](self._close)
            d.probe, d.open, d.info, d.table = self.cb_probe, self.cb_open, self.cb_info, self.cb_table
            d.decode, d.frame_size, d.close = self.cb_decode, self.cb_frame_size, self.cb_close
        else:                               # decoders get their adapter with a later ticket (F-240 left them header-only)
            d = self._header(C.sizeof(PluginHeader))
        self.desc = d

    def _c(self, s: str) -> bytes:
        b = s.encode()
        self.strings.append(b)
        return b

    def _header(self, size: int) -> PluginHeader:
        m = self.meta
        return PluginHeader(size, ABI_VERSION, KINDS[m["kind"]], self._c(m["name"]), self._c(m["version"]), _caps_bits(m["caps"]),
                      None, self.last_error)

    def _err(self):
        b = getattr(self._errs, "buf", None)
        if b is None:
            b = self._errs.buf = C.create_string_buffer(b"", 4096)
        return b

    def _fail(self, e: BaseException) -> int:
        if isinstance(e, (KeyboardInterrupt, SystemExit)):     # F-241c: re-raised in Python once the C call returns
            from . import _lib
            _lib.hold_interrupt(e)
        msg = f"{type(e).__name__}: {e}".encode("utf-8", "replace")[:4095]
        C.memmove(self._err(), msg + b"\0", len(msg) + 1)
        s = _status_of(e)
        return s if -11 <= s <= -1 else PluginError.status

    def _fail_reader(self, e: BaseException) -> int:
        """A reader callback's failure (F-241b): an OmxError keeps its own code (a reader raises FormatError for a bad file,
        ArgError for a bad option) when it is a failing one (-11 .. -1; F-241c: status 0 or a made-up number would pass the
        failure off as success or as an unknown code), anything else is the plugin's fault (OMX_E_PLUGIN), never ARG or FAILED
        by its type."""
        self._fail(e)
        return e.status if isinstance(e, OmxError) and -11 <= e.status <= -1 else PluginError.status

    def _embed_frames(self, _self, view, out) -> int:
        try:
            v = view.contents
            n, ch, h, w = int(v.n), int(v.channels), int(v.height), int(v.width)
            if v.on_device:
                frames = _DeviceView((n, ch, h, w), int(v.data or 0), int(v.device_id))
            else:
                size = n * ch * h * w
                buf = (C.c_uint8 * size).from_address(v.data) if size else (C.c_uint8 * 0)()
                frames = np.frombuffer(buf, np.uint8).reshape(n, ch, h, w)
                frames.flags.writeable = False
            rows = np.ascontiguousarray(self.obj.embed_frames(frames), dtype=np.float32)
            dim = int(self.obj.dim)
            if rows.shape != (n, dim):
                raise PluginContractError(f"embed_frames returned shape {rows.shape}, not ({n}, {dim})")
            C.memmove(out, rows.ctypes.data, rows.nbytes)
            return 0
        except BaseException as e:          # a callback must never raise into C
            return self._fail(e)

    def _embed_text(self, _self, texts, n, out) -> int:
        try:
            words = [texts[i].decode("utf-8", "replace") for i in range(int(n))]
            rows = np.ascontiguousarray(self.obj.embed_text(words), dtype=np.float32)
            dim = int(self.obj.dim)
            if rows.shape != (int(n), dim):
                raise PluginContractError(f"embed_text returned shape {rows.shape}, not ({int(n)}, {dim})")
            C.memmove(out, rows.ctypes.data, rows.nbytes)
            return 0
        except BaseException as e:
            return self._fail(e)


    # ---- the reader table (F-241): a Python reader object behind omx_reader ------------------------------------------------
    # The object: probe(path) -> 0 .. 100; open(path, options) -> a source with info() -> dict, table(name) -> anything pyarrow
    # reads as a stream (a Table, a RecordBatchReader, an object with __arrow_c_stream__), and with own_frames decode(camera,
    # episodes, times) -> uint8 (n, 3, H, W) and frame_size(camera, episode) -> (H, W); close() optional.

    def _src(self, source):
        with self._sources_lock:
            entry = self.sources.get(int(source or 0))
        if entry is None:
            raise PluginContractError(f"reader `{self.meta['name']}`: source {source} is not open")
        return entry

    def _probe(self, _self, path) -> int:
        try:
            score = self.obj.probe(path.decode("utf-8", "surrogateescape"))
            if isinstance(score, bool) or not isinstance(score, (int, np.integer)):
                return -1                   # outside the contract: the engine skips the reader
            return int(max(min(int(score), 2 ** 31 - 1), -2 ** 31))
        except BaseException as e:          # a probe that fails claims nothing
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                from . import _lib
                _lib.hold_interrupt(e)
            return 0

    def _open(self, _self, path, options, out) -> int:
        try:
            opts = json.loads(options.decode()) if options else None
            src = self.obj.open(path.decode("utf-8", "surrogateescape"), opts)
            with self._sources_lock:
                self._next += 1
                h = self._next
                self.sources[h] = [src, None]
            out[0] = h
            return 0
        except BaseException as e:
            return self._fail_reader(e)

    def _info(self, _self, source, out) -> int:
        try:
            entry = self._src(source)
            info = entry[0].info() if callable(getattr(entry[0], "info", None)) else entry[0].info
            if not isinstance(info, dict):
                raise PluginContractError(f"reader `{self.meta['name']}`: info() returned {type(info).__name__}, not a dict")
            entry[1] = json.dumps(info).encode()        # kept until close: the engine reads it after this call
            out[0] = entry[1]
            return 0
        except BaseException as e:
            return self._fail_reader(e)

    def _table(self, _self, source, name, out) -> int:
        try:
            import pyarrow as pa
            entry = self._src(source)
            t = entry[0].table(name.decode())
            if isinstance(t, pa.RecordBatch):
                t = pa.Table.from_batches([t])
            if isinstance(t, pa.Table):
                t = t.to_reader()
            elif not isinstance(t, pa.RecordBatchReader):
                if not hasattr(t, "__arrow_c_stream__"):
                    raise PluginContractError(f"reader `{self.meta['name']}`: table({name.decode()!r}) returned "
                                              f"{type(t).__name__}, not a pyarrow Table / RecordBatchReader")
                t = pa.RecordBatchReader.from_stream(t)
            t._export_to_c(int(out))
            return 0
        except BaseException as e:
            return self._fail_reader(e)

    def _decode(self, _self, source, camera, episodes, times, n, dst, dst_bytes) -> int:
        try:
            entry = self._src(source)
            n = int(n)
            eps = np.ctypeslib.as_array((C.c_int64 * n).from_address(episodes)).copy() if n else np.empty(0, np.int64)
            ts = np.ctypeslib.as_array((C.c_double * n).from_address(times)).copy() if n else np.empty(0, np.float64)
            px = np.ascontiguousarray(entry[0].decode(camera.decode(), eps, ts), dtype=np.uint8)
            h, w = entry[0].frame_size(camera.decode(), int(eps[0])) if n else (0, 0)
            if px.ndim != 4 or px.shape[0] != n or px.shape[1] != 3 or px.nbytes != int(dst_bytes) or \
                    (n and tuple(px.shape[2:]) != (int(h), int(w))):
                raise PluginContractError(f"reader `{self.meta['name']}`: decode returned shape {px.shape}, not ({n}, 3, {h}, {w}) "
                                          f"of {int(dst_bytes)} bytes (H, W as frame_size gives)")
            C.memmove(dst, px.ctypes.data, px.nbytes)
            return 0
        except BaseException as e:
            return self._fail_reader(e)

    def _frame_size(self, _self, source, camera, episode, out) -> int:
        try:
            entry = self._src(source)
            h, w = entry[0].frame_size(camera.decode(), int(episode))
            out[0], out[1] = int(h), int(w)
            return 0
        except BaseException as e:
            return self._fail_reader(e)

    def _close(self, _self, source):
        try:
            with self._sources_lock:
                entry = self.sources.pop(int(source or 0), None)
            if entry is not None and callable(getattr(entry[0], "close", None)):
                entry[0].close()
        except BaseException as e:          # close never fails (void in C); an interrupt is held for the caller (F-241d)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                from . import _lib
                _lib.hold_interrupt(e)


class _DeviceView:
    """Frames in GPU memory handed to a Python embedder: `__cuda_array_interface__` (torch.as_tensor / cupy read it)."""

    def __init__(self, shape, ptr: int, device_id: int):
        self.shape, self.ptr, self.device_id = shape, ptr, device_id

    @property
    def __cuda_array_interface__(self):
        # read-only False: torch.as_tensor refuses True ("the read only flag is not supported", F-239); the plugin must not write
        return {"shape": self.shape, "typestr": "|u1", "data": (self.ptr, False), "version": 3, "strides": None}


def register(obj: Any, *, kind: str | None = None, name: str | None = None) -> Any:
    """Adapt a Python plugin object into the engine's registry (so C and the engine's pipelines call it) and return it.
    `kind` / `name` default to the object's own (needed only for an F-230 embedder without them). `PluginContractError`
    when it breaks the contract, `PluginError` when the engine refuses it (a kind and name already registered).

    >>> class Ones:                                   # an embedder of your own: every frame -> (1, 1, 1)
    ...     kind, name, version, abi, caps = "embedder", "ones_example", "0.1", 1, {"host_input"}
    ...     model_id, dim, normalized = "example/ones@1", 3, False
    ...     def embed_frames(self, frames): return np.ones((len(frames), 3), np.float32)
    ...     def embed_text(self, texts): raise NotImplementedError
    >>> e = robot.plugins.register(Ones())
    >>> robot.plugins.get("embedder", "ones_example") is e
    True
    >>> ds.embed(e, episodes=[3]).embedder["model_id"]               # the engine's pipeline calls it
    'example/ones@1'
    """
    meta = _meta(obj, kind, name)
    key = (meta["kind"], meta["name"])
    with _lock:
        if _python.get(key) is obj:
            return obj
        L = _require_native()
        ad = _Adapter(obj, meta)
        _check(L.omx_plugin_register(C.addressof(ad.desc)))
        _keep.append(ad)
        _python[key] = obj
    return obj


def descriptor(obj: Any) -> int:
    """F-239: the address of `obj`'s descriptor in the engine's registry, what the engine's pipelines call (`omx_dataset_embed`):
    a NativePlugin's own, or a Python plugin's adapter (registered now when it is not yet). `PluginError` when another plugin of
    that kind and name is registered (the engine would call that one).

    >>> m = robot.plugins.get("embedder", "meancolor")
    >>> robot.plugins.descriptor(m) == m.address
    True
    """
    if isinstance(obj, NativePlugin):
        return obj.address
    register(obj)
    with _lock:
        for ad in _keep:
            if ad.obj is obj:
                return C.addressof(ad.desc)
    raise PluginContractError(f"plugin {obj!r} is not in the engine's registry")


# ---- native plugins seen from Python ------------------------------------------------------------------------------------

class NativePlugin:
    """A plugin in the engine's registry (built in, a library, or a C program's registration): its facts, its descriptor's
    function table (`.table`, the ctypes struct, when `info.table`), and for embedders the Embedder contract over that table
    (`model_id`, `dim`, `normalized`, `embed_frames(frames)` for uint8 (n, 3, H, W) host arrays, `embed_text(texts)`).

    >>> m = robot.plugins.get("embedder", "meancolor")
    >>> m
    <NativePlugin embedder meancolor 1.0.0 (library)>
    >>> m.embed_frames(ds.decode(3, [0.0, 0.5], device="cpu").numpy()).shape
    (2, 48)
    """

    def __init__(self, info: PluginInfo):
        self.info = info
        self.kind, self.name, self.version, self.caps = info.kind, info.name, info.version, info.caps
        self.address = info.address
        self.table = TABLES[info.kind].from_address(info.address) if info.table else None
        if info.kind == "embedder" and self.table is not None:
            self.model_id = self.table.info.model_id.decode()
            self.dim = int(self.table.info.dim)
            self.normalized = bool(self.table.info.normalized)

    def __repr__(self) -> str:
        return f"<NativePlugin {self.kind} {self.name} {self.version} ({self.info.source})>"

    def lock(self) -> Any:
        """A context manager held around every call into this plugin's table unless it declares thread_safe: the engine's own
        call guard of the plugin (omx_plugin_call_begin / _end), the one its embed and decode calls hold, so Python's calls
        (embed_frames / embed_text take it) and the engine's never overlap inside the plugin. Hold it when calling `.table`
        yourself, and never around an engine call into the same plugin (ds.embed with it: the guard is not re-entrant)."""
        if "thread_safe" in self.caps:
            return _NoLock()
        L = _engine_guard_lib()
        if L is None:                                   # a library built before F-239b: Python's own lock per descriptor
            return _call_lock(self.address)
        return _EngineGuard(L, self.address)

    def _raise(self, status: int):
        p = self.table.base
        msg = ""
        if p.last_error:
            msg = _c_message(p.last_error(p.self) or 0)       # read under the call's lock, before another call replaces it
        raise from_status(status, f"{self.kind} plugin `{self.name}`: {msg or 'failed (no message)'}")

    def embed_frames(self, frames: np.ndarray) -> np.ndarray:
        """The plugin's embed_frames over uint8 (n, 3, H, W) host frames: float32 (n, dim), checked as the engine checks."""
        if self.kind != "embedder" or self.table is None:
            raise PluginContractError(f"{self.kind} plugin `{self.name}` has no embed_frames")
        f = np.ascontiguousarray(frames, dtype=np.uint8)
        if f.ndim != 4:
            raise PluginContractError(f"frames must be uint8 (n, 3, H, W), not shape {f.shape}")
        n = f.shape[0]
        first = self.address not in _checked and n > 0
        # the first batch gets a guard row past the n the plugin may write, and NaN everywhere: a plugin writing another
        # width, too few values or non-finite ones is named here instead of corrupting an index later
        out = np.full((n + 1, self.dim), np.nan, np.float32) if first else np.empty((n, self.dim), np.float32)
        v = FramesView(n, f.shape[1], f.shape[2], f.shape[3], 0, -1, f.ctypes.data)
        with self.lock():
            st = self.table.embed_frames(self.table.base.self, C.byref(v), out.ctypes.data_as(C.POINTER(C.c_float)))
            if st != 0:
                self._raise(st)
        if first:
            self._check_first_batch(out)
            out = out[:n]
        elif not np.isfinite(out).all():          # every batch (F-238 re-review: one that turns bad on batch 2 reached an index)
            raise from_status(-11, f"embedder plugin `{self.name}`: embed_frames wrote a value that is not finite (NaN or infinity)")
        return out

    def _check_first_batch(self, out: np.ndarray):
        n, who = out.shape[0] - 1, f"embedder plugin `{self.name}`"
        if not np.isnan(out[n]).all():
            raise from_status(-11, f"{who}: embed_frames wrote past {n} rows of info.dim {self.dim} floats (does it use "
                                   f"another dim than it declares?)")
        rows = out[:n]
        if not np.isfinite(rows).all():
            raise from_status(-11, f"{who}: embed_frames left rows unwritten or wrote NaN / inf (want {n} x {self.dim} finite "
                                   f"floats; does it use another dim than it declares?)")
        if self.normalized:
            norms = np.linalg.norm(rows.astype(np.float64), axis=1)
            if np.abs(norms - 1).max() > 1e-3:
                raise from_status(-11, f"{who} declares info.normalized but its rows are not unit length (norms "
                                       f"{norms.min():.4g} .. {norms.max():.4g})")
        _checked.add(self.address)

    def embed_text(self, texts: "_builtin_list[str]") -> np.ndarray:
        """The plugin's embed_text: float32 (n, dim); NotImplementedError for a frames-only plugin (meancolor)."""
        if self.kind != "embedder" or self.table is None or "text" not in self.caps or not self.table.embed_text:
            raise NotImplementedError(f"{self.kind} plugin `{self.name}` does not embed text")
        enc = [t.encode() for t in texts]
        arr = (C.c_char_p * len(enc))(*enc)
        out = np.empty((len(enc), self.dim), np.float32)
        with self.lock():
            st = self.table.embed_text(self.table.base.self, arr, len(enc), out.ctypes.data_as(C.POINTER(C.c_float)))
            if st != 0:
                self._raise(st)
        return out


# ---- discovery --------------------------------------------------------------------------------------------------------

def _entry_points(group: str):
    from importlib.metadata import entry_points
    return _builtin_list(entry_points(group=group))


def _checkout_plugin(name: str):
    """plugins/<name>/ of this checkout (package omx_<name>, factory `plugin`), or None."""
    mod = f"omx_{name}"
    local = CHECKOUT_PLUGINS / name
    try:
        return importlib.import_module(mod).plugin
    except ModuleNotFoundError as e:
        if e.name != mod:
            raise
    if not (local / mod).is_dir():
        return None
    if str(local) not in sys.path:
        sys.path.insert(0, str(local))
    return importlib.import_module(mod).plugin


def import_plugin(name: str = DEFAULT) -> Any:
    """The plugin's package (module `omx_<name>`): installed, or from this checkout's plugins/<name>/ (F-230).

    >>> robot.plugins.import_plugin("embeddinggemma").__name__
    'omx_embeddinggemma'
    """
    if _checkout_plugin(name) is None:
        raise PluginNotFoundError(_not_found_message("embedder", name))
    return importlib.import_module(f"omx_{name}")


def _not_found_message(kind: str, name: str) -> str:
    local = CHECKOUT_PLUGINS / name
    old = f" (or the older `{OLD_GROUP}`, read for one release)" if kind == "embedder" else ""
    return (f"no {kind} plugin `{name}`: install one that declares the `{GROUP}` entry point `{name}`{old}, put its native "
            f"library in a folder of OMXCORE_PLUGIN_PATH, or put the package omx_{name} in {local}")


def _warn_old_group(name: str):
    warnings.warn(f"the `{OLD_GROUP}` entry point group is read for one release: declare `{name}` under `{GROUP}` instead",
                  DeprecationWarning, stacklevel=4)


def _ep_library(ep, target) -> Path:
    """An entry point's native library path: an absolute path as it is; a relative one against the folder of the entry point's
    module (never the current directory, which would let whatever folder Python was started in choose the code loaded)."""
    p = Path(target)
    if p.is_absolute():
        return p
    mod = sys.modules.get(ep.module) or importlib.import_module(ep.module)
    origin = getattr(mod, "__file__", None)
    if not origin:
        raise PluginContractError(f"entry point {ep.group}:{ep.name} names the relative library path {str(target)!r} and its "
                                  f"module {ep.module} has no file to resolve it against: give an absolute path")
    return Path(origin).resolve().parent / p


def _python_factory(kind: str, name: str):
    """(factory or library path, how it was found) for a Python-side plugin of that kind and name, or (None, None)."""
    for ep in _entry_points(GROUP):
        if ep.name == name:
            target = ep.load()
            if isinstance(target, (str, Path)):
                target = _ep_library(ep, target)
            return target, f"entry point {GROUP}:{name}"
    if kind == "embedder":
        for ep in _entry_points(OLD_GROUP):
            if ep.name == name:
                _warn_old_group(name)
                return ep.load(), f"entry point {OLD_GROUP}:{name}"
    f = _checkout_plugin(name)
    if f is not None:
        return f, f"checkout plugins/{name}"
    return None, None


def _make(kind: str, name: str, options: dict):
    """A Python plugin made from its factory (and registered when none of that kind and name is); a string entry point
    loads its native library. Returns the plugin, or None when no Python source has it."""
    target, how = _python_factory(kind, name)
    if target is None:
        return None
    if isinstance(target, (str, Path)):
        load_library(target)
        return _native_plugin(kind, name)
    obj = target(**options)
    meta = _meta(obj, kind, name if not hasattr(obj, "name") else None)
    if meta["name"] != name:
        raise PluginContractError(f"{how} made a plugin named `{meta['name']}`, not `{name}`")
    with _lock:
        if (kind, name) not in _python and _native() is not None:
            try:
                register(obj, kind=kind, name=name)
            except PluginError as e:
                if how.startswith(f"entry point {GROUP}"):
                    raise
                _refused.append(Refusal(None, kind, name, f"{how}: {e.message}"))
    return obj


def _native_plugin(kind: str, name: str):
    L = _native()
    if L is None or not _NAME.match(name):
        return None
    a = L.omx_plugin_find(KINDS[kind], name.encode())
    if not a:
        return None
    d = json.loads(L.omx_plugin_info_json(a).decode("utf-8", "replace"))
    return NativePlugin(_info_from_json(d, a, set(_python)))


def get(kind: str, name: str, **options: Any) -> Any:
    """The plugin of `kind` ("embedder", "reader", "decoder") named `name`: a Python plugin object (made from its factory with
    `options` the first time, or again whenever options are given; the first one made is the one the registry holds), or a
    NativePlugin for one in the engine. `PluginNotFoundError` (a ModuleNotFoundError) when nothing has that name.

    >>> robot.plugins.get("embedder", "meancolor")
    <NativePlugin embedder meancolor 1.0.0 (library)>
    >>> robot.plugins.get("reader", "lerobot").info.source
    'builtin'
    """
    if kind not in KINDS:
        raise PluginContractError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    with _lock:
        held = _python.get((kind, name))
        if held is not None and not options:
            return held
        if held is None:
            native = _native_plugin(kind, name)
            if native is not None:
                return native
        obj = _make(kind, name, options)
    if obj is None:
        raise PluginNotFoundError(_not_found_message(kind, name))
    return obj


def _scan_python():
    """Make and register every Python plugin the entry points (both groups) and the checkout offer, once; failures become
    refusals, never errors of list()."""
    global _scanned
    with _lock:
        if _scanned:
            return
        _scanned = True
        seen = set()
        sources = [(ep, GROUP) for ep in _entry_points(GROUP)] + [(ep, OLD_GROUP) for ep in _entry_points(OLD_GROUP)]
        for ep, group in sources:
            if ep.name in seen:
                continue
            seen.add(ep.name)
            try:
                if group == OLD_GROUP:
                    _warn_old_group(ep.name)
                target = ep.load()
                if isinstance(target, (str, Path)):
                    load_library(_ep_library(ep, target))
                    continue
                obj = target()
                meta = _meta(obj, "embedder" if group == OLD_GROUP else None, ep.name if not hasattr(obj, "name") else None)
                if (meta["kind"], meta["name"]) not in _python and _native() is not None:
                    register(obj, kind=meta["kind"], name=meta["name"])
            except Exception as e:
                _refused.append(Refusal(None, None, ep.name, f"entry point {group}:{ep.name}: {type(e).__name__}: {e}"))
        if CHECKOUT_PLUGINS.is_dir():
            for d in sorted(CHECKOUT_PLUGINS.iterdir()):
                if d.name in seen or not (d / f"omx_{d.name}" / "__init__.py").is_file():
                    continue
                try:
                    f = _checkout_plugin(d.name)
                    obj = f() if f is not None else None
                    if obj is not None:
                        meta = _meta(obj, None if hasattr(obj, "kind") else "embedder", None if hasattr(obj, "name") else d.name)
                        if (meta["kind"], meta["name"]) not in _python and _native() is not None:
                            register(obj, kind=meta["kind"], name=meta["name"])
                except Exception as e:
                    _refused.append(Refusal(str(d), None, d.name, f"checkout plugins/{d.name}: {type(e).__name__}: {e}"))


def list(kind: str | None = None) -> "_builtin_list[PluginInfo]":
    """Every plugin in the registry (built-ins, libraries, C registrations, and the Python plugins, made and registered on
    the first call), in registration order; `kind` keeps one kind.

    >>> [p.name for p in robot.plugins.list("decoder")][:1]          # the built-in first
    ['nvdec']
    >>> "meancolor" in [p.name for p in robot.plugins.list("embedder")]
    True
    """
    if kind is not None and kind not in KINDS:
        raise PluginContractError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    _scan_python()
    L = _require_native()
    reg = _registry()
    addr = _addresses(L)
    names = set(_python)
    out = [_info_from_json(d, addr.get((d["kind"], d["name"])), names) for d in reg["plugins"]]
    return [p for p in out if kind is None or p.kind == kind]


def refused() -> "_builtin_list[Refusal]":
    """What the registry refused, with the reason: libraries on the path, registrations, and Python entry points
    (`mx robot plugins` prints the native ones under "refused").

    >>> [r.reason for r in robot.plugins.refused() if not r.reason]
    []
    """
    out = []
    L = _native()
    if L is not None:
        for r in _registry()["refused"]:
            out.append(Refusal(r.get("path"), r.get("kind"), r.get("name"), r["reason"]))
    return out + _builtin_list(_refused)


def search_path() -> "_builtin_list[str]":
    """The folders the engine scans for plugin libraries, in order (OMXCORE_PLUGIN_PATH first, a checkout's plugins/*/build).

    >>> any(p.endswith("plugins/meancolor/build") for p in robot.plugins.search_path())
    True
    """
    return _builtin_list(_registry()["search_path"])


# ---- the F-230 names, kept --------------------------------------------------------------------------------------------

def _embedder(name: str = DEFAULT, **kwargs):
    """An embedder by name, made fresh each call as load_embedder always did (no warning: the package's own callers)."""
    native = None if (("embedder", name) in _python) else _native_plugin("embedder", name)
    if native is not None and not kwargs:
        return check_embedder(native)
    obj = _make("embedder", name, kwargs)
    if obj is None:
        raise PluginNotFoundError(_not_found_message("embedder", name))
    return check_embedder(obj)


def load_embedder(name: str = DEFAULT, **kwargs: Any) -> Any:
    """Deprecated (one release): `robot.plugins.get("embedder", name)`. A plugin instance by name, made fresh each call:
    the `omxcore.plugins` entry point, else the older `omxcore.embedders` one, else the checkout's copy.

    >>> robot.load_embedder("meancolor").model_id                    # warns DeprecationWarning
    'omxcore/meancolor-grid4@1'
    """
    warnings.warn("omxcore.robot.plugins.load_embedder is deprecated and goes in the next release: use "
                  "robot.plugins.get(\"embedder\", name)", DeprecationWarning, stacklevel=2)
    return _embedder(name, **kwargs)


def embed(ds: "Dataset", episodes: "_builtin_list[int] | None" = None, fps: float = 1.0, camera: str | None = None,
          model: Any = None, log: Any = print) -> "tuple[Any, dict]":
    """Deprecated (one release): `ds.embed("embeddinggemma")`. The robot pipeline through the default plugin (EmbeddingGemma):
    a moments table and stats. `model`: a loaded sentence-transformers model to reuse (as before F-230).

    >>> import torch                                                 # the model runs in the robotics env
    >>> table, stats = robot.plugins.embed(ds, episodes=[3], log=lambda *a: None)
    >>> table.num_rows, table.schema.field("vector").type.list_size
    (13, 768)
    """
    # F-242: the registry's instance (a fresh one is refused as a duplicate once list() or get() registered the plugin, and the
    # engine's pipeline only calls registered descriptors); a caller's own `model` still makes a fresh one
    plugin = _embedder(DEFAULT, model=model) if model is not None else check_embedder(get("embedder", DEFAULT))
    return plugin.embed_dataset(ds, episodes, fps=fps, camera=camera, log=log)


__all__ = ["list", "get", "register", "load_library", "refused", "search_path", "check_embedder", "descriptor",
           "import_plugin", "load_embedder", "embed", "NativePlugin", "PluginInfo", "Refusal", "Embedder"]
