"""The moments index, native (F-237): `omx_index` through ctypes (docs/design/robot-api.md 1.2 `Index`, docs/c-api.md).

    import omxcore.robot as robot
    idx = robot.load_index("build/robotics/index.parquet")          # the reference's pool format; the embedder it records
    idx.search(like=("lerobot/svla_so100_pickplace", 3), where="t > 2 AND task LIKE '%cube%'", k=5)    # a pyarrow Table
    ds = robot.open("lerobot/svla_so100_pickplace").use_index(idx)  # its moments become SQL table `moments`
    ds.search(like=3, k=5)                                          # limited to this dataset

Everything that ranks or filters runs in the engine: the ranking (CPU SIMD or the GPU), the SQL `where` (the engine's filter over
the moments table, `t` included), the Parquet read and write with the `omxcore.embedder` key-value metadata. Python adds the
types (pyarrow, NumPy), embeds a phrase with the plugin (a phrase in C is a vector: F-239 brings native embedders), and turns a
pyarrow Expression or a boolean mask (the caller's own filter) into the keep bitmap the C call takes.
"""
from __future__ import annotations

import ctypes as C
import functools
import json
import threading
import os
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _lib
from .errors import ArgError, ClosedError, EmbedderMismatch

if TYPE_CHECKING:
    from .dataset import Dataset
    from .plugins import Embedder

UNITS = {"episode": 0, "moment": 1}
QUERY_VECTOR, QUERY_LIKE = 0, 1
EMBEDDER_KEY = b"omxcore.embedder"


class EmbedderInfo(C.Structure):
    _fields_ = [("model_id", C.c_char_p), ("dim", C.c_int64), ("normalized", C.c_int64),
                ("plugin", C.c_char_p), ("plugin_version", C.c_char_p)]


class SearchQuery(C.Structure):
    _fields_ = [("size", C.c_int64), ("kind", C.c_int64), ("vector", C.c_void_p), ("dim", C.c_int64),
                ("n_like", C.c_int64), ("like_datasets", C.c_void_p), ("like_episodes", C.c_void_p),
                ("where", C.c_char_p), ("keep", C.c_void_p), ("keep_bytes", C.c_int64), ("k", C.c_int64),
                ("unit", C.c_int64), ("exclude_examples", C.c_int64), ("device", C.c_int64)]


_SIG = None


def _L():
    """The library with the index functions' signatures declared (once)."""
    global _SIG
    L = _lib.lib()
    if _SIG is None:
        i32, i64, ptr, s = C.c_int32, C.c_int64, C.c_void_p, C.c_char_p
        sig = {"omx_index_create": (i32, [ptr, ptr]), "omx_index_open": (i32, [s, ptr]), "omx_index_free": (None, [ptr]),
               "omx_index_save": (i32, [ptr, s]), "omx_index_add": (i32, [ptr, ptr, s, ptr, ptr, i64, ptr]),
               "omx_index_rows": (i64, [ptr]), "omx_index_episodes": (i64, [ptr]), "omx_index_dim": (i64, [ptr]),
               "omx_index_embedder": (i32, [ptr, ptr]), "omx_index_embedder_json": (s, [ptr]),
               "omx_index_check_embedder": (i32, [ptr, ptr]), "omx_index_table": (i32, [ptr, ptr]),
               "omx_index_search": (i32, [ptr, ptr, ptr]), "omx_dataset_attach_index": (i32, [ptr, ptr, s])}
        if not hasattr(L, "omx_index_search"):
            raise ImportError(f"{_lib.library_path()} has no omx_index_* functions (built before F-237): rebuild it with "
                              "`pixi run bash scripts/build_robot_capi.sh`")
        for name, (res, args) in sig.items():
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
        if hasattr(L, "omx_index_add_device"):
            L.omx_index_add_device.restype = i32
            L.omx_index_add_device.argtypes = [ptr, ptr, s, ptr, ptr, i64, C.c_size_t, i64]
        _SIG = sig
    return L


def _info_struct(e) -> tuple[EmbedderInfo, list]:
    """An embedder plugin (model_id, dim, normalized[, name, version]) or a dict of the same as the C struct (and the bytes it points at)."""
    if isinstance(e, dict):
        d = e
    else:
        d = {"model_id": e.model_id, "dim": e.dim, "normalized": e.normalized, "plugin": getattr(e, "name", None),
             "plugin_version": getattr(e, "version", None)}
    keep = [str(d["model_id"]).encode(), (d.get("plugin") or "").encode(), str(d.get("plugin_version") or "").encode()]
    return EmbedderInfo(keep[0], int(d["dim"]), 1 if d["normalized"] else 0, keep[1], keep[2]), keep


def _plain(t: pa.Table) -> pa.Table:
    """A small result with its TEXT (dictionary) columns as plain strings."""
    cols = {}
    for name in t.column_names:
        c = t.column(name)
        cols[name] = c.cast(pa.string()) if pa.types.is_dictionary(c.type) else c
    return pa.table(cols)


def _locked(f):
    """One call into the engine on this index at a time (F-237 review: the C handle is one thread at a time, but ctypes releases
    the GIL, so 8 threads searching one index on the GPU raced and aborted the process)."""
    @functools.wraps(f)
    def w(self, *a, **k):
        with self._mutex:
            return f(self, *a, **k)
    return w


class Index(_lib._Handle):
    """A moments index (`omx_index`): the moments table (dataset, robot, episode, t, task, seconds, vector), the embedder that
    made the vectors, and the engine's ranking over them.

    `robot.MomentIndex` (`robot.load_index`, `ds.embed` and `robot.embed` make one). Vectors made outside the engine:

    >>> idx = robot.MomentIndex(dim=4)                      # or MomentIndex(embedder=plugin): the model recorded
    >>> vectors = np.eye(4, dtype=np.float32)[[0, 1, 0, 2]]
    >>> idx.add(ds, [3, 3, 7, 9], [0.0, 1.0, 0.0, 0.0], vectors)
    <Index 4 moments, 3 episodes, 4-d, no embedder>
    >>> idx.search(vector=[1, 0, 0, 0], k=2).column("episode").to_pylist()
    [3, 7]
    >>> robot.load_index(idx.save("pool.parquet")).search(like=3, k=1).column("episode").to_pylist()
    [7]
    """

    stats: dict | None = None     # F-239: {dataset: {frames, episodes, batches, decode_s, embed_s, wall_s, on_device}} after ds.embed

    def __init__(self, dim: int | None = None, *, embedder: "Embedder | dict | None" = None,
                 _handle: C.c_void_p | None = None):
        if _handle is not None:
            self._h = _handle
            return
        if embedder is None and dim is None:
            raise ArgError("Index(dim=...) or Index(embedder=...): the vectors' width is needed")
        if embedder is not None:
            info, keep = _info_struct(embedder)
            if dim is not None and int(dim) != info.dim:
                raise EmbedderMismatch(f"dim {dim} but the embedder makes {info.dim}-wide vectors")
        else:
            info, keep = EmbedderInfo(None, int(dim), 0, None, None), []
        h = C.c_void_p()
        _lib._check(_L().omx_index_create(C.byref(info), C.byref(h)))
        self._h = h

    @classmethod
    def open(cls, path: str | os.PathLike) -> "Index":
        """A saved pool (the reference's Parquet or one `save` wrote); `load` is the same call. FileError when it cannot be
        read, FormatError when it is not a moments index.

        >>> path = ds.embed("meancolor", episodes=range(8)).save("pool.parquet")
        >>> robot.MomentIndex.open(path)
        <Index 103 moments, 8 episodes, 48-d, omxcore/meancolor-grid4@1>
        """
        h = C.c_void_p()
        _lib._check(_L().omx_index_open(str(path).encode(), C.byref(h)))
        return cls(_handle=h)

    load = open

    @property
    def _mutex(self) -> threading.RLock:
        m = self.__dict__.get("_mx")
        if m is None:
            m = self.__dict__.setdefault("_mx", threading.RLock())   # (setdefault: two first callers get one lock)
        return m

    @_locked
    def close(self) -> None:
        """Free the native index. A second call does nothing; other methods then raise ClosedError.

        >>> idx = robot.MomentIndex(dim=4)
        >>> idx.close(); idx.closed
        True
        """
        if not self.closed:
            _L().omx_index_free(self._h)
            self._h = C.c_void_p()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @_locked
    def __len__(self) -> int:
        return _L().omx_index_rows(self._live())

    def __repr__(self) -> str:
        if self.closed:
            return "<Index closed>"
        e = self.embedder
        return f"<Index {len(self)} moments, {self.episode_count} episodes, {self.dim}-d, {e['model_id'] if e else 'no embedder'}>"

    @property
    @_locked
    def dim(self) -> int:
        """The vectors' width."""
        return _L().omx_index_dim(self._live())

    @property
    @_locked
    def episode_count(self) -> int:
        """The (dataset, episode) groups the moments name: an episode search's `row` is one of 0 .. episode_count - 1."""
        return _L().omx_index_episodes(self._live())

    @property
    @_locked
    def embedder(self) -> dict | None:
        """The embedder the index records (`{"model_id", "dim", "normalized"[, "plugin", "plugin_version"]}`, as the file holds
        it), or None for a pool that records none."""
        raw = _L().omx_index_embedder_json(self._live())
        return json.loads(raw) if raw else None

    @property
    @_locked
    def embedder_json(self) -> str:
        """The `omxcore.embedder` metadata exactly as recorded ("" when none)."""
        return (_L().omx_index_embedder_json(self._live()) or b"").decode()

    @_locked
    def check_embedder(self, embedder: "Embedder | dict") -> None:
        """EmbedderMismatch unless `embedder`'s vectors can search this index (its model, when one is recorded, and its width).

        >>> idx = ds.embed("meancolor", episodes=range(8))
        >>> idx.check_embedder({"model_id": "omxcore/meancolor-grid4@1", "dim": 48, "normalized": True})
        >>> idx.check_embedder({"model_id": "other/model", "dim": 48, "normalized": True})
        Traceback (most recent call last):
        omxcore.robot.errors.EmbedderMismatch: OMX_E_MISMATCH: ...
        """
        info, keep = _info_struct(embedder)
        _lib._check(_L().omx_index_check_embedder(self._live(), C.byref(info)))

    @property
    @_locked
    def table(self) -> pa.Table:
        """The moments table (zero copy: the engine's buffers)."""
        h = C.c_void_p()
        _lib._check(_L().omx_index_table(self._live(), C.byref(h)))
        with _lib.Result(h) as r:
            return r.to_arrow()

    @_locked
    def save(self, path: str | os.PathLike) -> Path:
        """Parquet, the embedder under `omxcore.embedder` (byte for byte as it was read). Returns the path.

        >>> ds.embed("meancolor", episodes=range(8)).save("pools/so100.parquet")
        PosixPath('pools/so100.parquet')
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        _lib._check(_L().omx_index_save(self._live(), str(p).encode()))
        return p

    @_locked
    def add(self, ds: "Dataset", episodes: Sequence[int] | np.ndarray, t: Sequence[float] | np.ndarray,
            vectors: "np.ndarray | object", *, dataset: str | None = None) -> "Index":
        """Append moments of `ds` (a `robot.open` Dataset, or a native one): episodes[i] at t[i] seconds with vectors[i] (host
        array or CUDA `__cuda_array_interface__` tensor, copied D2D on the GPU with no host round trip). The `dataset` column is
        `dataset` (default: the repo id `robot.open` resolved). Returns self.

        >>> idx = robot.MomentIndex(dim=2).add(ds, [3, 7], [0.0, 1.5], np.array([[1, 0], [0, 1]], np.float32))
        >>> idx.table.select(["dataset", "episode", "t"]).to_pylist()
        [{'dataset': 'lerobot/svla_so100_pickplace', 'episode': 3, 't': 0.0}, {'dataset': 'lerobot/svla_so100_pickplace', 'episode': 7, 't': 1.5}]
        """
        h = self._live()
        native = getattr(ds, "native", ds)
        nh = native._live()
        name = dataset or getattr(ds, "repo", None)
        e = np.ascontiguousarray(episodes, np.int64).reshape(-1)
        ts = np.ascontiguousarray(t, np.float64).reshape(-1)
        dev = _lib._cuda_vectors(vectors, self.dim, mismatch_cls=EmbedderMismatch)
        if dev is not None:
            ptr, dev_id, n = dev
            if n != e.size or ts.size != e.size:
                raise ArgError(f"add: {e.size} episodes, {ts.size} times and vectors of CUDA shape ({n}, {self.dim}) (want ({e.size}, {self.dim}))")
            _lib._check(_L().omx_index_add_device(h, nh, name.encode() if name else None, _lib._addr(e),
                                                  _lib._addr(ts), e.size, ptr, dev_id))
            self._meta = None
            return self
        v = np.ascontiguousarray(vectors, np.float32)
        if v.ndim != 2 or v.shape[0] != e.size or ts.size != e.size:
            raise ArgError(f"add: {e.size} episodes, {ts.size} times and vectors of shape {v.shape} (want ({e.size}, {self.dim}))")
        if v.shape[1] != self.dim:
            raise EmbedderMismatch(f"add: {v.shape[1]}-wide vectors; the index holds {self.dim}-wide vectors")
        _lib._check(_L().omx_index_add(h, nh, name.encode() if name else None, _lib._addr(e),
                                        _lib._addr(ts), e.size, _lib._addr(v)))
        self._meta = None
        return self

    # --- search --------------------------------------------------------------------------------------------------------
    def _moments(self) -> tuple[pa.Table, np.ndarray]:
        """The moments without their vectors, and each moment's episode group (first-seen order, the engine's numbering)."""
        meta = getattr(self, "_meta", None)
        if meta is None:
            t = self.table.drop_columns(["vector"])
            ds_codes = pc.dictionary_encode(t.column("dataset")).combine_chunks().indices.to_numpy().astype(np.int64)
            key = ds_codes * (1 << 40) + t.column("episode").to_numpy()
            uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
            rank = np.empty(len(uniq), np.int64)
            rank[np.argsort(first, kind="stable")] = np.arange(len(uniq))
            meta = self._meta = (_plain(t), rank[inv].reshape(-1))
        return meta

    def _mask(self, where) -> np.ndarray:
        """A pyarrow Expression or a boolean mask (one entry a moment, or an episode) as a mask over the moments."""
        t, group = self._moments()
        if isinstance(where, pc.Expression):
            import pyarrow.dataset as pads
            rows = pads.dataset(t.append_column("_row", pa.array(np.arange(len(t))))).to_table(filter=where)
            m = np.zeros(len(t), bool)
            m[rows.column("_row").to_numpy()] = True
            return m
        m = np.asarray(where)
        if m.dtype != np.bool_ or m.ndim != 1 or m.size not in (len(t), self.episode_count):
            raise ArgError(f"where= as a mask is booleans, one a moment ({len(t)}) or an episode ({self.episode_count}); "
                           f"got {m.dtype} {m.shape}")
        return m if m.size == len(t) else m[group]

    def _vector(self, phrase, vector, embedder) -> np.ndarray:
        if phrase is not None:
            if embedder is None:
                embedder = (self.embedder or {}).get("plugin") or "embeddinggemma"
            if isinstance(embedder, str):
                embedder = self._named_embedder(embedder)
            self.check_embedder(embedder)
            return np.asarray(embedder.embed_text([phrase])[0], np.float32)
        q = np.asarray(vector, np.float32)
        if q.ndim != 1 or q.shape[0] != self.dim:
            raise EmbedderMismatch(f"a query vector of shape {q.shape}; the index holds {self.dim}-wide vectors")
        return np.ascontiguousarray(q)

    def _named_embedder(self, name: str):
        """The embedder plugin `name`, made once (F-243b): the registry's instance (`plugins.get`), kept on this index too, so
        a phrase query after the first loads no model (a plugin the registry refused to hold would otherwise be made again)."""
        held = self.__dict__.setdefault("_embedders", {})
        e = held.get(name)
        if e is None:
            from . import plugins
            e = held[name] = plugins.check_embedder(plugins.get("embedder", name))
        return e

    @_locked
    def search(self, *, like: "int | tuple[str, int] | list | None" = None, phrase: str | None = None,
               vector: Sequence[float] | np.ndarray | None = None, where: "str | pc.Expression | np.ndarray | None" = None,
               k: int = 10, unit: str = "episode", embedder: "str | Embedder | None" = None, exclude_examples: bool = True,
               device: str = "auto", keep: np.ndarray | None = None) -> pa.Table:
        """The top k, best first, as a pyarrow Table: dataset, episode, task, robot, score, row (+ t for unit="moment").

        >>> idx = ds.embed("meancolor", episodes=range(8))
        >>> idx.search(like=("lerobot/svla_so100_pickplace", 3), k=3).column("episode").to_pylist()   # 3 itself left out
        [1, 5, 2]
        >>> q = idx.table.column("vector")[0].values.to_numpy()
        >>> idx.search(vector=q, where="episode > 0 AND t < 5", unit="moment", k=2).select(["episode", "t"]).to_pylist()
        [{'episode': ..., 't': ...}, {'episode': ..., 't': ...}]

        Exactly one of `like` (a (dataset, episode) pair, or a list of them; a bare episode when the index holds one dataset),
        `phrase` (embedded by `embedder`, default the plugin the index records; another model is EmbedderMismatch) or
        `vector`. `where`: SQL over the moments' columns (dataset, robot, episode, t, task, seconds), run by the engine; or a
        pyarrow Expression or boolean mask (one a moment, or one an episode). `unit`: "episode" (by vector: each episode's best
        kept moment; by example: each episode's mean vector) or "moment". `device`: "auto", "cpu" or "cuda"."""
        h = self._live()
        if sum(x is not None for x in (like, phrase, vector)) != 1:
            raise ArgError("search takes exactly one of like=, phrase= and vector=")
        if unit not in UNITS:
            raise ArgError(f"unit `{unit}`: \"episode\" or \"moment\"")
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= int(k) <= _lib.MAX_K:
            raise ArgError(f"k {k}: 1 .. {_lib.MAX_K}")
        dev = _lib._DEVICES.get(str(device).split(":")[0].lower())
        if dev is None:
            raise ArgError(f"device `{device}`: \"auto\", \"cpu\" or \"cuda\"")
        q = SearchQuery(size=C.sizeof(SearchQuery), k=int(k), unit=UNITS[unit], exclude_examples=1 if exclude_examples else 0,
                        device=dev)
        hold = []
        if like is not None:
            pairs = self._examples(like)
            names = (C.c_char_p * len(pairs))(*[d.encode() for d, _ in pairs])
            eps = np.array([e for _, e in pairs], np.int64)
            hold += [names, eps]
            q.kind, q.n_like, q.like_datasets, q.like_episodes = QUERY_LIKE, len(pairs), C.cast(names, C.c_void_p), _lib._addr(eps)
        else:
            v = self._vector(phrase, vector, embedder)
            hold.append(v)
            q.kind, q.vector, q.dim = QUERY_VECTOR, _lib._addr(v), v.size
        mask = None if keep is None else np.asarray(keep, bool)
        if where is not None and not isinstance(where, str):
            m = self._mask(where)
            mask = m if mask is None else (mask & m)
        elif isinstance(where, str):
            q.where = where.encode()
        if mask is not None:
            if mask.size != len(self):
                raise ArgError(f"keep= is {mask.size} booleans, one a moment ({len(self)})")
            bits = _lib.bitmap(mask)
            hold.append(bits)
            q.keep, q.keep_bytes = (_lib._addr(bits), bits.size) if bits.size else (None, 0)
            if not mask.any():
                return self._empty(unit)
        out = C.c_void_p()
        _lib._check(_L().omx_index_search(h, C.byref(q), C.byref(out)))
        with _lib.Result(out) as r:
            return _plain(r.to_arrow())

    def _empty(self, unit: str) -> pa.Table:
        cols = {"dataset": pa.array([], pa.string()), "episode": pa.array([], pa.int64()), "task": pa.array([], pa.string()),
                "robot": pa.array([], pa.string()), "score": pa.array([], pa.float64()), "row": pa.array([], pa.int64())}
        if unit == "moment":
            cols["t"] = pa.array([], pa.float64())
        return pa.table(cols)

    def _examples(self, like) -> list[tuple[str, int]]:
        items = like if isinstance(like, list) else [like]
        out = []
        for x in items:
            if isinstance(x, tuple):
                d, e = x
                out.append((str(d), int(e)))
            else:
                held = self._datasets()
                if len(held) != 1:
                    raise ArgError(f"like={x!r}: the index holds {len(held)} datasets; name one: like=(dataset, episode)")
                out.append((held[0], int(x)))
        if not out:
            raise ArgError("like= names no episode")
        return out

    def _datasets(self) -> list[str]:
        t, _ = self._moments()
        return sorted(set(pc.unique(t.column("dataset")).to_pylist()))


def load_index(path: str | os.PathLike) -> Index:
    """A saved moments index (`MomentIndex.open`): the reference's pool format, the embedder it records checked on phrase
    queries.

    >>> path = ds.embed("meancolor", episodes=range(8)).save("pool.parquet")
    >>> idx = robot.load_index(path)
    >>> len(idx), idx.embedder["plugin"]
    (103, 'meancolor')
    """
    return Index.open(path)
