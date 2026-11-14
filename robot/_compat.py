"""The deprecated F-230 names, over the native facade (F-243; docs/design/robot-api.md 1.1, D-W243-*).

Each keeps its old signature and return type for one release and runs the native verb underneath: `frames` / `frames_at`
(a torch tensor, through `Frames.torch()`), `export(ds, episodes, out)` (the output Path), and `Index` (the old moments index:
`Index(table)` / `Index.load(path)`, `.search(query, k, where, unit)` as a list of dicts) over the native `MomentIndex`. Each
was proven equal to the reference by its ticket's test (F-227 frames, F-229 export, F-237 search; the oracle is
tests/reference/robot_ref/). `moments_table`, `embedder_info`, `recorded_embedder` and `sample_times` have no native verb:
they only build or read a pyarrow table / a list, so they stay as the narrowest shims (no ranking, no file reading).

The package's deprecation warnings come from `omxcore.robot` (the names) and from the alias modules `omxcore.robot.search`,
`.decode`, `.exporter` (on import); nothing here warns, so the package's own callers stay quiet. No torch import here
(`Frames.torch()` imports it when a caller asks for a tensor).
"""
from __future__ import annotations

import atexit
import json
import tempfile
import threading
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .dataset import Dataset
from .errors import EmbedderMismatch, FormatError  # noqa: F401  (the old search module exported both)

if TYPE_CHECKING:
    from .index import Index as MomentIndex

DIM = 768
EMBEDDER_KEY = b"omxcore.embedder"


_OPENED: dict = {}                 # folder key -> the native Dataset opened for an old reference dataset (F-243b: one per root)
_OPENED_LOCK = threading.Lock()
_ATEXIT = False


def _dataset(ds):
    """A `robot.open` Dataset for `ds`: itself, or the same folder opened natively (an object with `.root`, e.g. an old
    reference Dataset a caller still holds). The folder is opened once per root and kept (closed at exit), so a loop of
    `frames(ref_ds, ...)` does not reopen it. A folder counts as replaced when its meta/info.json changes identity (device,
    inode, mtime, size); files under data/ or videos/ replaced with info.json untouched, or info.json rewritten with the same
    bytes within one mtime tick, keep the cached handle (a deprecated shim: robot.open reads the folder afresh). A replaced
    folder's old handle is dropped from the cache and freed when its last caller lets go of it."""
    from .dataset import Dataset, open
    if isinstance(ds, Dataset):
        return ds
    root = getattr(ds, "root", None)
    if root is None:
        raise TypeError(f"expected a robot.open Dataset, not {type(ds).__name__}")
    key = _folder_key(root)               # the path and meta/info.json's identity: a replaced folder is opened afresh
    with _OPENED_LOCK:
        d = _OPENED.get(key)
        if d is None or d.closed:
            for old in [k for k in _OPENED if k[0] == key[0] and k != key]:
                del _OPENED[old]          # a replaced folder's entry: dropped, not closed (another thread may decode with it)
            d = _OPENED[key] = open(root)
            global _ATEXIT
            if not _ATEXIT:
                atexit.register(_close_opened)
                _ATEXIT = True
    return d


def _folder_key(root) -> tuple:
    p = Path(root).resolve()
    try:
        st = (p / "meta" / "info.json").stat()
        return (str(p), st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return (str(p),)


def _close_opened():
    with _OPENED_LOCK:
        for d in _OPENED.values():
            try:
                d.close()
            except Exception:
                pass
        _OPENED.clear()


class LegacyDataset(Dataset):
    """What the deprecated `open_lerobot` returns (F-243b): the facade Dataset (`robot.open`), plus the reference Dataset's
    other names with their old meanings: `tasks` as a dict {task_index: task}, `task_of(e)`, `data_files()` and the old
    `video_path(camera, chunk, file)` form (the facade's `video_path(episode, camera=None)` works too). Each is computed
    from the native tables or is the path arithmetic the reference did; nothing here reads a dataset file."""

    @property
    def tasks(self) -> dict:
        t = self.table("tasks")
        return dict(zip(t.column("task_index").to_pylist(), t.column("task").cast(pa.string()).to_pylist()))

    def task_of(self, e: int) -> str:
        return self.episode(e)["task"]

    def data_files(self) -> list:
        return sorted((self.root / "data").rglob("*.parquet"))

    def video_path(self, *args, e=None, camera=None, chunk: int | None = None, file: int | None = None) -> Path:
        """Both forms (F-243b re-review): the facade's `video_path(e, camera=None)` and the reference's
        `video_path(camera, chunk, file)`, each positional, keyword or mixed; a value given twice is a TypeError."""
        names = ("camera", "chunk", "file") if args and isinstance(args[0], str) else ("e", "camera")
        if len(args) > len(names):
            raise TypeError(f"video_path takes at most {len(names)} positional arguments in this form ({len(args)} given)")
        given = {"e": e, "camera": camera, "chunk": chunk, "file": file}
        for name, v in zip(names, args):
            if given[name] is not None:
                raise TypeError(f"video_path: `{name}` given twice")
            given[name] = v
        e, camera, chunk, file = given["e"], given["camera"], given["chunk"], given["file"]
        if e is None:
            if camera is None or chunk is None or file is None:
                raise TypeError("video_path: pass an episode (video_path(e, camera=None)) or the old form "
                                "video_path(camera, chunk, file) with all three")
            return self.root / self.info["video_path"].format(video_key=camera, chunk_index=int(chunk), file_index=int(file))
        if chunk is not None or file is not None:
            raise TypeError("video_path: chunk= and file= belong to the old form video_path(camera, chunk, file), not an episode")
        return super().video_path(e, camera)


def open_lerobot(path_or_repo, revision: str | None = None) -> LegacyDataset:
    """`robot.open(path_or_repo, revision=revision)` as a LegacyDataset (no warning: `robot.open_lerobot` warns)."""
    from .dataset import open
    d = open(path_or_repo, revision=revision)
    d.__class__ = LegacyDataset                         # the same handle and state; only the old names added
    return d


# ---- decode (F-227: native frames equal torchcodec's within 3/255) -------------------------------------------------------

def frames(ds, episode: int, times, camera: str | None = None, device: str = "cuda"):
    """Frames of one episode at `times` (seconds from its start) as a torch tensor uint8 (n, 3, H, W) on `device`."""
    return _dataset(ds).decode(int(episode), [float(t) for t in times], camera=camera, device=device).torch()


def frames_at(ds, rows, camera: str | None = None, device: str = "cuda"):
    """Frames for (episode, seconds) pairs, in the order given, as a torch tensor uint8 (n, 3, H, W) on `device`."""
    return _dataset(ds).decode([(int(e), float(t)) for e, t in rows], camera=camera, device=device).torch()


def sample_times(seconds: float, fps: float) -> list:
    """Times 0, 1/fps, ... below `seconds` (at least one)."""
    n = max(int(seconds * fps), 1)
    return [i / fps for i in range(n)]


# ---- export (F-229) --------------------------------------------------------------------------------------------------

def export(ds, episodes, out, repo_id: str | None = None) -> Path:
    """`ds.export(out, episodes=episodes)`. `repo_id` is accepted and unused, as before."""
    return Path(_dataset(ds).export(out, episodes=list(episodes)))


# ---- the moments index (F-237) ---------------------------------------------------------------------------------------

def embedder_info(e) -> dict:
    """The three facts of an embedder plugin (or of a dict of them) as a plain dict."""
    if isinstance(e, dict):
        return {"model_id": str(e["model_id"]), "dim": int(e["dim"]), "normalized": bool(e["normalized"])}
    return {"model_id": str(e.model_id), "dim": int(e.dim), "normalized": bool(e.normalized)}


def recorded_embedder(table_or_schema) -> dict | None:
    """The embedder a saved pool records (its Parquet key-value metadata), or None for a pool that records none."""
    schema = getattr(table_or_schema, "schema", table_or_schema)
    raw = (schema.metadata or {}).get(EMBEDDER_KEY)
    return None if raw is None else embedder_info(json.loads(raw))


def moments_table(dataset: Sequence[str], robot: Sequence[str], episodes: Sequence[int], ts: Sequence[float],
                  tasks: Sequence[str], seconds: Sequence[float], vectors: np.ndarray) -> pa.Table:
    """Deprecated (one release; `robot.moments_table`): the moments as a pyarrow table (dataset, robot, episode, t, task,
    seconds, vector: fixed_size_list<float32, dim>), the input of the old `Index(table)`.

    >>> t = robot.moments_table(["a"], ["so100"], [3], [0.0], ["pick"], [9.5], np.ones((1, 4), np.float32))
    >>> t.column_names, t.schema.field("vector").type
    (['dataset', 'robot', 'episode', 't', 'task', 'seconds', 'vector'], FixedSizeListType(fixed_size_list<item: float>[4]))
    """
    v = np.ascontiguousarray(vectors, dtype=np.float32)
    flat = pa.array(v.reshape(-1))
    return pa.table({"dataset": pa.array(dataset, pa.string()), "robot": pa.array(robot, pa.string()),
                     "episode": pa.array(episodes, pa.int64()), "t": pa.array(ts, pa.float64()),
                     "task": pa.array(tasks, pa.string()), "seconds": pa.array(seconds, pa.float64()),
                     "vector": pa.FixedSizeListArray.from_arrays(flat, v.shape[1])})


class Index:
    """The old moments index over the native one (`robot.MomentIndex`): `Index(table)`, `Index.load(path)`, `save`, `len`,
    `table`, `embedder`, `embedder_info`, and `search(query, k, where, unit)` -> a list of dicts (dataset, episode, task,
    robot, score rounded to 4 places, row[, t]), best first. `query`: a phrase, a (dataset, episode) example or a list of
    them, or a vector. `where`: SQL over the moments' columns, or a pyarrow Expression. Ranking runs in the engine.
    `.native` is the `MomentIndex` underneath.

    >>> path = ds.embed("meancolor", episodes=range(8)).save("pool.parquet")
    >>> old = robot.Index.load(path)                                  # warns DeprecationWarning
    >>> [h["episode"] for h in old.search(("lerobot/svla_so100_pickplace", 3), k=3)]
    [1, 5, 2]
    """

    def __init__(self, table: pa.Table | None, device: str = "cuda", embedder: Any = None, *,
                 _native: "MomentIndex | None" = None):
        from .index import Index as MomentIndex
        if _native is None:
            with tempfile.TemporaryDirectory() as d:                  # the moments handed to the engine as its Parquet
                pq.write_table(table, Path(d) / "index.parquet")
                _native = MomentIndex.open(Path(d) / "index.parquet")
        self.native = _native
        self.device = "cpu" if str(device).startswith("cpu") else "auto"
        self.embedder_info = None if _native.embedder is None else embedder_info(_native.embedder)
        self._embedder = None
        self.embedder = embedder

    @classmethod
    def load(cls, path: str | os.PathLike, device: str = "cuda", embedder: Any = None) -> "Index":
        """A saved pool; `embedder` (for phrase queries) must be the one the file records, if it records one.

        >>> path = ds.embed("meancolor", episodes=range(8)).save("pool.parquet")
        >>> len(robot.Index.load(path))
        103
        """
        from .index import load_index
        return cls(None, device, embedder, _native=load_index(path))

    @property
    def embedder(self) -> Any:
        """The embedder plugin set for phrase queries (None until one is set; setting another model is EmbedderMismatch)."""
        return self._embedder

    @embedder.setter
    def embedder(self, e):
        if e is not None:
            self.native.check_embedder(e)                 # EmbedderMismatch for another model or width
            if self.embedder_info is None:
                self.embedder_info = embedder_info(e)
        self._embedder = e

    @property
    def table(self) -> pa.Table:
        """The moments table (the native index's)."""
        return self.native.table

    def __len__(self) -> int:
        return len(self.native)

    def save(self, path: str | os.PathLike) -> None:
        """Parquet, with the embedder (when known) under `omxcore.embedder`.

        >>> old = robot.Index.load(ds.embed("meancolor", episodes=range(8)).save("pool.parquet"))
        >>> old.save("again.parquet"); len(robot.load_index("again.parquet"))
        103
        """
        if self.native.embedder is None and self.embedder_info is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            t = self.table
            meta = dict(t.schema.metadata or {})
            meta[EMBEDDER_KEY] = json.dumps(self.embedder_info).encode()
            pq.write_table(t.replace_schema_metadata(meta), path)
            return
        self.native.save(path)

    def search(self, query: Any, k: int = 10, where: Any = None, unit: str = "episode") -> list:
        """The old search: `query` a phrase, a (dataset, episode) example or a list of them, or a vector; a list of dicts
        (dataset, episode, task, robot, score rounded to 4 places, row[, t]), best first.

        >>> old = robot.Index.load(ds.embed("meancolor", episodes=range(8)).save("pool.parquet"))
        >>> old.search(("lerobot/svla_so100_pickplace", 3), k=1, where="seconds > 10")
        [{'dataset': 'lerobot/svla_so100_pickplace', 'episode': 1, 'task': 'Pick up the cube and place it in the box.', 'robot': 'so100', 'score': 1.0, 'row': 1}]
        """
        if isinstance(query, str):
            kw = {"phrase": query, "embedder": self._embedder}
        elif isinstance(query, tuple) and len(query) == 2 and isinstance(query[0], str):
            kw = {"like": (query[0], int(query[1]))}
        elif isinstance(query, list):
            kw = {"like": [(str(d), int(e)) for d, e in query]}
        else:
            kw = {"vector": query}
        hits = self.native.search(k=k, where=where, unit=unit, device=self.device, **kw).to_pylist()
        for h in hits:
            h["score"] = round(float(h["score"]), 4)
        return hits
