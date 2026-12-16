"""omxcore.robot: robot-learning data in the engine. One entry point, `robot.open`; every verb runs in the engine's C library.

Quick start (`pixi run python` or `pixi run -e robotics python`; tests/test_robot_facade.py runs it from a fresh interpreter in
both environments):

```python
import omxcore.robot as robot

ds = robot.open("lerobot/svla_so100_pickplace")    # a folder, or a Hugging Face repo id (cached, else fetched once)
print(ds)                                          # <Dataset lerobot/svla_so100_pickplace: so100, 30 fps, 50 episodes, ...>
print(ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task"))   # a pyarrow Table (TEXT as plain strings)
px = ds.decode(3, [0.0, 0.5, 1.0, 1.5])            # Frames (4, 3, 480, 640) uint8, on the GPU when there is one
print(px.shape, px.device)                         # torch.from_dlpack(px), cupy.from_dlpack(px): zero copy
clip = ds.decode(3, fps=5).numpy()                 # all of episode 3 at 5 fps as NumPy (ds.decode(3): every frame)
print(clip.shape)                                  # (n, 3, 480, 640)
print(ds.export("out/picked", episodes=[3, 7]))    # a LeRobot v3 dataset that `lerobot` trains on
```

The same flow with embed and search, in Python, C and `mx robot`: examples/robot/ (`pixi run robot-quickstart-py|c|sh`). Every name
below has type hints and a docstring with a `>>>` example (tests/test_robot_examples.py runs them); the package ships `py.typed`.

The verbs (docs/design/robot-api.md 1.2):
- `robot.open(source, *, reader="auto", revision=None, download=True, device="auto", gpu_budget=None) -> Dataset`
- `Dataset`: `episodes` / `frames` / `tasks` / `table(name)` (pyarrow, zero copy), `sql(query, *vectors)`, `describe()`,
  `episode(e)`, `episode_frames(e)`, `video_path(e, camera)`, `decode(episodes, times=None, *, fps, camera, device, decoder) -> Frames` (no times: the whole episode), `use_index(path | index)` / `index` +
  `search(*, like | phrase | vector, where, k, unit) -> pyarrow.Table`, `export(out, *, episodes | ranges) -> Path`, `close()`.
- `embed(datasets, embedder, *, fps, camera, episodes, per_task, batch, device) -> MomentIndex` (F-239): the engine's
  embed pipeline over one or several datasets (also `ds.embed(embedder, ...)`); the model stays in the plugin.
- `load_index(path) -> MomentIndex` (F-237: the native moments index, `omx_index`): `search(...)`, `add(ds, episodes, t,
  vectors)`, `save(path)`, `table`, `embedder`; `MomentIndex(dim= | embedder=)` makes an empty one. (`robot.Index`, deprecated: the
  old signature over it.)
- `Frames`: uint8 (n, 3, H, W) on the host or the GPU; `__dlpack__`, `__cuda_array_interface__`, `numpy()`, `torch()`, `to()`.
- `VectorIndex`, `Video`: the engine's primitives (docs/c-api.md). `plugins`: the plugin registry (embedders, readers,
  decoders; F-238): `plugins.list()`, `plugins.get(kind, name)`, `plugins.register(obj)`, `plugins.load_library(path)`.
- errors (`omxcore.robot.errors`, every class also here: `robot.ArgError`): `OmxError` and one subclass per C status
  (`ArgError`, `FileError`, `BudgetError`, `NoGPUError`, `EmbedderMismatch`, `PluginError` / `PluginNotFoundError`, ...), each
  also the builtin it was before (ValueError, FileNotFoundError, ...). Messages name a dataset by its repo id (`org/name`).

Deprecated, kept for one release with their old signatures and return types (each warns `DeprecationWarning`), each over
the native verb since F-243 (robot/_compat.py; proven equal to the reference by its ticket's test): `open_lerobot` (= `robot.open`),
`describe(ds)`, `frames(ds, ...)` / `frames_at(ds, ...)` (torch tensors, through `Frames.torch()`), `Index` (`Index.load(path)`,
`.search(query, k, where, unit)` -> a list of dicts, over `MomentIndex`), `moments_table`, `embed(ds, episodes, ...)` (the F-230
form), `export(ds, episodes, out)`; the modules `omxcore.robot.search`, `.decode`, `.exporter` and `.native` (= `._lib`) warn on
import. The torch reference they replaced is the tests' oracle (tests/reference/robot_ref/), not part of the package.

The package never imports torchcodec or DuckDB, and imports torch only inside `Frames.torch()` (a test checks). CLI: `python -m omxcore.robot --help`.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from .dataset import Dataset, open
from .index import Index as MomentIndex, load_index
from .loader import Batch, BatchTensor, Loader
from .pixels import Frames
from .errors import (OmxError, ArgError, ClosedError, StateError, NoIndexError, NoGPUError, FileError, FormatError,
                     UnsupportedError, VersionError, InternalError, BudgetError, EmbedderMismatch, PluginError,
                     PluginNotFoundError, PluginContractError)

if TYPE_CHECKING:                                    # (torch is named in annotations as a string only: never imported)
    import numpy as np
    import pyarrow as pa
    from .dataset import Episodes
    from .plugins import Embedder, NativePlugin


def _deprecated(old: str, new: str):
    warnings.warn(f"omxcore.robot.{old} is deprecated and goes in the next release: use {new}", DeprecationWarning,
                  stacklevel=3)


def open_lerobot(path_or_repo: str | os.PathLike, videos: bool = True, revision: str | None = None) -> Dataset:
    """Deprecated: `robot.open(path_or_repo)`. The facade Dataset with the reference Dataset's other names kept (F-243b,
    robot/_compat.py `LegacyDataset`): `tasks` as a dict, `task_of(e)`, `data_files()`, `video_path(camera, chunk, file)`.
    `videos` is accepted and unused (the engine reads video only when a verb decodes it).

    >>> old = robot.open_lerobot("lerobot/svla_so100_pickplace")      # warns DeprecationWarning
    >>> old.tasks, old.task_of(3)
    ({0: 'Pick up the cube and place it in the box.'}, 'Pick up the cube and place it in the box.')
    """
    _deprecated("open_lerobot", "robot.open(path_or_repo)")
    from ._compat import open_lerobot as f
    return f(path_or_repo, revision=revision)


def describe(ds: Dataset) -> dict:
    """Deprecated: `ds.describe()`.

    >>> robot.describe(ds) == ds.describe()                          # warns DeprecationWarning
    True
    """
    _deprecated("describe", "ds.describe()")
    from ._compat import _dataset
    return _dataset(ds).describe()


def frames(ds: Dataset, episode: int, times: Sequence[float], camera: str | None = None,
           device: str = "cuda") -> "torch.Tensor":
    """Deprecated: `ds.decode(episode, times).torch()`. A torch tensor uint8 (n, 3, H, W), as before.

    >>> import torch
    >>> t = robot.frames(ds, 3, [0.0, 0.5])                          # warns DeprecationWarning
    >>> tuple(t.shape), t.dtype, torch.equal(t.cpu(), torch.from_numpy(ds.decode(3, [0.0, 0.5]).numpy()))
    ((2, 3, 480, 640), torch.uint8, True)
    """
    _deprecated("frames", "ds.decode(episode, times) (Frames; .torch() for a tensor)")
    from ._compat import frames as f
    return f(ds, episode, times, camera=camera, device=device)


def frames_at(ds: Dataset, rows: Sequence[tuple[int, float]], camera: str | None = None,
              device: str = "cuda") -> "torch.Tensor":
    """Deprecated: `ds.decode(rows).torch()`. A torch tensor uint8 (n, 3, H, W), as before.

    >>> import torch
    >>> tuple(robot.frames_at(ds, [(3, 0.0), (7, 2.0)]).shape)        # warns DeprecationWarning
    (2, 3, 480, 640)
    """
    _deprecated("frames_at", "ds.decode(rows) (Frames; .torch() for a tensor)")
    from ._compat import frames_at as f
    return f(ds, rows, camera=camera, device=device)


def export(ds: Dataset, episodes: Sequence[int], out: str | os.PathLike, repo_id: str | None = None) -> Path:
    """Deprecated: `ds.export(out, episodes=episodes)`. Returns the output folder (a Path), as before.

    >>> robot.export(ds, [3, 7], "picked")                           # warns DeprecationWarning
    PosixPath('picked')
    """
    _deprecated("export", "ds.export(out, episodes=...)")
    from ._compat import export as f
    return f(ds, episodes, out, repo_id=repo_id)


def embed(datasets: "Dataset | str | os.PathLike | Sequence[Dataset | str | os.PathLike]",
          embedder: "str | Embedder | NativePlugin | None" = None, *, fps: float = 1.0, camera: str | None = None,
          episodes: "Episodes | dict | None" = None, per_task: int = 0, batch: int = 256, device: str | None = None,
          into: "MomentIndex | None" = None, **old: Any) -> "MomentIndex":
    """One moments index over one or several datasets, embedded in the engine (F-239: `omx_dataset_embed`, docs/design/robot-api.md
    1.2): each dataset's moments every `1 / fps` seconds, decoded on the GPU, handed to the embedder plugin, kept with the
    embedder recorded. Returns a `MomentIndex` (`index.stats[repo]`: frames, decode_s, embed_s, wall_s per dataset). A dataset
    named twice is an ArgError (before any work).

    >>> idx = robot.embed(["lerobot/svla_so100_pickplace"], "meancolor", episodes=range(8))
    >>> idx, sorted(idx.stats)
    (<Index 103 moments, 8 episodes, 48-d, omxcore/meancolor-grid4@1>, ['lerobot/svla_so100_pickplace'])
    >>> idx.search(like=("lerobot/svla_so100_pickplace", 3), k=3).column("episode").to_pylist()
    [1, 5, 2]

    Several datasets make one index: `robot.embed(["lerobot/svla_so100_pickplace", "lerobot/svla_so100_stacking"],
    "meancolor")`.

    `datasets`: a `robot.open` Dataset, a source (`robot.open` opens it), or a list of either. `embedder`: a plugin name or
    object. `episodes`: a list for every dataset, or a dict {repo: list}; `per_task`, `batch`, `device`, `camera` as `ds.embed`.

    Deprecated (one release): the F-230 form `embed(ds, episodes=None, fps=1.0, camera=None, model=None, log=print)`, with a
    reference dataset or no embedder: the default plugin's (moments table, stats), as before.
    """
    if _old_embed_call(datasets, embedder, old):
        _deprecated("embed(ds, episodes, ...)", "robot.embed(datasets, embedder) / ds.embed(embedder) (the engine's pipeline)")
        from .plugins import embed as ref
        eps = embedder if embedder is not None else episodes
        return ref(datasets, eps, fps=fps, camera=camera, model=old.get("model"), log=old.get("log", print))
    if old:
        raise TypeError(f"embed() got unexpected keyword arguments {sorted(old)}")
    from .errors import ArgError
    items = datasets if isinstance(datasets, (list, tuple)) else [datasets]
    if not items:
        raise ArgError("embed: no datasets")
    idx = into
    opened, seen = [], set()
    for item in items:                                                     # every dataset opened (and named) before any work
        if isinstance(item, Dataset):
            ds = item
        elif hasattr(item, "root") and hasattr(item, "episodes"):          # a reference Dataset: the same folder, natively
            ds = open(item.root)
            ds.repo = getattr(item, "repo", None) or ds.repo
        else:
            ds = open(item)
        if ds.repo in seen:                                                # idx.stats[repo] (and mx's per_dataset) would collide
            raise ArgError(f"embed: dataset `{ds.repo}` is named twice (its moments would be added twice)",
                           hint="name each dataset once (episodes={repo: [...]} picks episodes per dataset)")
        seen.add(ds.repo)
        opened.append(ds)
    for ds in opened:
        eps = episodes.get(ds.repo) if isinstance(episodes, dict) else episodes
        if isinstance(episodes, dict) and eps is None:
            continue
        idx = ds.embed(embedder, fps=fps, camera=camera, episodes=eps, per_task=per_task, batch=batch, device=device, into=idx)
    if idx is None:
        raise ArgError(f"embed: episodes names none of the datasets ({sorted(episodes)})")
    return idx


def _old_embed_call(datasets, embedder, old) -> bool:
    """The F-230 call: `embed(ds, episodes, ...)` with a reference dataset, an episode list second, or model= / log=."""
    if "model" in old or "log" in old or embedder is None:
        return True
    return not isinstance(embedder, str) and not hasattr(embedder, "embed_frames")    # a list of episodes in the second place


def sql(query: str, *vectors: Sequence[float] | np.ndarray,
        tables: dict[str, Any] | None = None, dictionary: bool = False,
        device: str | None = None) -> "pa.Table":
    """Run SQL in the engine over named Arrow tables (`tables={"t": arrow_table}`) and/or Parquet / CSV / TSV files named in
    `FROM` / `JOIN` (`omx_sql` / `omx_sql_device`, F-245 / F-249), returning a pyarrow Table. Each `?` binds the next of
    `vectors` (float32 array-likes); `device` (`"auto"`, `"cpu"`, `"gpu"` / `"cuda"`) selects CPU or GPU execution for
    GPU-capable operators such as `ASOF JOIN`.

    >>> import pyarrow as pa
    >>> t = pa.table({"ep": [0, 0, 1], "v": [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]},
    ...              schema=pa.schema([("ep", pa.int64()), ("v", pa.list_(pa.float32(), 2))]))
    >>> robot.sql("SELECT ep, v[1] AS x FROM t WHERE ep = 0", tables={"t": t}).to_pylist()
    [{'ep': 0, 'x': 1.0}, {'ep': 0, 'x': 0.0}]
    """
    from . import _lib
    from .dataset import _plain_text
    out = _lib.sql(query, tables=tables, params=list(vectors) if vectors else None, device=device)
    return out if dictionary else _plain_text(out)


def windows(source: Any, deltas: "Sequence[float] | np.ndarray", *, anchors: Any | None = None,
            by: str | Sequence[str] | None = None, time: str = "timestamp",
            columns: Sequence[str] | None = None, tolerance: float | None = None,
            direction: str = "backward", dictionary: bool = False,
            device: str | None = None) -> "pa.Table":
    """Gather observation / action horizon windows across `deltas` (offsets in seconds, e.g. `[-0.2, -0.1, 0.0]`) from an Arrow
    table `source` (with `FLOAT` seconds or `TIMESTAMP[ns]` in `time`) via parallel binary search (`omx_asof_windows`, F-249),
    clamping each target `t + delta` into its partition's `[ep_min, ep_max]` span as LeRobot's `delta_timestamps` does.

    >>> import pyarrow as pa
    >>> src = pa.table({"ep": [0, 0], "timestamp": [0.0, 0.1], "x": [10.0, 20.0]})
    >>> w = robot.windows(src, [-0.1, 0.0], by="ep", columns=["x"])
    >>> w.column("x").to_pylist(), w.column("is_pad").to_pylist()
    ([10.0, 10.0, 10.0, 20.0], [True, False, False, False])
    """
    from . import _lib
    from .dataset import _plain_text
    out = _lib.windows(source, deltas, anchors=anchors, by=by, time=time, columns=columns,
                       tolerance=tolerance, direction=direction, device=device)
    return out if dictionary else _plain_text(out)


def read_mcap(path: str | os.PathLike, topic: str, *, start_ns: int | None = None, end_ns: int | None = None,
              dictionary: bool = False) -> "pa.Table":
    """Read one ROS 2 topic `topic` directly from a `.mcap` bag (`omx_mcap_topic_table`, F-250) into a typed `pyarrow.Table`
    (`TIMESTAMP[ns]` `log_time` / `publish_time` / `header_stamp` plus `VECTOR` / `INT` / `TEXT` message columns), pruning
    chunks and `MessageIndex` ranges outside `[start_ns, end_ns)` in place without decompressing skipped chunks.

    >>> import pathlib, struct, tempfile
    >>> s = lambda x: struct.pack("<I", len(x)) + x
    >>> rec = lambda op, b: bytes([op]) + struct.pack("<Q", len(b)) + b
    >>> bag = (b"\\x89MCAP0\\r\\n" + rec(1, s(b"") + s(b""))
    ...        + rec(3, struct.pack("<H", 1) + s(b"geometry_msgs/Twist") + s(b"json") + s(b""))
    ...        + rec(4, struct.pack("<HH", 1, 1) + s(b"/cmd_vel") + s(b"json") + struct.pack("<I", 0))
    ...        + rec(5, struct.pack("<HIQQ", 1, 0, 1000, 1000) + b'{"linear":{"x":1.5,"y":0,"z":0}}')
    ...        + rec(2, b"\\x00" * 20) + b"\\x89MCAP0\\r\\n")
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     p = pathlib.Path(tmp) / "demo.mcap"
    ...     _ = p.write_bytes(bag)
    ...     robot.read_mcap(p, "/cmd_vel").column("linear").to_pylist()
    [[1.5, 0.0, 0.0]]
    """
    from . import _lib
    from .dataset import _plain_text
    out = _lib.read_mcap_topic(path, topic, start_ns=start_ns, end_ns=end_ns)
    return out if dictionary else _plain_text(out)


_DEPRECATED_ATTRS = {"Index": ("._compat", "Index", "robot.load_index / ds.use_index + ds.search (the native Index: F-237)"),
                     "moments_table": ("._compat", "moments_table", "the native Index (F-237)")}
_LAZY = {"VectorIndex": "._lib", "Video": "._lib", "load_embedder": ".plugins"}


def __getattr__(name):
    """Primitives load on first use; the deprecated names warn (`Index`, `moments_table`: robot/_compat.py over the native index)."""
    import importlib
    if name in _DEPRECATED_ATTRS:
        mod, attr, new = _DEPRECATED_ATTRS[name]
        _deprecated(name, new)
        return getattr(importlib.import_module(mod, __name__), attr)
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    if name == "plugins":                                  # F-238: robot.plugins.list() / get(kind, name) / register(obj)
        return importlib.import_module(".plugins", __name__)
    raise AttributeError(f"module 'omxcore.robot' has no attribute '{name}'")


def __dir__():
    """The loaded names and the lazy ones (`plugins`, `VectorIndex`, ...): what tab completion and `dir(robot)` show."""
    return sorted(set(globals()) | set(__all__))


__all__ = ["open", "Dataset", "Frames", "MomentIndex", "load_index", "VectorIndex", "Video", "load_embedder",
           "plugins",                                                                      # F-238
           "embed",                                                                        # F-239
           "sql",                                                                          # F-245
           "windows",                                                                      # F-249
           "read_mcap",                                                                    # F-250
           "Loader", "Batch", "BatchTensor",                                               # F-251
           "OmxError", "ArgError", "ClosedError", "StateError", "NoIndexError", "NoGPUError", "FileError", "FormatError",
           "UnsupportedError", "VersionError", "InternalError", "BudgetError", "EmbedderMismatch", "PluginError",
           "PluginNotFoundError", "PluginContractError",                                   # F-236c
           # deprecated (one release)
           "open_lerobot", "describe", "frames", "frames_at", "export", "Index", "moments_table"]
