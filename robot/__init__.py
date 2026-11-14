"""omxcore.robot: robot-learning data in the engine. One entry point, `robot.open`; every verb runs in the engine's C library.

Quick start (run by tests/test_robot_facade.py from a fresh interpreter):

```python
import omxcore.robot as robot

ds = robot.open("lerobot/svla_so100_pickplace")    # a folder, or a Hugging Face repo id (cached, else fetched once)
print(ds)                                          # <Dataset lerobot/svla_so100_pickplace: so100, 30 fps, 50 episodes, ...>
print(ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task"))   # a pyarrow Table
px = ds.decode(3, [0.0, 0.5, 1.0, 1.5])            # Frames (4, 3, 480, 640) uint8, on the GPU when there is one
print(px.shape, px.device)                         # torch.from_dlpack(px), cupy.from_dlpack(px): zero copy
host = px.numpy()                                  # a NumPy copy on the host
print(ds.export("out/picked", episodes=[3, 7]))    # a LeRobot v3 dataset that `lerobot` trains on
```

The verbs (docs/design/robot-api.md 1.2):
- `robot.open(source, *, reader="auto", revision=None, download=True, device="auto", gpu_budget=None) -> Dataset`
- `Dataset`: `episodes` / `frames` / `tasks` / `table(name)` (pyarrow, zero copy), `sql(query, *vectors)`, `describe()`,
  `episode(e)`, `decode(episodes, times=None, *, camera, device, decoder) -> Frames`, `use_index(path | index)` / `index` +
  `search(*, like | phrase | vector, where, k, unit) -> pyarrow.Table`, `export(out, *, episodes | ranges) -> Path`, `close()`.
- `load_index(path) -> MomentIndex` (F-237: the native moments index, `omx_index`): `search(...)`, `add(ds, episodes, t,
  vectors)`, `save(path)`, `table`, `embedder`; `MomentIndex(dim= | embedder=)` makes an empty one. (`robot.Index` stays the
  deprecated torch reference for one release, the oracle the native one is tested against.)
- `Frames`: uint8 (n, 3, H, W) on the host or the GPU; `__dlpack__`, `__cuda_array_interface__`, `numpy()`, `torch()`, `to()`.
- `VectorIndex`, `Video`: the engine's primitives (docs/c-api.md). `plugins`: the plugin registry (embedders, readers,
  decoders; F-238): `plugins.list()`, `plugins.get(kind, name)`, `plugins.register(obj)`, `plugins.load_library(path)`.
- errors (`omxcore.robot.errors`): `OmxError` and one subclass per C status (`ArgError`, `FileError`, `BudgetError`,
  `NoGPUError`, `EmbedderMismatch`, ...), each also the builtin it was before (ValueError, FileNotFoundError, ...).

Deprecated, kept for one release with their old behaviour and return types (each warns `DeprecationWarning`): `open_lerobot`
(the reference Dataset), `describe(ds)`, `frames(ds, ...)` / `frames_at(ds, ...)` (torch tensors), `Index` (the torch
reference index), `moments_table`, `embed`, `export(ds, episodes, out)`. They run the reference (`robot/_ref/`) on a reference
dataset; given a `robot.open` Dataset they call its native verb. `omxcore.robot.native` is `omxcore.robot._lib`.

The package never imports torch, torchcodec or DuckDB (a test blocks them). CLI: `python -m omxcore.robot --help`.
"""
from __future__ import annotations

import warnings

from .dataset import Dataset, open
from .index import Index as MomentIndex, load_index
from .pixels import Frames
from .errors import (OmxError, ArgError, ClosedError, StateError, NoIndexError, NoGPUError, FileError, FormatError,
                     UnsupportedError, VersionError, InternalError, BudgetError, EmbedderMismatch, PluginError)


def _deprecated(old: str, new: str):
    warnings.warn(f"omxcore.robot.{old} is deprecated and goes in the next release: use {new}", DeprecationWarning,
                  stacklevel=3)


def open_lerobot(path_or_repo, videos: bool = True, revision: str | None = None):
    """Deprecated: `robot.open(path_or_repo)`. The reference reader (pyarrow), returning the reference Dataset as before."""
    _deprecated("open_lerobot", "robot.open(path_or_repo)")
    from ._ref.dataset import open_lerobot as ref
    return ref(path_or_repo, videos=videos, revision=revision)


def describe(ds) -> dict:
    """Deprecated: `ds.describe()`."""
    _deprecated("describe", "ds.describe()")
    if isinstance(ds, Dataset):
        return ds.describe()
    from ._ref.dataset import describe as ref
    return ref(ds)


def frames(ds, episode: int, times, camera: str | None = None, device: str = "cuda"):
    """Deprecated: `ds.decode(episode, times).torch()`. A torch tensor uint8 (n, 3, H, W), as before."""
    _deprecated("frames", "ds.decode(episode, times) (Frames; .torch() for a tensor)")
    if isinstance(ds, Dataset):
        return ds.decode(episode, times, camera=camera, device=device).torch()
    from ._ref.decode import frames as ref
    return ref(ds, episode, times, camera=camera, device=device)


def frames_at(ds, rows, camera: str | None = None, device: str = "cuda"):
    """Deprecated: `ds.decode(rows).torch()`. A torch tensor uint8 (n, 3, H, W), as before."""
    _deprecated("frames_at", "ds.decode(rows) (Frames; .torch() for a tensor)")
    if isinstance(ds, Dataset):
        return ds.decode(list(rows), camera=camera, device=device).torch()
    from ._ref.decode import frames_at as ref
    return ref(ds, rows, camera=camera, device=device)


def export(ds, episodes, out, repo_id: str | None = None):
    """Deprecated: `ds.export(out, episodes=episodes)`. Returns the output folder (a Path), as before."""
    _deprecated("export", "ds.export(out, episodes=...)")
    if isinstance(ds, Dataset):
        return ds.export(out, episodes=episodes)
    from ._ref.exporter import export as ref
    return ref(ds, episodes, out, repo_id=repo_id)


def embed(ds, episodes=None, fps: float = 1.0, camera=None, model=None, log=print):
    """Deprecated: the embed pipeline moves into the engine (F-239). The default plugin's moments table and stats, as before."""
    _deprecated("embed", "the embedder plugin's embed_dataset (ds.embed in F-239)")
    from .plugins import embed as ref
    return ref(ds, episodes, fps=fps, camera=camera, model=model, log=log)


_DEPRECATED_ATTRS = {"Index": ("._ref.search", "Index", "robot.load_index / ds.use_index + ds.search (the native Index: F-237)"),
                     "moments_table": ("._ref.search", "moments_table", "the native Index (F-237)")}
_LAZY = {"VectorIndex": "._lib", "Video": "._lib", "load_embedder": ".plugins"}


def __getattr__(name):
    """Primitives load on first use; the deprecated reference classes warn (and import torch only then)."""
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


__all__ = ["open", "Dataset", "Frames", "MomentIndex", "load_index", "VectorIndex", "Video", "load_embedder",
           "plugins",                                                                      # F-238
           "OmxError", "ArgError", "ClosedError", "StateError", "NoIndexError", "NoGPUError", "FileError", "FormatError",
           "UnsupportedError", "VersionError", "InternalError", "BudgetError", "EmbedderMismatch", "PluginError",
           # deprecated (one release)
           "open_lerobot", "describe", "frames", "frames_at", "export", "embed", "Index", "moments_table"]
