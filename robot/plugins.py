"""Embedder plugins: how an outside model hands vectors to the engine (F-230; ADR 0001: models stay outside).

The contract (docs/c-api.md, "Embedder plugins"; the C side is `omx_embedder_info` + `omx_vec_set_embedder` in
include/omxcore_robot.h). A plugin is any object with

    model_id: str        a stable model name (and revision), recorded with the index
    dim: int             the width of every vector it makes
    normalized: bool     every vector has unit length (the engine then checks each row it is given)
    embed_frames(frames) -> float32 (n, dim)     frames: uint8 (n, 3, H, W), on the GPU or the host
    embed_text(texts)    -> float32 (n, dim)     (optional: a frames-only model may raise NotImplementedError)

and the engine side is always the same: `native.VectorIndex.for_embedder(plugin)`, then `add_rows(plugin.embed_frames(
frames), group_ids)`, `build()`, `search(plugin.embed_text([phrase])[0], ...)`. The engine never imports a model.

Plugins are found by name: an installed package's `omxcore.embedders` entry point (`pip install plugins/embeddinggemma`),
else, in a source checkout, plugins/<name>/ (the package inside it is `omx_<name>`, its `plugin(**kw)` the factory).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .errors import PluginNotFoundError, PluginContractError

GROUP = "omxcore.embedders"
CHECKOUT_PLUGINS = Path(__file__).resolve().parent.parent / "plugins"
DEFAULT = "embeddinggemma"


@runtime_checkable
class Embedder(Protocol):
    model_id: str
    dim: int
    normalized: bool

    def embed_frames(self, frames) -> np.ndarray: ...

    def embed_text(self, texts) -> np.ndarray: ...


def import_plugin(name: str = DEFAULT):
    """The plugin's package (module `omx_<name>`): installed, or from this checkout's plugins/<name>/."""
    mod = f"omx_{name}"
    try:
        return importlib.import_module(mod)
    except ModuleNotFoundError as e:
        if e.name != mod:
            raise
    local = CHECKOUT_PLUGINS / name
    if not (local / mod).is_dir():
        raise PluginNotFoundError(f"no embedder plugin `{name}`: install one that declares the `{GROUP}` entry point "
                                  f"`{name}`, or put the package {mod} in {local}")
    sys.path.insert(0, str(local))
    return importlib.import_module(mod)


def load_embedder(name: str = DEFAULT, **kwargs) -> Embedder:
    """A plugin instance by name: the `omxcore.embedders` entry point when installed, else the checkout's copy."""
    from importlib.metadata import entry_points
    found = [ep for ep in entry_points(group=GROUP) if ep.name == name]
    factory = found[0].load() if found else import_plugin(name).plugin
    return check_embedder(factory(**kwargs))


def check_embedder(e) -> Embedder:
    """Refuse a plugin that does not meet the contract, with the reason."""
    for attr in ("model_id", "dim", "normalized", "embed_frames", "embed_text"):
        if not hasattr(e, attr):
            raise PluginContractError(f"embedder {e!r} has no `{attr}` (see omxcore.robot.plugins)")
    if not isinstance(e.model_id, str) or not e.model_id:
        raise PluginContractError("embedder model_id must be a non-empty string")
    if not isinstance(e.dim, int) or not 1 <= e.dim <= 65536:
        raise PluginContractError(f"embedder dim must be an int 1 .. 65536, not {e.dim!r}")
    if not isinstance(e.normalized, bool):
        raise PluginContractError("embedder normalized must be a bool")
    return e


def embed(ds, episodes=None, fps: float = 1.0, camera=None, model=None, log=print):
    """The robot pipeline through the default plugin (EmbeddingGemma): a moments table and stats. `model`: a loaded
    sentence-transformers model to reuse (as before F-230)."""
    plugin = load_embedder(DEFAULT, model=model) if model is not None else load_embedder(DEFAULT)
    return plugin.embed_dataset(ds, episodes, fps=fps, camera=camera, log=log)
