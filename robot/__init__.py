"""omxcore.robot: robot-learning data in the engine (docs/goals/robotics/GOAL.md, ADR 0001).

Verbs, for people and agents:
- `open_lerobot(path_or_repo)` / `describe(ds)`: a LeRobot v3 dataset where it sits, as Arrow tables.
- `frames(ds, episode, times)`: pixels decoded on the GPU (NVDEC) only when asked.
- `embed(ds)` -> moments; `Index(moments).search(query, k, where)`: by example (one clip or a few) or by phrase.
  The model is a plugin (`plugins.load_embedder`, default EmbeddingGemma in plugins/embeddinggemma/): the engine
  never loads one (ADR 0001).
- `export(ds, episodes, out)`: a LeRobot v3 dataset `lerobot` trains on.
- `native`: the engine's C interface (libomxcore_robot.so, include/omxcore_robot.h) from Python:
  `VectorIndex`, `Video` (docs/c-api.md). `Index` (torch) stays the reference the native answers are tested against.
- errors (F-234, `omxcore.robot.errors`): `OmxError` and one subclass per C status (`ArgError`, `FileError`,
  `BudgetError`, `EmbedderMismatch`, ...), each also the builtin it was before (ValueError, FileNotFoundError ...).
CLI: `python -m omxcore.robot --help` (errors: one line on stderr, or `{"error": {code, message, hint}}` with --json).
Heavy modules (torch, the model) load on first use, so `describe` stays light.
"""
from .dataset import Dataset, open_lerobot
from .errors import (OmxError, ArgError, ClosedError, StateError, NoIndexError, NoGPUError, FileError, FormatError,
                     UnsupportedError, VersionError, InternalError, BudgetError, EmbedderMismatch, PluginError)


def describe(ds) -> dict:
    ep = ds.episodes
    tasks = {}
    for t in ep["task"].to_pylist():
        tasks[t] = tasks.get(t, 0) + 1
    return {"repo": ds.repo, "robot": ds.robot, "fps": ds.fps, "episodes": ep.num_rows,
            "frames": int(ds.info.get("total_frames", 0)), "hours": round(sum(ep["seconds"].to_pylist()) / 3600, 3),
            "cameras": ds.cameras, "tasks": tasks, "license": ds.info.get("license")}


_VERBS = {"frames": ".decode", "frames_at": ".decode", "embed": ".plugins", "load_embedder": ".plugins",
          "Index": ".search", "moments_table": ".search", "export": ".exporter",
          "VectorIndex": ".native", "Video": ".native"}


def __getattr__(name):
    """Load a verb's module on first use (torch and the model stay unloaded for `describe`)."""
    if name not in _VERBS:
        raise AttributeError(name)
    import importlib
    return getattr(importlib.import_module(_VERBS[name], __name__), name)


__all__ = ["Dataset", "open_lerobot", "describe", "frames", "frames_at", "embed", "load_embedder", "Index", "moments_table",
           "export", "VectorIndex", "Video", "OmxError", "ArgError", "ClosedError", "StateError", "NoIndexError", "NoGPUError",
           "FileError", "FormatError", "UnsupportedError", "VersionError", "InternalError", "BudgetError", "EmbedderMismatch", "PluginError"]
