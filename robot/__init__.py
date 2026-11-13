"""omxcore.robot: robot-learning data in the engine (docs/goals/robotics/GOAL.md, ADR 0001).

Verbs, for people and agents:
- `open_lerobot(path_or_repo)` / `describe(ds)`: a LeRobot v3 dataset where it sits, as Arrow tables.
- `frames(ds, episode, times)`: pixels decoded on the GPU (NVDEC) only when asked.
- `embed(ds)` -> moments; `Index(moments).search(query, k, where)`: by example (one clip or a few) or by phrase.
- `export(ds, episodes, out)`: a LeRobot v3 dataset `lerobot` trains on.
CLI: `python -m omxcore.robot --help`.
Heavy modules (torch, the model) load on first use, so `describe` stays light.
"""
from .dataset import Dataset, open_lerobot


def describe(ds) -> dict:
    ep = ds.episodes
    tasks = {}
    for t in ep["task"].to_pylist():
        tasks[t] = tasks.get(t, 0) + 1
    return {"repo": ds.repo, "robot": ds.robot, "fps": ds.fps, "episodes": ep.num_rows,
            "frames": int(ds.info.get("total_frames", 0)), "hours": round(sum(ep["seconds"].to_pylist()) / 3600, 3),
            "cameras": ds.cameras, "tasks": tasks, "license": ds.info.get("license")}


_VERBS = {"frames": ".decode", "frames_at": ".decode", "embed": ".embedding", "Index": ".search",
          "moments_table": ".search", "export": ".exporter"}


def __getattr__(name):
    """Load a verb's module on first use (torch and the model stay unloaded for `describe`)."""
    if name not in _VERBS:
        raise AttributeError(name)
    import importlib
    return getattr(importlib.import_module(_VERBS[name], __name__), name)


__all__ = ["Dataset", "open_lerobot", "describe", "frames", "frames_at", "embed", "Index", "moments_table", "export"]
