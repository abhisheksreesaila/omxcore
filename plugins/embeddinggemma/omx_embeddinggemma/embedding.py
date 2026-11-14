"""Embed a dataset's moments on the GPU: decode (NVDEC) -> resize -> EmbeddingGemma 2 (70 tokens a frame, D-R06).

`embed(ds, episodes, fps=1)` returns a moments table (`omxcore.robot.search.moments_table`): one row per sampled frame.
The plugin side of the contract (docs/c-api.md, "Embedder plugins"): the engine decodes the frames and keeps the rows;
this module only owns the model. Moved out of `omxcore.robot` by F-230.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from omxcore.robot.decode import frames, sample_times
from omxcore.robot.search import moments_table

SIDE = 256   # longest side before the model (M0: sources are 256-640 px; the model's 70-token budget is ~256 px)


def _resize(x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[-2:]
    s = SIDE / max(h, w)
    if s >= 1:
        return x
    y = F.interpolate(x.float(), size=(round(h * s), round(w * s)), mode="bilinear", antialias=True, align_corners=False)
    return y.round().clamp(0, 255).to(torch.uint8)


def embed(ds, episodes=None, fps: float = 1.0, camera: str | None = None, model=None, log=print):
    from . import gemma
    model = model or gemma.load()
    episodes = list(ds.episodes["episode_index"].to_pylist() if episodes is None else episodes)
    cols = {k: [] for k in ("dataset", "robot", "episode", "t", "task", "seconds")}
    vecs, buf, t_dec, t_emb, t0 = [], [], 0.0, 0.0, time.perf_counter()

    def flush():
        nonlocal t_emb
        if buf:
            torch.cuda.synchronize()
            a = time.perf_counter()
            vecs.append(gemma.embed_images(model, torch.cat(buf)))
            torch.cuda.synchronize()
            t_emb += time.perf_counter() - a
            buf.clear()

    for n, e in enumerate(episodes):
        r = ds.episode(e)
        ts = sample_times(r["seconds"], fps)
        a = time.perf_counter()
        x = _resize(frames(ds, e, ts, camera))
        torch.cuda.synchronize()
        t_dec += time.perf_counter() - a
        if buf and buf[0].shape[-2:] != x.shape[-2:]:
            flush()
        buf.append(x)
        for k, v in (("dataset", ds.repo), ("robot", ds.robot), ("episode", e), ("task", r["task"]), ("seconds", r["seconds"])):
            cols[k] += [v] * len(ts)
        cols["t"] += ts
        if sum(len(b) for b in buf) >= 256:
            flush()
        if log and (n + 1) % 50 == 0:
            log(f"  {ds.repo}: {n + 1}/{len(episodes)} episodes")
    flush()
    import numpy as np
    v = np.concatenate(vecs) if vecs else np.zeros((0, 768), np.float32)
    stats = {"frames": len(v), "decode_s": round(t_dec, 2), "embed_s": round(t_emb, 2),
             "wall_s": round(time.perf_counter() - t0, 2)}
    return moments_table(cols["dataset"], cols["robot"], cols["episode"], cols["t"], cols["task"], cols["seconds"], v), stats
