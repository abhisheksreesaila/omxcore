"""Frames for a selection of moments, decoded on the GPU (robotics goal M2; D-R10: torchcodec, NVDEC, AV1).

`frames(ds, episode, times, camera)` returns uint8 (N, 3, H, W) on the requested device. Times are seconds from the
episode's start. Frames from one video file are decoded in one call; files are opened once per call.
"""
from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=64)
def _decoder(path: str, device: str):
    from torchcodec.decoders import VideoDecoder
    return VideoDecoder(path, device=device, seek_mode="exact")


def frames(ds, episode: int, times, camera: str | None = None, device: str = "cuda") -> torch.Tensor:
    camera = camera or ds.cameras[0]
    r = ds.episode(episode)
    path = str(ds.video_path(camera, r[f"videos/{camera}/chunk_index"], r[f"videos/{camera}/file_index"]))
    t0, t1 = r[f"videos/{camera}/from_timestamp"], r[f"videos/{camera}/to_timestamp"]
    span = max(t1 - t0 - 1e-3, 0.0)
    ts = [t0 + min(max(float(t), 0.0), span) for t in times]
    return _decoder(path, device).get_frames_played_at(ts).data


def frames_at(ds, rows, camera: str | None = None, device: str = "cuda") -> torch.Tensor:
    """Frames for many (episode, seconds) pairs: grouped by video file, returned in the order given."""
    camera = camera or ds.cameras[0]
    by_file = {}
    for i, (e, t) in enumerate(rows):
        r = ds.episode(e)
        key = str(ds.video_path(camera, r[f"videos/{camera}/chunk_index"], r[f"videos/{camera}/file_index"]))
        t0, t1 = r[f"videos/{camera}/from_timestamp"], r[f"videos/{camera}/to_timestamp"]
        by_file.setdefault(key, []).append((i, t0 + min(max(float(t), 0.0), max(t1 - t0 - 1e-3, 0.0))))
    out = [None] * len(rows)
    for path, items in by_file.items():
        got = _decoder(path, device).get_frames_played_at([t for _, t in items]).data
        for (i, _), f in zip(items, got):
            out[i] = f
    return torch.stack(out)


def sample_times(seconds: float, fps: float) -> list:
    n = max(int(seconds * fps), 1)
    return [i / fps for i in range(n)]
