"""M2: frames decode on the GPU (NVDEC, AV1) and equal an independent CPU decode (PyAV) within 3/255: the reference decoder
(torchcodec, the oracle in tests/reference/robot_ref) and the engine's (`robot.open(...).decode`; F-243)."""
import time

import av
import numpy as np
import pytest

from robot_common import SO100, torch
from omxcore import robot
from robot_ref.dataset import open_lerobot
from robot_ref.decode import frames, frames_at

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


def _pyav(path, ts):
    """Frames played at each time, decoded by PyAV on the CPU (the frame whose interval holds t)."""
    out, want = [], sorted(ts)
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(max(want[0] - 1.0, 0) / s.time_base), stream=s, backward=True)
        prev = None
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            while want and t > want[0] + 1e-6:
                out.append(prev)
                want.pop(0)
            if not want:
                break
            prev = f.to_ndarray(format="rgb24")
        while want:
            out.append(prev)
            want.pop(0)
    return np.stack(out)


def _frames(how, ds, episode, times, cam):
    if how == "reference":
        return frames(ds, episode, times, cam, device="cuda")
    with robot.open(ds.root) as nat:
        return nat.decode(episode, times, camera=cam, device="cuda").torch().clone()


@pytest.mark.parametrize("how", ["reference", "native"])
@pytest.mark.parametrize("repo,episode", [(SO100, 7), ("lerobot/libero", 120)])
def test_gpu_frames_equal_cpu(repo, episode, how):
    ds = open_lerobot(repo)
    cam = ds.cameras[0]
    r = ds.episode(episode)
    times = [0.0, 0.5, 1.0, 2.25, r["seconds"] - 0.2]
    g = _frames(how, ds, episode, times, cam)
    assert g.is_cuda and g.dtype == torch.uint8 and g.shape[1] == 3
    ref = _pyav(ds.video_path(cam, r[f"videos/{cam}/chunk_index"], r[f"videos/{cam}/file_index"]),
                [r[f"videos/{cam}/from_timestamp"] + t for t in times])
    mad = np.abs(g.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32) - ref.astype(np.float32)).mean(axis=(1, 2, 3))
    assert mad.max() <= 3.0, mad


@pytest.mark.parametrize("how", ["reference", "native"])
def test_gpu_frames_rate(how):
    ds = open_lerobot(SO100)
    eps = list(range(10))
    rows = [(e, t / 2) for e in eps for t in range(int(ds.episode(e)["seconds"] * 2))]
    nat = robot.open(ds.root) if how == "native" else None
    get = (lambda r: frames_at(ds, r)) if nat is None else (lambda r: nat.decode(r, device="cuda").torch())
    get(rows[:4])
    torch.cuda.synchronize()
    a = time.perf_counter()
    x = get(rows)
    torch.cuda.synchronize()
    fps = len(rows) / (time.perf_counter() - a)
    print(f"GPU decode ({how}): {len(rows)} frames of 640x480 AV1 at {fps:.0f} frames/s")
    assert x.shape[0] == len(rows) and fps > 200
