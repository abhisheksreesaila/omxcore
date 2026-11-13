"""F-226: the engine's own MP4 demuxer and NVDEC decoder (Mojo, no Python / ffmpeg / torch in the decode path) against PyAV.

The Mojo side is mojo/tools/video_probe.mojo run as a subprocess (`index`: the sample table; `frames`: raw uint8 (N, 3, H, W)).
PyAV (FFmpeg's demuxer and libdav1d on the CPU) is the independent reference, as in tests/test_robot_frames.py for the
torchcodec path. Runs in the default environment (`pixi run test tests/test_robot_frames_native.py`); skips without the
LeRobot files in the Hugging Face cache or without NVDEC.
"""
import glob
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

av = pytest.importorskip("av")
pq = pytest.importorskip("pyarrow.parquet")

ROOT = Path(__file__).resolve().parent.parent
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
SETS = {"so100": "lerobot/svla_so100_pickplace", "libero": "lerobot/libero"}


def _root(repo):
    snaps = sorted(glob.glob(str(HUB / ("datasets--" + repo.replace("/", "--")) / "snapshots" / "*")))
    if not snaps or not (Path(snaps[-1]) / "meta" / "info.json").exists():
        pytest.skip(f"{repo} is not in the Hugging Face cache")
    return Path(snaps[-1])


class _Set:
    """A LeRobot v3 dataset's first camera: the video file and the time an episode starts in it (read with pyarrow)."""

    def __init__(self, repo):
        self.root = _root(repo)
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.cam = [k for k, v in self.info["features"].items() if v.get("dtype") == "video"][0]
        rows = pq.read_table(sorted(glob.glob(str(self.root / "meta" / "episodes" / "**" / "*.parquet"), recursive=True))).to_pylist()
        self.eps = {r["episode_index"]: r for r in rows}

    def path(self, e):
        r = self.eps[e]
        p = self.root / self.info["video_path"].format(video_key=self.cam, chunk_index=r[f"videos/{self.cam}/chunk_index"],
                                                      file_index=r[f"videos/{self.cam}/file_index"])
        if not p.exists():
            pytest.skip(f"{p} is not downloaded")
        return p

    def seconds(self, e):
        return self.eps[e]["length"] / self.info["fps"]

    def file_times(self, e, times):
        """Seconds from the episode's start to seconds in its file, clamped to the episode as robot.frames does."""
        r = self.eps[e]
        t0, t1 = r[f"videos/{self.cam}/from_timestamp"], r[f"videos/{self.cam}/to_timestamp"]
        span = max(t1 - t0 - 1e-3, 0.0)
        return [t0 + min(max(float(t), 0.0), span) for t in times]


@pytest.fixture(scope="session")
def probe(tmp_path_factory):
    out = tmp_path_factory.mktemp("video_probe") / f"video_probe_{os.getpid()}"   # private per xdist worker
    r = subprocess.run(["bash", str(ROOT / "scripts/mojo_build.sh"), str(ROOT / "mojo/tools/video_probe.mojo"), str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return out


def _run(probe, *args):
    r = subprocess.run([str(probe), *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def _frames(probe, tmp_path, path, times):
    tf = tmp_path / "times.txt"
    tf.write_text("\n".join(repr(float(t)) for t in times) + "\n")
    raw = tmp_path / "frames.raw"
    out = _run(probe, "frames", path, tf, raw).split()
    if out[0] == "NO_NVDEC":
        pytest.skip("no NVDEC on this machine")
    w, h, n = int(out[0]), int(out[1]), int(out[2])
    assert n == len(times)
    return np.fromfile(raw, dtype=np.uint8).reshape(n, 3, h, w)


def _pyav(path, ts):
    """Frames played at each time, decoded by PyAV on the CPU (the frame whose interval holds t), in the order asked."""
    out, want = {}, sorted(set(ts))
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(max(want[0] - 1.0, 0) / s.time_base), stream=s, backward=True)
        prev = None
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            while want and t > want[0] + 1e-6:
                out[want.pop(0)] = prev
            if not want:
                break
            prev = f.to_ndarray(format="rgb24")
        while want:
            out[want.pop(0)] = prev
    return np.stack([out[t] for t in ts])


@pytest.mark.parametrize("name", ["so100", "libero"])
def test_demux_equals_pyav_packets(probe, name):
    ds = _Set(SETS[name])
    path = ds.path(0)
    lines = _run(probe, "index", path).splitlines()
    codec, w, h, scale, n, keys, cfg = lines[0].split()
    ours = np.array([[int(x) for x in ln.split()] for ln in lines[1:]], dtype=np.int64)
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        ref = np.array([[p.pos, p.size, p.pts, int(p.is_keyframe)] for p in c.demux(s) if p.size > 0], dtype=np.int64)
        assert (codec, int(w), int(h)) == ("av01", s.codec_context.width, s.codec_context.height)
        assert s.time_base.denominator == int(scale) and s.time_base.numerator == 1
        assert int(cfg) == len(s.codec_context.extradata or b"") - 4      # av1C minus its 4-byte header
    assert int(n) == len(ours) == len(ref)
    assert int(keys) == int(ref[:, 3].sum())
    for col, what in enumerate(["offset", "size", "pts", "keyframe"]):
        bad = np.nonzero(ours[:, col] != ref[:, col])[0]
        assert len(bad) == 0, f"{what} differs at samples {bad[:10]}: ours {ours[bad[:3], col]} pyav {ref[bad[:3], col]}"


@pytest.mark.parametrize("name,episode", [("so100", 7), ("libero", 120)])
def test_gpu_frames_equal_pyav(probe, tmp_path, name, episode):
    ds = _Set(SETS[name])
    path = ds.path(episode)
    times = ds.file_times(episode, [0.0, 0.5, 1.0, 2.25, ds.seconds(episode) - 0.2])
    times = times + [times[1], times[0]]                                  # repeats and out of order: the caller's order
    got = _frames(probe, tmp_path, path, times)
    ref = _pyav(path, times)
    assert got.shape == (len(times), 3) + ref.shape[1:3]
    mad = np.abs(got.transpose(0, 2, 3, 1).astype(np.float32) - ref.astype(np.float32)).mean(axis=(1, 2, 3))
    print(f"{name}: per-frame MAD to PyAV {np.round(mad, 3)}")
    assert mad.max() <= 3.0, mad
    assert (got[5] == got[1]).all() and (got[6] == got[0]).all()


def test_dense_run_equals_pyav(probe, tmp_path):
    """Every frame of one SO-100 episode: decoding forward without seeks, each frame within 3/255 of PyAV's."""
    ds = _Set(SETS["so100"])
    path = ds.path(3)
    times = ds.file_times(3, [k / ds.info["fps"] for k in range(int(ds.seconds(3) * ds.info["fps"]))])
    got = _frames(probe, tmp_path, path, times)
    ref = _pyav(path, times)
    mad = np.abs(got.transpose(0, 2, 3, 1).astype(np.float32) - ref.astype(np.float32)).mean(axis=(1, 2, 3))
    print(f"dense: {len(times)} frames, max MAD {mad.max():.3f}")
    assert mad.max() <= 3.0, (mad.argmax(), mad.max())


@pytest.mark.parametrize("name", ["so100", "libero"])
def test_gpu_frames_rate(probe, tmp_path, name):
    """The reference's workload (tests/test_robot_frames.py::test_gpu_frames_rate): 10 episodes, a frame every 0.5 s.
    torchcodec measured 1,591 frames/s at 640x480; the floor here is loose because the GPU is shared."""
    ds = _Set(SETS[name])
    path = ds.path(0)
    times = []
    for e in range(10):
        if ds.path(e) != path:
            continue
        times += ds.file_times(e, [k / 2 for k in range(int(ds.seconds(e) * 2))])
    tf = tmp_path / "times.txt"
    tf.write_text("\n".join(repr(t) for t in times) + "\n")
    out = _run(probe, "bench", path, tf, 3)
    if out.startswith("NO_NVDEC"):
        pytest.skip("no NVDEC on this machine")
    rates = [float(ln.split("frames/s")[1].split()[0]) for ln in out.splitlines() if ln.startswith("round")]
    print(f"{name}: {len(times)} frames, frames/s per round {[round(r) for r in rates]}")
    assert max(rates) > 500
