"""F-226: the engine's own MP4 demuxer and NVDEC decoder (Mojo, no Python / ffmpeg / torch in the decode path) against PyAV.

The Mojo side is mojo/tools/video_probe.mojo run as a subprocess (`index`: the sample table; `frames`: raw uint8 (N, 3, H, W)).
PyAV (FFmpeg's demuxer and libdav1d on the CPU) is the independent reference, as in tests/test_robot_frames.py for the
torchcodec path. Runs in the default environment (`pixi run test tests/test_robot_frames_native.py`); skips without the
LeRobot files in the Hugging Face cache or without NVDEC.

F-240: the decode tests run through each decoder of the engine's one decode path: `nvdec` (built in) and `dav1d` (the CPU decoder
plugin, plugins/dav1d, built here and found through OMXCORE_PLUGIN_PATH; the probe's OMX_PROBE_DECODER picks it). dav1d's frames
must equal NVDEC's byte for byte (AV1 decoding is bit-exact and both go through the engine's one conversion).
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
DECODERS = ["nvdec", "dav1d"]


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


@pytest.fixture(scope="session")
def dav1d_dir():
    """plugins/dav1d built (bash plugins/dav1d/build.sh; publishes by rename, so xdist workers may race), its folder."""
    r = subprocess.run(["bash", str(ROOT / "plugins/dav1d/build.sh")], capture_output=True, text=True)
    if r.returncode != 0 and "dav1d/dav1d.h" in r.stderr:
        pytest.skip("libdav1d's headers are not installed (dav1d/dav1d.h)")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return ROOT / "plugins/dav1d/build"


@pytest.fixture(params=DECODERS)
def decoder(request):
    """The decoder the probe runs: "nvdec", or "dav1d" (the CPU plugin; its folder on OMXCORE_PLUGIN_PATH)."""
    if request.param == "dav1d":
        request.getfixturevalue("dav1d_dir")
    return request.param


def _env(decoder):
    if decoder == "nvdec":
        return None
    return dict(os.environ, OMX_PROBE_DECODER=decoder, OMXCORE_PLUGIN_PATH=str(ROOT / "plugins" / decoder / "build"))


def _run(probe, *args, decoder="nvdec"):
    r = subprocess.run([str(probe), *map(str, args)], capture_output=True, text=True, env=_env(decoder))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def _frames(probe, tmp_path, path, times, decoder="nvdec"):
    tf = tmp_path / "times.txt"
    tf.write_text("\n".join(repr(float(t)) for t in times) + "\n")
    raw = tmp_path / "frames.raw"
    out = _run(probe, "frames", path, tf, raw, decoder=decoder).split()
    if out[0] == "NO_NVDEC":
        pytest.skip("no NVDEC on this machine")
    w, h, n = int(out[0]), int(out[1]), int(out[2])
    assert n == len(times) and out[5] == decoder, out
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
def test_gpu_frames_equal_pyav(probe, tmp_path, name, episode, decoder):
    ds = _Set(SETS[name])
    path = ds.path(episode)
    times = ds.file_times(episode, [0.0, 0.5, 1.0, 2.25, ds.seconds(episode) - 0.2])
    times = times + [times[1], times[0]]                                  # repeats and out of order: the caller's order
    got = _frames(probe, tmp_path, path, times, decoder)
    ref = _pyav(path, times)
    assert got.shape == (len(times), 3) + ref.shape[1:3]
    mad = np.abs(got.transpose(0, 2, 3, 1).astype(np.float32) - ref.astype(np.float32)).mean(axis=(1, 2, 3))
    print(f"{name} ({decoder}): per-frame MAD to PyAV {np.round(mad, 3)}")
    assert mad.max() <= 3.0, mad
    assert (got[5] == got[1]).all() and (got[6] == got[0]).all()


def test_dense_run_equals_pyav(probe, tmp_path, decoder):
    """Every frame of one SO-100 episode: decoding forward without seeks, each frame within 3/255 of PyAV's."""
    ds = _Set(SETS["so100"])
    path = ds.path(3)
    times = ds.file_times(3, [k / ds.info["fps"] for k in range(int(ds.seconds(3) * ds.info["fps"]))])
    got = _frames(probe, tmp_path, path, times, decoder)
    ref = _pyav(path, times)
    mad = np.abs(got.transpose(0, 2, 3, 1).astype(np.float32) - ref.astype(np.float32)).mean(axis=(1, 2, 3))
    print(f"dense ({decoder}): {len(times)} frames, max MAD {mad.max():.3f}")
    assert mad.max() <= 3.0, (mad.argmax(), mad.max())


@pytest.mark.parametrize("name", ["so100", "libero"])
def test_gpu_frames_rate(probe, tmp_path, name, decoder):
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
    out = _run(probe, "bench", path, tf, 3, decoder=decoder)
    if out.startswith("NO_NVDEC"):
        pytest.skip("no NVDEC on this machine")
    rates = [float(ln.split("frames/s")[1].split()[0]) for ln in out.splitlines() if ln.startswith("round")]
    print(f"{name} ({decoder}): {len(times)} frames, frames/s per round {[round(r) for r in rates]}")
    # NVDEC's floor is the F-226 one; dav1d (the CPU, every core) is the no-GPU path: a floor that catches a pathology
    # (a seek per frame, a sync per row), not a race with the GPU
    assert max(rates) > (500 if decoder == "nvdec" else 50)


# ---- malformed files (F-226 review): a clear error, never a crash ------------------------------------------------------
# Each case is made at test time from the real SO-100 file's `moov` box, patched; the probe runs as a subprocess, so a
# crash shows as a signal (negative return code) or an abort, not as a dead test process.

_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf"}


def _top_boxes(path):
    """(kind, start, size) of each top-level box, reading headers only."""
    out, size = [], path.stat().st_size
    with open(path, "rb") as f:
        i = 0
        while i + 8 <= size:
            f.seek(i)
            h = f.read(16)
            n, kind = int.from_bytes(h[:4], "big"), h[4:8]
            if n == 1:
                n = int.from_bytes(h[8:16], "big")
            elif n == 0:
                n = size - i
            out.append((kind, i, n))
            i += n
    return out


def _chain(buf, kinds):
    """The boxes from the outer `moov` (at 0) down to the last of `kinds`: [(start, size)], 32-bit headers only."""
    chain, start = [(0, int.from_bytes(buf[0:4], "big"))], 0
    for kind in kinds:
        s, size = chain[-1]
        i = s + 8
        while i < s + size:
            n = int.from_bytes(buf[i:i + 4], "big")
            assert n >= 8, "64-bit or empty box sizes are not handled by this helper"
            if buf[i + 4:i + 8] == kind:
                break
            i += n
        else:
            raise KeyError(kind)
        chain.append((i, n))
    return chain


_STBL = [b"trak", b"mdia", b"minf", b"stbl"]


def _replace(buf, kinds, new):
    """`buf` (a moov box) with the box at `kinds` replaced by `new`, every enclosing size fixed."""
    chain = _chain(buf, kinds)
    s, n = chain[-1]
    out = bytearray(buf[:s] + new + buf[s + n:])
    for a, size in chain[:-1]:
        out[a:a + 4] = (size + len(new) - n).to_bytes(4, "big")
    return bytes(out)


def _patch_u32(buf, kinds, rel, value):
    s, _ = _chain(buf, kinds)[-1]
    out = bytearray(buf)
    out[s + rel:s + rel + 4] = int(value).to_bytes(4, "big")
    return bytes(out)


def _so100_parts():
    path = _Set(SETS["so100"]).path(0)
    boxes = {k: (s, n) for k, s, n in _top_boxes(path)}
    with open(path, "rb") as f:
        f.seek(boxes[b"ftyp"][0])
        ftyp = f.read(boxes[b"ftyp"][1])
        f.seek(boxes[b"moov"][0])
        moov = f.read(boxes[b"moov"][1])
    return path, boxes, ftyp, moov


def _faststart_truncated(path, boxes, ftyp, moov, keep):
    """ftyp + moov (chunk offsets moved past it) + the first `keep` bytes of mdat: a file cut short inside its media."""
    s, _ = _chain(moov, _STBL + [b"stco"])[-1]
    count = int.from_bytes(moov[s + 12:s + 16], "big")
    out = bytearray(moov)
    ms, mn = boxes[b"mdat"]
    shift = len(ftyp) + len(moov) - ms                  # where mdat starts now, minus where it was
    for k in range(count):
        p = s + 16 + 4 * k
        out[p:p + 4] = (int.from_bytes(moov[p:p + 4], "big") + shift).to_bytes(4, "big")
    with open(path, "rb") as f:
        f.seek(ms)
        mdat = f.read(min(mn, keep))
    return ftyp + bytes(out) + mdat


def _malformed(tmp_path):
    path, boxes, ftyp, moov = _so100_parts()
    assert boxes[b"moov"][0] > boxes[b"mdat"][0], "the SO-100 file keeps moov after mdat (the cases assume it)"
    cases = {
        "stss_count": (_patch_u32(moov, _STBL + [b"stss"], 12, 50_000_000), "`stss` box says it holds 50000000 entries"),
        "stsz_count": (_patch_u32(moov, _STBL + [b"stsz"], 16, 4_000_000), "`stsz` box says it holds 4000000 entries"),
        "stsz_uniform": (_patch_u32(_patch_u32(moov, _STBL + [b"stsz"], 12, 100_000), _STBL + [b"stsz"], 16, 4_000_000),
                         "more than the file holds"),
        "stco_count": (_patch_u32(moov, _STBL + [b"stco"], 12, 2**32 - 1), "`stco` box says it holds"),
        "stts_count": (_patch_u32(moov, _STBL + [b"stts"], 12, 2**32 - 1), "`stts` box says it holds"),
        "stsd_empty": (_replace(moov, _STBL + [b"stsd"], (16).to_bytes(4, "big") + b"stsd" + bytes(4) + (1).to_bytes(4, "big")),
                       "`stsd` box holds no sample description"),
        "stsd_short": (_replace(moov, _STBL + [b"stsd"], (40).to_bytes(4, "big") + b"stsd" + bytes(4) + (1).to_bytes(4, "big") +
                                (24).to_bytes(4, "big") + b"av01" + bytes(16)),
                       "sample description is too short"),
        "stsc_first_0": (_patch_u32(moov, _STBL + [b"stsc"], 16, 0), "`stsc` box names chunk 0"),
        "stsc_first_past": (_patch_u32(moov, _STBL + [b"stsc"], 16, 2**31), "`stsc` box names chunk 2147483648"),
        "mdhd_short": (_replace(moov, [b"trak", b"mdia", b"mdhd"], (12).to_bytes(4, "big") + b"mdhd" + bytes(4)),
                       "`mdhd` box is too short"),
    }
    # re-review (2026-11-13): 64-bit offsets and sizes near 2^63 must not overflow the checks
    s, n = _chain(moov, _STBL + [b"stco"])[-1]
    count = int.from_bytes(moov[s + 12:s + 16], "big")
    offs = [int.from_bytes(moov[s + 16 + 4 * k:s + 20 + 4 * k], "big") for k in range(count)]
    offs[0] = 2**63 - 1
    co64 = (16 + 8 * count).to_bytes(4, "big") + b"co64" + bytes(4) + count.to_bytes(4, "big") + b"".join(o.to_bytes(8, "big") for o in offs)
    cases["stsz_uniform_huge"] = (_patch_u32(_patch_u32(moov, _STBL + [b"stsz"], 12, 1), _STBL + [b"stsz"], 16, 2**30),
                                  "more than this reader takes")
    cases["stsd_65535"] = (_patch_u32(moov, _STBL + [b"stsd"], 16 + 32, (65535 << 16) | 65535), "past the decoder's 8192x8192")
    cases["co64_offset_2^63"] = (_replace(moov, _STBL + [b"stco"], co64), "lies past the end of the file")
    out = {}
    for name, (m, msg) in cases.items():
        f = tmp_path / f"{name}.mp4"
        f.write_bytes(ftyp + m)                         # no media data: every table is checked before the byte ranges
        out[name] = (f, msg)
    f = tmp_path / "moov_size_2^63.mp4"                 # a top-level box whose 64-bit size is 2^63 - 1
    f.write_bytes(ftyp + (1).to_bytes(4, "big") + b"moov" + (2**63 - 1).to_bytes(8, "big") + bytes(96 - len(ftyp) if len(ftyp) < 96 else 8))
    out["moov_size_2^63"] = (f, "bad top-level box")
    f = tmp_path / "truncated_faststart.mp4"
    f.write_bytes(_faststart_truncated(path, boxes, ftyp, moov, 4 << 20))
    out["truncated_faststart"] = (f, "lies past the end of the file")
    return out


def _probe_fails(probe, tmp_path, *args, decoder="nvdec"):
    r = subprocess.run([str(probe), *map(str, args)], capture_output=True, text=True, timeout=300, env=_env(decoder))
    return r.returncode, r.stdout[-2000:] + r.stderr[-2000:]


def test_malformed_files_raise_not_crash(probe, tmp_path, decoder):
    """The brief's rule: a malformed or truncated MP4 raises a clear error and never reads past a buffer or kills the
    process. Each probe exits with status 1 and the error's text (a crash would be a signal: a negative status). The
    container is the engine's whichever decoder runs, so dav1d gets the same refusals."""
    cases = _malformed(tmp_path)
    tf = tmp_path / "times.txt"
    tf.write_text("0.0\n300.0\n")
    for name, (f, msg) in cases.items():
        rc, out = _probe_fails(probe, tmp_path, "index", f)
        assert rc == 1 and msg in out, f"{name} (index): exit {rc}\n{out}"
        rc, out = _probe_fails(probe, tmp_path, "frames", f, tf, tmp_path / "o.raw", decoder=decoder)
        if "NO_NVDEC" in out:
            continue
        assert rc == 1 and msg in out, f"{name} (frames): exit {rc}\n{out}"


def test_truncated_file_keeps_its_head(probe, tmp_path):
    """Control for the truncated case: the same faststart rewrite, untruncated, demuxes to PyAV's own table (so the
    refusal above is the truncation, not the rewrite)."""
    path, boxes, ftyp, moov = _so100_parts()
    whole = tmp_path / "faststart_whole_head.mp4"
    data = _faststart_truncated(path, boxes, ftyp, moov, 1 << 62)
    whole.write_bytes(data)
    lines = _run(probe, "index", whole).splitlines()
    assert int(lines[0].split()[4]) == 19631
    first = [int(x) for x in lines[1].split()]
    assert first[0] == len(ftyp) + len(moov) + 8 and first[1] == 30393


# ---- AV1 with hidden frames (libaom alt-refs) and a ctts box --------------------------------------------------------

def _encode_av1(path, n=96, w=256, h=192, gop=48):
    """A short AV1 MP4 from libaom with alt-ref (hidden) frames: pictures decoded in one sample and shown by a later one
    (show_existing_frame), the reorder AV1 has. Moving shapes and noise so the encoder uses them."""
    rng = np.random.default_rng(7)
    with av.open(str(path), "w", format="mp4") as c:
        s = c.add_stream("libaom-av1", rate=30)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.codec_context.gop_size = gop
        s.codec_context.options = {"cpu-used": "8", "lag-in-frames": "24", "auto-alt-ref": "1", "crf": "30"}
        yy, xx = np.mgrid[0:h, 0:w]
        for k in range(n):
            img = np.zeros((h, w, 3), np.uint8)
            img[..., 0] = (xx * 2 + k * 5) % 256
            img[..., 1] = (yy * 3 - k * 7) % 256
            cx, cy = (40 + 3 * k) % w, (30 + 2 * k) % h
            img[(xx - cx) ** 2 + (yy - cy) ** 2 < 400] = (255, 255, 0)
            img[..., 2] = rng.integers(0, 40, (h, w), dtype=np.uint8) + (k * 2) % 200
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def _shows_existing(data):
    """Does this temporal unit hold a frame header OBU with show_existing_frame set (a hidden picture shown now)?"""
    i = 0
    while i < len(data):
        hdr = data[i]
        typ, ext, has_size = (hdr >> 3) & 15, (hdr >> 2) & 1, (hdr >> 1) & 1
        i += 1 + ext
        if not has_size:
            return False
        size, shift = 0, 0
        while True:
            b = data[i]
            i += 1
            size |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                break
        if typ in (3, 6) and size > 0 and data[i] & 0x80:
            return True
        i += size
    return False


def test_hidden_frames_equal_pyav(probe, tmp_path, decoder):
    """Pictures the parser holds (alt-refs shown later, a display delay of 2) never land in another frame's slot,
    across seeks in any order, single times and a dense run."""
    path = tmp_path / "arf.mp4"
    _encode_av1(path)
    with av.open(str(path)) as c:
        pk = [p for p in c.demux(c.streams.video[0]) if p.size > 0]
        shown_later = sum(_shows_existing(bytes(p)) for p in pk)
        keys = sum(p.is_keyframe for p in pk)
    assert shown_later > 0, "the encoder made no hidden frames: the test would not exercise them"
    print(f"arf: {len(pk)} samples, {keys} keyframes, {shown_later} show an earlier hidden picture")
    fps = 30.0
    rng = np.random.default_rng(3)
    dense = [k / fps for k in range(len(pk))]
    shuffled = list(rng.permutation(dense)[:40])
    for times in (shuffled, dense, [dense[50], dense[10], dense[95], dense[47], dense[10]]):
        got = _frames(probe, tmp_path, path, times, decoder)
        ref = _pyav(path, times)
        mad = np.abs(got.transpose(0, 2, 3, 1).astype(np.float32) - ref.astype(np.float32)).mean(axis=(1, 2, 3))
        assert mad.max() <= 3.0, (np.argmax(mad), mad.max(), times[int(np.argmax(mad))])
    for t in (dense[47], dense[95], dense[3]):            # alone: a fresh seek each
        got = _frames(probe, tmp_path, path, [t], decoder)
        ref = _pyav(path, [t])
        assert np.abs(got.transpose(0, 2, 3, 1).astype(np.float32) - ref.astype(np.float32)).mean() <= 3.0, t


@pytest.mark.parametrize("edit_list", [False, True])
def test_ctts_demux_equals_pyav(probe, tmp_path, edit_list):
    """A composition offset table (ctts): AV1 in MP4 never reorders samples (each is one shown frame, pts == dts), so no
    encoder here makes one; insert one into a real file's moov (version 0, pairs swapped in time) and check the
    demuxer's pts against FFmpeg's, sample for sample, with the file's edit list (FFmpeg then moves the earliest time
    to 0) and without one."""
    src = tmp_path / "plain.mp4"
    _encode_av1(src, n=40, gop=20)
    boxes = {k: (s, n) for k, s, n in _top_boxes(src)}
    assert boxes[b"moov"][0] > boxes[b"mdat"][0]          # moov last: growing it moves no chunk offset
    data = src.read_bytes()
    ms, mn = boxes[b"moov"]
    moov = data[ms:ms + mn]
    stts = _chain(moov, _STBL + [b"stts"])[-1][0]
    delta = int.from_bytes(moov[stts + 20:stts + 24], "big")
    z = _chain(moov, _STBL + [b"stsz"])[-1][0]
    n = int.from_bytes(moov[z + 16:z + 20], "big")
    entries = [(1, 2 * delta) if k % 2 == 0 else (1, 0) for k in range(n)]
    body = bytes(4) + len(entries).to_bytes(4, "big") + b"".join(c.to_bytes(4, "big") + o.to_bytes(4, "big") for c, o in entries)
    ctts = (8 + len(body)).to_bytes(4, "big") + b"ctts" + body
    s, size = _chain(moov, _STBL + [b"stts"])[-1]
    grown = bytearray(moov[:s + size] + ctts + moov[s + size:])
    for a, sz in _chain(moov, _STBL):
        grown[a:a + 4] = (sz + len(ctts)).to_bytes(4, "big")
    grown = bytes(grown)
    if edit_list is False:
        grown = _replace(grown, [b"trak", b"edts"], b"")
    out = tmp_path / "ctts.mp4"
    out.write_bytes(data[:ms] + grown + data[ms + mn:])
    lines = _run(probe, "index", out).splitlines()
    ours = np.array([[int(x) for x in ln.split()] for ln in lines[1:]], dtype=np.int64)
    with av.open(str(out)) as c:
        ref = np.array([[p.pos, p.size, p.pts] for p in c.demux(c.streams.video[0]) if p.size > 0], dtype=np.int64)
    assert len(ours) == len(ref) == n
    assert (ours[:, 2] != np.arange(n) * delta).any(), "the ctts box changed nothing"
    assert (ours[:, :3] == ref).all(), np.nonzero((ours[:, :3] != ref).any(axis=1))[0][:10]



# ---- F-240: dav1d's frames are NVDEC's, byte for byte ---------------------------------------------------------------------

@pytest.mark.parametrize("name,episode", [("so100", 7), ("libero", 120)])
def test_dav1d_frames_equal_nvdec(probe, tmp_path, dav1d_dir, name, episode):
    """Sparse times, a dense run and seeks back and forth: the CPU plugin's frames equal NVDEC's exactly (AV1 is bit-exact
    and both go through the engine's one YUV -> RGB formula; on the GPU the plugin's pictures are uploaded to the kernel).
    Without a GPU, dav1d's CPU conversion gives the same bytes (checked with CUDA_VISIBLE_DEVICES="")."""
    ds = _Set(SETS[name])
    path = ds.path(episode)
    fps = ds.info["fps"]
    sparse = ds.file_times(episode, [0.0, 2.25, 0.5, 1.0, ds.seconds(episode) - 0.2, 0.5])
    dense = ds.file_times(episode, [k / fps for k in range(min(int(ds.seconds(episode) * fps), 90))])
    seeks = ds.file_times(episode, [ds.seconds(episode) - 0.3, 0.1, ds.seconds(episode) / 2, 0.0])
    for times in (sparse, dense, seeks):
        nv = _frames(probe, tmp_path, path, times, "nvdec")
        dv = _frames(probe, tmp_path, path, times, "dav1d")
        diff = np.abs(nv.astype(np.int16) - dv.astype(np.int16))
        print(f"{name}: {len(times)} frames, max |nvdec - dav1d| {diff.max()}, MAD {diff.mean():.4f}")
        assert diff.max() == 0, (diff.max(), diff.mean())
    tf = tmp_path / "times.txt"
    tf.write_text("\n".join(repr(float(t)) for t in sparse) + "\n")
    r = subprocess.run([str(probe), "frames", path, tf, tmp_path / "cpu.raw"], capture_output=True, text=True,
                       env=dict(_env("dav1d"), CUDA_VISIBLE_DEVICES=""))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert r.stdout.split()[5] == "dav1d", r.stdout
    cpu = np.fromfile(tmp_path / "cpu.raw", np.uint8)
    nv = _frames(probe, tmp_path, path, sparse, "nvdec")
    assert cpu.size == nv.size and (cpu.reshape(nv.shape) == nv).all(), "dav1d on the CPU differs from NVDEC"


def _encode_full_range(path, n=30, w=320, h=240):
    """A full-range BT.601 AV1 MP4 from libaom (color_range 1 in the sequence header; no colour description), gradients that
    move, so the range decides every pixel's value."""
    with av.open(str(path), "w", format="mp4") as c:
        s = c.add_stream("libaom-av1", rate=30)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = {"cpu-used": "8", "g": "10"}
        s.codec_context.color_range = av.video.reformatter.ColorRange.JPEG
        s.codec_context.colorspace = av.video.reformatter.Colorspace.ITU601
        for i in range(n):
            img = np.zeros((h, w, 3), np.uint8)
            img[..., 0] = (np.arange(w) * 255 // w)[None]
            img[..., 1] = (np.arange(h) * 255 // h)[:, None]
            img[..., 2] = i * 8
            f = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
            f.color_range = s.codec_context.color_range
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def test_full_range_frames_equal_pyav(probe, tmp_path, dav1d_dir):
    """F-240 review: on a full-range stream NVDEC's own report left the range unset (off by up to 21, MAD 8.1, while dav1d
    matched PyAV within 1). Every decoder converts with the sequence header's matrix and range now: NVDEC == dav1d byte for byte
    (and dav1d without a GPU), each within the usual tolerance of PyAV."""
    path = tmp_path / "full.mp4"
    _encode_full_range(path)
    with av.open(str(path)) as c:
        f = next(c.decode(c.streams.video[0]))
        assert int(f.color_range) == 2, f"libaom wrote color_range {f.color_range}: the test needs a full-range stream"
    times = [k / 30 for k in range(30)]
    ref = _pyav(path, times).transpose(0, 3, 1, 2).astype(np.int16)
    got = {}
    for dec in DECODERS:
        out = _frames(probe, tmp_path, path, times, dec)
        d = np.abs(out.astype(np.int16) - ref)
        print(f"full range ({dec}): max |{dec} - PyAV| {d.max()}, MAD {d.mean():.3f}")
        assert d.mean() <= 1.0 and d.max() <= 3, (dec, d.max(), d.mean())
        got[dec] = out
    assert (got["nvdec"] == got["dav1d"]).all(), np.abs(got["nvdec"].astype(np.int16) - got["dav1d"]).max()
    tf = tmp_path / "times.txt"
    tf.write_text("\n".join(repr(float(t)) for t in times) + "\n")
    r = subprocess.run([str(probe), "frames", path, tf, tmp_path / "cpu.raw"], capture_output=True, text=True,
                       env=dict(_env("dav1d"), CUDA_VISIBLE_DEVICES=""))
    assert r.returncode == 0 and r.stdout.split()[5] == "dav1d", r.stdout[-2000:] + r.stderr[-2000:]
    assert (np.fromfile(tmp_path / "cpu.raw", np.uint8).reshape(got["dav1d"].shape) == got["dav1d"]).all()
