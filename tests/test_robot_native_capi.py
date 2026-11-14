"""F-230: the engine through its C interface from Python (omxcore.robot._lib over libomxcore_robot.so) gives the
reference's answers on real data:
- search: the torch reference (tests/reference/robot_ref/search.py `Index`, the oracle) on build/robotics/index.parquet (29k moments), every
  unit, with filters and exclusions, CPU and GPU, compared as tests/test_robot_search_native.py compares the probe;
- frames: PyAV (FFmpeg + libdav1d on the CPU) on LeRobot files, as tests/test_robot_frames_native.py does, and the
  zero-copy device frames read by torch through __cuda_array_interface__ equal the host copy.
Robotics env: `pixi run -e robotics python -m pytest tests/test_robot_native_capi.py` (through the omxcore shim).
"""
import glob
import json

import numpy as np
import pytest

from robot_common import INDEX, torch
from capi_common import HUB, build_lib
from robot_ref.search import Index

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


@pytest.fixture(scope="module")
def native():
    build_lib()
    from omxcore.robot import _lib as native
    return native


@pytest.fixture(scope="module")
def pool(native):
    if not INDEX.exists():
        pytest.skip("no build/robotics/index.parquet (scripts/robotics/build_index.sh)")
    ref = Index.load(INDEX)
    out = {}
    for gpu in (False, True):
        idx = native.VectorIndex(ref.np.shape[1], model_id="google/embeddinggemma-2", normalized=True)
        idx.add_rows(ref.np, ref.ep_of)
        idx.build(gpu=gpu)
        assert idx.on_gpu == gpu and len(idx) == len(ref) and idx.groups == len(ref.ep_keys)
        out[gpu] = idx
    return ref, out


def agree(ids, scores, want, label):
    """Same scores in order (float32 sums in another order differ by ~1e-6); same ids wherever the gap to the
    neighbours is clear of that rounding (as tests/test_robot_search_native.py)."""
    ws = np.array([x["score"] for x in want])
    wid = [x["row"] for x in want]
    assert len(ids) == len(wid), label
    assert np.allclose(scores, ws, atol=1e-4), (label, scores[:5], ws[:5])
    for i, (a, b) in enumerate(zip(ids, wid)):
        near = [abs(ws[i] - ws[j]) < 1e-4 for j in (i - 1, i + 1) if 0 <= j < len(ws)]
        if not any(near):
            assert a == b, (label, i, a, b)


@pytest.mark.parametrize("gpu", [False, True], ids=["cpu", "gpu"])
def test_search_equals_the_torch_reference(pool, gpu):
    ref, idxs = pool
    idx = idxs[gpu]
    dev = "gpu" if gpu else "cpu"
    ep = ref.episodes
    panda_eps = np.array([r == "panda" for r in ep["robot"].to_pylist()])
    panda_rows = panda_eps[ref.ep_of]
    phrase = ref.np[1234] * 0.6 + ref.np[20000] * 0.4
    phrase = (phrase / np.linalg.norm(phrase)).astype(np.float32)
    e0, e1, e2 = 7, 1700, 1802               # LIBERO, LIBERO, SO-100
    cases = [
        ("one example", dict(groups=[e0]), dict(unit="group_mean", exclude=[e0]), ref.search(ref.ep_keys[e0], k=24), 24),
        ("example, panda only", dict(groups=[e1]), dict(unit="group_mean", exclude=[e1], keep=panda_eps),
         ref.search(ref.ep_keys[e1], k=24, where="robot = 'panda'"), 24),
        ("two examples", dict(groups=[e1, e2]), dict(unit="group_mean", exclude=[e1, e2]),
         ref.search([ref.ep_keys[e1], ref.ep_keys[e2]], k=24), 24),
        ("best moment per episode", None, dict(unit="group_max"), ref.search(phrase, k=10), 10),
        ("best moment, panda only", None, dict(unit="group_max", keep=panda_rows),
         ref.search(phrase, k=10, where="robot = 'panda'"), 10),
        ("moments", None, dict(unit="rows"), ref.search(phrase, k=50, unit="moment"), 50),
    ]
    for label, by_example, kw, want, k in cases:
        q = idx.group_vector(by_example["groups"]) if by_example else phrase
        if by_example:                               # the engine's example vector equals the reference's
            want_q = ref.example_vector([ref.ep_keys[g] for g in by_example["groups"]])
            assert np.allclose(q, want_q, atol=1e-5), label
        ids, scores = idx.search(q, k, device=dev, **kw)
        agree(ids, scores, want, f"{dev}: {label}")


def test_cpu_and_gpu_agree_exactly_on_ids(pool):
    ref, idxs = pool
    q = ref.np[777]
    for unit in ("rows", "group_max", "group_mean"):
        a = idxs[False].search(q, 100, unit=unit, device="cpu")
        b = idxs[True].search(q, 100, unit=unit, device="gpu")
        assert np.allclose(a[1], b[1], atol=1e-5), unit
        assert (a[0][:10] == b[0][:10]).all() or np.allclose(a[1][:10], a[1][:10][0], atol=1e-5), unit


# ---- frames against PyAV --------------------------------------------------------------------------------------------

def _set(repo):
    snaps = sorted(glob.glob(str(HUB / ("datasets--" + repo.replace("/", "--")) / "snapshots" / "*")))
    if not snaps:
        pytest.skip(f"{repo} is not in the Hugging Face cache")
    root = snaps[-1]
    info = json.load(open(f"{root}/meta/info.json"))
    cam = [k for k, v in info["features"].items() if v.get("dtype") == "video"][0]
    files = sorted(glob.glob(f"{root}/videos/{cam}/chunk-000/file-000.mp4"))
    if not files:
        pytest.skip(f"{repo}: no video downloaded")
    return files[0]


def _pyav(path, ts):
    """Frames played at each time, decoded by PyAV on the CPU (tests/test_robot_frames_native.py's reference)."""
    av = pytest.importorskip("av")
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


@pytest.mark.parametrize("repo", ["lerobot/svla_so100_pickplace", "lerobot/libero"])
def test_frames_equal_pyav_and_device_frames_are_zero_copy(native, repo):
    if not native.nvdec_available():
        pytest.skip("no NVDEC")
    path = _set(repo)
    with native.Video(path) as v:
        d = v.duration
        times = [0.0, 0.5, 1.0, 2.25, d / 3, d - 0.2]
        times = times + [times[1], times[0]]                        # repeats and out of order: the caller's order
        got = v.frames(times)
        assert got.shape == (len(times), 3, v.height, v.width) and v.frame_count > 0
        dev = v.frames_device(times)
    ref = _pyav(path, times)
    mad = np.abs(got.transpose(0, 2, 3, 1).astype(np.float32) - ref.astype(np.float32)).mean(axis=(1, 2, 3))
    print(f"{repo}: per-frame MAD to PyAV {np.round(mad, 3)}")
    assert mad.max() <= 3.0, mad
    assert (got[6] == got[1]).all() and (got[7] == got[0]).all()
    t = torch.as_tensor(dev, device="cuda")                           # the video is closed: the frames outlive it
    assert t.data_ptr() == dev.ptr and t.shape == got.shape and t.dtype == torch.uint8
    assert (t.cpu().numpy() == got).all()
    assert (dev.numpy() == got).all()
    with pytest.raises(ValueError, match="past the end"):
        native.Video(path).frames([1e9])


class _NoWait:
    """A stream that does not wait: release(stream=_NoWait()) frees at once (the unsafe order, for the control)."""

    def synchronize(self):
        pass


def test_release_waits_for_torch_before_the_engine_reuses_the_block(native):
    """omx_frames_free hands the block back to MAX's caching allocator at once and the next frames_device decodes into
    it on the engine's stream. A torch kernel still queued on its own stream must therefore finish first: DeviceFrames
    .release() (and close / `with` / GC) synchronises torch's streams on the device, release(stream=s) waits on s.
    The control frees without waiting and shows the hazard is real whenever the allocator hands back the same block."""
    if not native.nvdec_available():
        pytest.skip("no NVDEC")
    from capi_common import libero_mp4
    path = libero_mp4()
    if path is None:
        pytest.skip("no LIBERO video in the Hugging Face cache")
    with native.Video(path) as v:
        a_times, b_times = [0.0] * 8, [v.duration / 2] * 8
        want_a, want_b = v.frames(a_times), v.frames(b_times)
        assert not (want_a == want_b).all()
        outcome = {}
        for how in ("release()", "release(stream=s)", "with block", "no wait (control)"):
            dev = v.frames_device(a_times)
            ptr = dev.ptr
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                t = torch.as_tensor(dev, device="cuda")
                torch.cuda._sleep(int(1e9))                            # the consumer is still busy on its stream
                out = t.clone()                                        # ... and reads the frames after that
            del t
            if how == "release()":
                dev.release()
            elif how == "release(stream=s)":
                dev.release(stream=s)
            elif how == "with block":
                with dev:
                    pass
            else:
                dev.release(stream=_NoWait())
            assert dev.closed
            nxt = v.frames_device(b_times)                             # may decode into the block just freed
            reused = nxt.ptr == ptr
            s.synchronize()
            got = out.cpu().numpy()
            outcome[how] = (reused, bool((got == want_a).all()))
            nxt.release()
        print("(block reused, consumer read the right frames):", outcome)
        for how in ("release()", "release(stream=s)", "with block"):
            assert outcome[how][1], (how, outcome)
        reused, right = outcome["no wait (control)"]
        if reused:
            assert not right, "the control should have read the next call's frames"
