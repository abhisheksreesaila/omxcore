"""F-280: different handles from different threads at once, as docs/c-api.md promises, on NVIDIA and on a Mac: every answer equals the one a
single thread got. In a process of its own, because what this guards against (MAX's Metal device shared by threads) ends in a segfault as
often as in wrong bytes."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SECONDS = float(os.environ.get("OMX_THREADS_SECONDS", 6))


def work(tmp: str, kinds: str):
    import threading
    import time
    import numpy as np
    from test_f248_codecs import _encode_mp4
    import omxcore.robot as robot
    from omxcore.robot import _lib

    def video(i):
        v = _lib.Video(_encode_mp4(Path(tmp) / f"{i}.mp4", "libx264", n=24, w=320 + 16 * i, h=240, fps=10, gop=8, codec_tag="avc1"), "auto")
        return lambda: v.frames([0.0, 0.9, 2.3])

    def frames_kept(i):
        v = _lib.Video(_encode_mp4(Path(tmp) / f"d{i}.mp4", "libx264", n=24, w=320 + 16 * i, h=240, fps=10, gop=8, codec_tag="avc1"), "auto")

        def f():
            with robot.Frames(v.frames_device([0.0, 0.9, 2.3])) as d:
                return d.numpy()
        return f

    def index(i):
        x = np.random.default_rng(i).standard_normal((100_000, 64), dtype=np.float32)
        ix = _lib.VectorIndex(64)
        ix.add_rows(x)
        ix.build()
        return lambda: np.concatenate(ix.search(x[i], k=10, device="gpu"))

    def loader(i):
        ds = robot.open("lerobot/svla_so100_pickplace")

        def f():
            with ds.loader(batch_size=4, episodes=[i], prefetch=2, output="numpy") as ldr:
                return next(iter(ldr))["frames"].copy()
        return f

    def decode(i):
        ds = robot.open("lerobot/svla_so100_pickplace")
        return lambda: ds.decode(i, [0.0, 0.5]).numpy()

    made = [locals()[k](i) for i, k in enumerate(kinds.split(","))]
    want = [f() for f in made]
    calls, bad = [0] * len(made), []
    end = time.time() + SECONDS

    def run(i):
        try:
            while time.time() < end and not bad:
                got = made[i]()
                if not np.array_equal(got, want[i]):
                    where = np.argwhere(got != want[i]) if got.shape == want[i].shape else got.shape
                    bad.append(f"{kinds.split(',')[i]} {i}: another answer, call {calls[i]}: {len(where)} places, {where[:3].tolist() if len(where) else where}, "
                               f"{got.reshape(-1)[:20].tolist()} for {want[i].reshape(-1)[:20].tolist()}")
                calls[i] += 1
        except BaseException as e:
            bad.append(f"{kinds.split(',')[i]} {i}: {e!r}")

    ts = [threading.Thread(target=run, args=(i,)) for i in range(len(made))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    print("calls", calls)
    assert not bad, bad
    assert min(calls) > 0, calls


@pytest.mark.parametrize("kinds", ["video,video,frames_kept,frames_kept", "video,index,index,frames_kept", "loader,decode,index,loader", "loader,index,index,decode,loader"])
def test_answers_are_the_same_from_many_threads(tmp_path, kinds):
    from omxcore.robot import _lib, hub
    if not _lib.gpu_available():
        pytest.skip("no GPU")
    if sys.platform == "darwin":
        r = subprocess.run(["bash", str(ROOT / "plugins/videotoolbox/build.sh")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    if "loader" in kinds:
        try:
            hub.resolve("lerobot/svla_so100_pickplace", download_missing=False)
        except Exception:
            pytest.skip("LeRobot SO-100 pick-place is not in the Hugging Face cache")
    r = subprocess.run([sys.executable, "-X", "faulthandler", __file__, str(tmp_path), kinds], capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, f"status {r.returncode}\n{r.stdout[-500:]}\n{r.stderr[-3000:]}"
    print(r.stdout)


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests")]
    work(sys.argv[1], sys.argv[2])
