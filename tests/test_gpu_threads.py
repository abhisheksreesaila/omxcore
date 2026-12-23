"""F-280: different handles from different threads at once, as docs/c-api.md promises, on NVIDIA and on a Mac: every answer equals the one a
single thread got. In a process of its own, because what this guards against (MAX's Metal device shared by threads) ends in a segfault as
often as in wrong bytes."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SECONDS = float(os.environ.get("OMX_THREADS_SECONDS", 6))


def _dataset(at: Path) -> Path:
    from test_f248_codecs import _lerobot_dataset
    at.mkdir()
    return _lerobot_dataset(at, "libx264", "avc1", "h264")[0]


def callback(tmp: str, how: str):
    """An embedder's callback and another thread's GPU call, each waiting for the other unless the engine lets go of the GPU meanwhile."""
    import threading
    import numpy as np
    from test_f248_codecs import _encode_mp4
    import omxcore.robot as robot
    from omxcore.robot import _lib
    v = _lib.Video(_encode_mp4(Path(tmp) / "v.mp4", "libx264", n=8, codec_tag="avc1"), "auto")
    ds = robot.open(str(_dataset(Path(tmp) / "ds")))
    done = []

    def other():
        done.append(v.frames([0.0]).shape)

    class Ones:
        kind, name, version, abi, caps = "embedder", "ones_threads", "0.1", 1, {"host_input"}
        model_id, dim, normalized = "example/ones@1", 3, False

        def embed_frames(self, frames):
            if how == "waits_for_a_thread":
                t = threading.Thread(target=other)
                t.start()
                t.join()
            return np.ones((len(frames), 3), np.float32)

        def embed_text(self, texts):
            raise NotImplementedError

    robot.plugins.register(Ones())
    if how == "waits_for_a_thread":
        ds.embed("ones_threads")
    else:                                          # this thread has the plugin's lock and wants the GPU, the embedding the other way round
        plugin = robot.plugins.NativePlugin(next(p for p in robot.plugins.list() if p.name == "ones_threads"))
        with plugin.lock():
            t = threading.Thread(target=lambda: done.append(len(ds.embed("ones_threads"))))
            t.start()
            time.sleep(1.0)
            other()
        t.join()
    assert done


def work(tmp: str, kinds: str):
    import threading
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
        ds = robot.open(str(_dataset(Path(tmp) / f"l{i}")))
        kept = ds.loader(batch_size=4, prefetch=2, shuffle=True, output="numpy", device="gpu")

        def f():
            kept.set_epoch(3)                                                   # what its thread made ahead is thrown away
            a = next(iter(kept))["frames"].copy()
            with ds.loader(batch_size=4, prefetch=i % 3, output="numpy", device="gpu") as ldr:      # and one opened, read once and closed
                return np.concatenate([a, next(iter(ldr))["frames"]])
        return f

    def decode(i):
        ds = robot.open(str(_dataset(Path(tmp) / f"d{i}")))
        return lambda: ds.decode(i % 2, [0.0, 0.5]).numpy()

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


@pytest.fixture(autouse=True)
def gpu():
    from omxcore.robot import _lib
    if not _lib.gpu_available():
        pytest.skip("no GPU")
    if sys.platform == "darwin":
        r = subprocess.run(["bash", str(ROOT / "plugins/videotoolbox/build.sh")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def run(*args):
    try:
        r = subprocess.run([sys.executable, "-X", "faulthandler", __file__, *map(str, args)], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail("the threads wait for each other")
    assert r.returncode == 0, f"status {r.returncode}\n{r.stdout[-500:]}\n{r.stderr[-3000:]}"
    print(r.stdout)


@pytest.mark.parametrize("kinds", ["video,video,frames_kept,frames_kept", "video,index,index,frames_kept", "loader,loader,decode,index,loader",
                                   "loader,index,index,decode,loader"])
def test_answers_are_the_same_from_many_threads(tmp_path, kinds):
    run(tmp_path, kinds)


@pytest.mark.parametrize("how", ["waits_for_a_thread", "holds_the_plugins_lock"])
def test_a_callback_and_another_thread_do_not_wait_for_each_other(tmp_path, how):
    run(tmp_path, how)


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests")]
    (work if "," in sys.argv[2] else callback)(sys.argv[1], sys.argv[2])
