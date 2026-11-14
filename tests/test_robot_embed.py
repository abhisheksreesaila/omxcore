"""F-239: the embed pipeline in the engine (`omx_dataset_embed`, robot/embed.mojo) and the meancolor example plugin.

- C alone (tests/c/test_robot_embed.c): SO-100 pick-place embedded by meancolor through the C interface, rows equal to the plugin's
  own over the same frames, more datasets into one index, every refusal (options, model, misbehaving plugins: OMX_E_PLUGIN, nothing
  kept); it saves the whole dataset's index;
- the same index from C, Python (`ds.embed("meancolor")`) and `mx robot embed` (and `python -m omxcore.robot embed`): equal tables;
- the vectors equal a NumPy computation of meancolor's statistics (4 x 4 grid of mean colours / 255, L2-normalised) on the frames
  the engine decodes;
- search by example over the three SO-100 datasets finds the same task better than chance (R-precision), and the throughput;
- Python plugins through the pipeline: device frames to a `device_input` plugin (no host copy: it reads the engine's device memory),
  host frames to others; the refusals of a misbehaving Python plugin (wrong width, NaN, off unit length, raising) name it;
- options: episodes, per_task, batch, camera, a small GPU budget (batches cut, the same rows), and their refusals;
- F-239b: with the GPU hidden, embed runs through dav1d from C (a zeroed options struct), Python and mx with the GPU's rows; Python's
  and the engine's calls into one plugin never overlap (the shared call guard); eight threads share one Dataset; a dataset named
  twice and a dataset without a camera are ArgError.
Needs NVDEC and the SO-100 datasets in the Hugging Face cache (skips otherwise).
"""
import ctypes as C
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from capi_common import ROOT, HUB, build_lib, so100_root

SO100 = "lerobot/svla_so100_pickplace"
THREE = [SO100, "lerobot/svla_so100_sorting", "lerobot/svla_so100_stacking"]
MEANCOLOR = ROOT / "plugins" / "meancolor"


def _shim_path() -> str:
    import omxcore
    return str(Path(omxcore.__file__).parent.parent)


@pytest.fixture(scope="module")
def robot():
    build_lib()
    r = subprocess.run(["bash", str(MEANCOLOR / "build.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    import omxcore.robot as rb
    from omxcore.robot import _lib
    if not _lib.nvdec_available():
        pytest.skip("the embed pipeline decodes with NVDEC")
    if so100_root() is None:
        pytest.skip(f"{SO100} is not in the Hugging Face cache")
    return rb


def _cached(repo) -> bool:
    return any((HUB / ("datasets--" + repo.replace("/", "--")) / "snapshots").glob("*/videos"))


def meancolor_numpy(frames: np.ndarray) -> np.ndarray:
    """meancolor's vector, computed with NumPy: per channel the 4 x 4 grid's cell means (cell rows [gy*H//4, (gy+1)*H//4)),
    / 255, L2-normalised (float64, rounded to float32 once)."""
    n, c, h, w = frames.shape
    v = np.zeros((n, c, 4, 4))
    for gy in range(4):
        for gx in range(4):
            cell = frames[:, :, gy * h // 4:(gy + 1) * h // 4, gx * w // 4:(gx + 1) * w // 4].astype(np.uint64)
            v[:, :, gy, gx] = cell.sum(axis=(2, 3)) / float(cell.shape[2] * cell.shape[3])
    v = (v / 255.0).reshape(n, -1)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def _vectors(t: pa.Table) -> np.ndarray:
    col = t.column("vector").combine_chunks()
    return np.asarray(col.values, np.float32).reshape(len(t), -1)


def _plain(t: pa.Table) -> pa.Table:
    return pa.table({c: (t[c].cast(pa.string()) if pa.types.is_dictionary(t[c].type) else t[c]) for c in t.column_names})


def _same_tables(a: pa.Table, b: pa.Table):
    a, b = _plain(a), _plain(b)
    for c in ("dataset", "robot", "episode", "t", "task", "seconds"):
        assert a[c].to_pylist() == b[c].to_pylist(), c
    assert np.array_equal(_vectors(a), _vectors(b))


# ---- C, Python, mx: one index ------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def c_exe(robot, tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no system C compiler")
    lib = build_lib()
    exe = tmp_path_factory.mktemp("embed_c_exe") / "test_robot_embed"
    r = subprocess.run([cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", str(ROOT / "tests/c/test_robot_embed.c"), "-I",
                        str(ROOT / "include"), "-L", str(lib.parent), "-lomxcore_robot", f"-Wl,-rpath,{lib.parent}", "-lm", "-o",
                        str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return exe


@pytest.fixture(scope="module")
def c_index(c_exe, tmp_path_factory):
    out = tmp_path_factory.mktemp("embed_c") / "c.parquet"
    r = subprocess.run([str(c_exe), str(so100_root()), SO100, str(out)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1].startswith("ok "), r.stdout
    assert r.stderr == "", r.stderr
    return out


def test_c_embeds_a_dataset_through_the_c_interface_alone(c_index):
    t = pq.read_table(c_index)
    meta = json.loads(pq.read_schema(c_index).metadata[b"omxcore.embedder"])
    assert meta == {"model_id": "omxcore/meancolor-grid4@1", "dim": 48, "normalized": True, "plugin": "meancolor",
                    "plugin_version": "1.0.0"}
    assert len(t) > 0 and set(t["dataset"].to_pylist()) == {SO100}


def test_c_python_and_mx_make_the_same_index(robot, c_index, tmp_path):
    from mx_oracle import mx_binary
    ds = robot.open(SO100)
    idx = ds.embed("meancolor")
    assert ds.index is idx and idx.stats[SO100]["frames"] == len(idx) and idx.stats[SO100]["on_device"] is False
    _same_tables(robot.load_index(c_index).table, idx.table)
    mx_out = tmp_path / "mx.parquet"
    p = subprocess.run([str(mx_binary()), "robot", "embed", SO100, "--embedder", "meancolor", "--out", str(mx_out), "--json"],
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and p.stderr == "", p.stdout + p.stderr
    got = json.loads(p.stdout)
    assert set(got) == {"index", "moments", "per_dataset", "embedder", "ms"}
    assert got["embedder"] == {"plugin": "meancolor", "model_id": "omxcore/meancolor-grid4@1", "dim": 48, "normalized": True}
    assert got["moments"] == len(idx) and set(got["per_dataset"][SO100]) == {"frames", "decode_s", "embed_s", "wall_s"}
    _same_tables(pq.read_table(mx_out), pq.read_table(c_index))
    assert pq.read_schema(mx_out).metadata[b"omxcore.embedder"] == pq.read_schema(c_index).metadata[b"omxcore.embedder"]
    # the Python CLI runs the same pipeline (and prints the same JSON shape)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([_shim_path(), os.environ.get("PYTHONPATH", "")]))
    py_out = tmp_path / "py.parquet"
    p = subprocess.run([sys.executable, "-m", "omxcore.robot", "embed", SO100, "--embedder", "meancolor", "--out", str(py_out),
                        "--json"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    py = json.loads(p.stdout.strip().splitlines()[-1])
    assert set(py) == set(got) and py["embedder"] == got["embedder"] and py["moments"] == got["moments"]
    _same_tables(pq.read_table(py_out), pq.read_table(c_index))
    # mx searches what it embedded, as the Python index does
    q = subprocess.run([str(mx_binary()), "robot", "search", str(mx_out), "--like", f"{SO100}:3", "-k", "5", "--json"],
                       capture_output=True, text=True, timeout=300)
    assert q.returncode == 0, q.stdout + q.stderr
    want = idx.search(like=(SO100, 3), k=5)
    assert [h["episode"] for h in json.loads(q.stdout)["hits"]] == want["episode"].to_pylist()


def test_vectors_equal_numpy_over_the_decoded_frames(robot):
    ds = robot.open(SO100)
    idx = ds.embed("meancolor", episodes=[4, 9, 17], batch=5)
    t = _plain(idx.table)
    eps, ts = t["episode"].to_pylist(), t["t"].to_pylist()
    assert sorted(set(eps)) == [4, 9, 17] and eps == sorted(eps, key=[4, 9, 17].index)
    secs = {e: ds.episode(e)["seconds"] for e in (4, 9, 17)}
    assert ts == [i / 1.0 for e in (4, 9, 17) for i in range(max(int(secs[e] * 1.0), 1))]     # the reference's sample_times
    frames = ds.decode(eps, ts, device="cpu").numpy()
    want = meancolor_numpy(frames)
    got = _vectors(t)
    assert got.shape == (len(t), 48) and np.abs(got - want).max() <= 2e-7, np.abs(got - want).max()
    native = robot.plugins.get("embedder", "meancolor")
    assert np.array_equal(native.embed_frames(frames), got)


def test_search_by_example_finds_the_same_task_better_than_chance(robot):
    if not all(_cached(r) for r in THREE):
        pytest.skip("needs the three SO-100 datasets in the Hugging Face cache")
    idx = robot.embed(THREE, "meancolor")
    frames = sum(s["frames"] for s in idx.stats.values())
    wall = sum(s["wall_s"] for s in idx.stats.values())
    t = _plain(idx.table)
    key = list(zip(t["dataset"].to_pylist(), t["episode"].to_pylist()))
    eps = list(dict.fromkeys(key))
    task = dict(zip(key, zip(t["dataset"].to_pylist(), t["task"].to_pylist())))
    precision, chance = [], []
    for d, e in eps:
        same = sum(1 for k in eps if task[k] == task[(d, e)]) - 1
        hits = idx.search(like=(d, e), k=same)
        got = sum(1 for k in zip(hits["dataset"].to_pylist(), hits["episode"].to_pylist()) if task[k] == task[(d, e)])
        precision.append(got / same)
        chance.append(same / (len(eps) - 1))
    r, c = float(np.mean(precision)), float(np.mean(chance))
    print(f"meancolor over {len(eps)} SO-100 episodes: R-precision {r:.3f}, chance {c:.3f}; {frames} frames in {wall:.2f} s "
          f"({frames / wall:.0f} frames/s)")
    assert r > c + 0.05, (r, c)


# ---- Python plugins through the pipeline -------------------------------------------------------------------------------

class _Recorder:
    """A Python embedder computing meancolor's vector; records what it was handed."""
    kind, version, abi, model_id, dim, normalized = "embedder", "0.1", 1, "test/meancolor-py@1", 48, True

    def __init__(self, name, caps):
        self.name, self.caps, self.seen = name, frozenset(caps), []

    def embed_frames(self, frames):
        if hasattr(frames, "__cuda_array_interface__") and not isinstance(frames, np.ndarray):
            a = frames.__cuda_array_interface__
            host = _device_to_host(a["data"][0], int(np.prod(a["shape"]))).reshape(a["shape"])
            self.seen.append(("device", a["shape"], a["data"][0]))
            return meancolor_numpy(host)
        self.seen.append(("host", frames.shape, None))
        return meancolor_numpy(np.asarray(frames))

    def embed_text(self, texts):
        raise NotImplementedError


def _device_to_host(ptr: int, nbytes: int) -> np.ndarray:
    """Copy device memory (the engine's frames, in device 0's primary context) to the host with the CUDA driver API."""
    cu = C.CDLL("libcuda.so.1")
    assert cu.cuInit(0) == 0
    ctx = C.c_void_p()
    assert cu.cuDevicePrimaryCtxRetain(C.byref(ctx), 0) == 0
    assert cu.cuCtxPushCurrent_v2(ctx) == 0
    out = np.empty(nbytes, np.uint8)
    rc = cu.cuMemcpyDtoH_v2(out.ctypes.data_as(C.c_void_p), C.c_uint64(ptr), C.c_size_t(nbytes))
    cu.cuCtxPopCurrent_v2(C.byref(C.c_void_p()))
    cu.cuDevicePrimaryCtxRelease_v2(0)
    assert rc == 0, rc
    return out


def test_device_frames_go_to_a_device_input_plugin_and_host_frames_to_others(robot):
    ds = robot.open(SO100)
    dev = robot.plugins.register(_Recorder("f239_device_reader", {"device_input"}))
    host = robot.plugins.register(_Recorder("f239_host_reader", {"host_input"}))
    a = ds.embed(dev, episodes=[0, 1], batch=8)
    b = ds.embed(host, episodes=[0, 1], batch=8)
    assert a.stats[SO100]["on_device"] is True and b.stats[SO100]["on_device"] is False
    assert {s[0] for s in dev.seen} == {"device"} and {s[0] for s in host.seen} == {"host"}
    assert all(s[2] for s in dev.seen)                                       # a device address, read in place
    assert np.array_equal(_vectors(a.table), _vectors(b.table))
    ref = ds.embed("meancolor", episodes=[0, 1])
    assert np.abs(_vectors(a.table) - _vectors(ref.table)).max() <= 2e-7
    with pytest.raises(robot.PluginError, match="device frames only"):
        ds.embed(dev, episodes=[0], device="cpu")
    with pytest.raises(robot.PluginError, match="host frames only"):
        ds.embed("meancolor", episodes=[0], device="cuda")


class _Bad(_Recorder):
    def __init__(self, name, mode):
        super().__init__(name, {"host_input"})
        self.mode = mode

    def embed_frames(self, frames):
        v = meancolor_numpy(np.asarray(frames))
        if self.mode == "wide":
            return np.c_[v, v[:, :1]]
        if self.mode == "nan":
            v[-1, 3] = np.nan
        if self.mode == "long":
            v *= 1.5
        if self.mode == "raises":
            raise RuntimeError("the model ran out of memory")
        return v


@pytest.mark.parametrize("mode, says", [("wide", "shape"), ("nan", "NaN"), ("long", "length^2"), ("raises", "out of memory")])
def test_a_misbehaving_python_plugin_is_refused_by_name(robot, mode, says):
    ds = robot.open(SO100)
    bad = robot.plugins.register(_Bad(f"f239_bad_{mode}", mode))
    idx = ds.embed("meancolor", episodes=[0])
    n = len(idx)
    with pytest.raises(robot.PluginError) as e:
        ds.embed(bad, episodes=[1, 2], into=None)
    assert f"f239_bad_{mode}" in str(e.value) and says in str(e.value), str(e.value)
    with pytest.raises(robot.EmbedderMismatch):                 # another model into meancolor's index: refused, nothing added
        ds.embed(bad, episodes=[1], into=idx)
    assert len(idx) == n


# ---- options -----------------------------------------------------------------------------------------------------------

def test_options_and_their_refusals(robot):
    ds = robot.open(SO100)
    tasks = ds.sql("SELECT episode_index, task FROM episodes ORDER BY episode_index").to_pydict()
    first = {}
    for e, t in zip(tasks["episode_index"], tasks["task"]):
        first.setdefault(t, e)
    one = ds.embed("meancolor", per_task=1)
    assert sorted(set(_plain(one.table)["episode"].to_pylist())) == sorted(first.values())
    half = ds.embed("meancolor", episodes=ds.sql("SELECT episode_index FROM episodes WHERE episode_index < 3"), fps=0.5)
    assert set(_plain(half.table)["episode"].to_pylist()) == {0, 1, 2}
    assert all(t * 2 == int(t * 2) for t in _plain(half.table)["t"].to_pylist())
    batches = ds.embed("meancolor", episodes=[0, 1], batch=3)
    assert batches.stats[SO100]["batches"] == -(-len(batches) // 3)
    for kw, err, says in [({"fps": 0}, robot.ArgError, "fps"), ({"fps": -2}, robot.ArgError, "fps"),
                          ({"batch": 0}, robot.ArgError, "batch"), ({"episodes": [12345]}, robot.ArgError, "12345"),
                          ({"episodes": [1, 1]}, robot.ArgError, "twice"), ({"camera": "nope"}, robot.ArgError, "nope"),
                          ({"episodes": []}, robot.ArgError, "empty")]:
        with pytest.raises(err, match=says):
            ds.embed("meancolor", **kw)
    from omxcore.robot.errors import PluginNotFoundError
    with pytest.raises(PluginNotFoundError):
        ds.embed("no_such_embedder")


def test_a_small_gpu_budget_cuts_the_batches_and_keeps_the_rows(robot):
    """With MXFRAME_GPU_MEM_BUDGET at ~20 frames, a batch of 256 is cut to fit (same rows); below one frame it is OMX_E_BUDGET."""
    code = """
import json, sys, numpy as np, omxcore.robot as robot
ds = robot.open("lerobot/svla_so100_pickplace")
try:
    idx = ds.embed("meancolor", episodes=[0, 1, 2])
    t = idx.table
    print(json.dumps({"n": len(idx), "batches": idx.stats["lerobot/svla_so100_pickplace"]["batches"],
                      "v": np.asarray(t["vector"].combine_chunks().values).tolist()}))
except robot.BudgetError as e:
    print(json.dumps({"budget": str(e)}))
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([_shim_path(), os.environ.get("PYTHONPATH", "")]))
    frame = 3 * 480 * 640
    small = subprocess.run([sys.executable, "-c", code], env=dict(env, MXFRAME_GPU_MEM_BUDGET=str(int(frame * 20 / 0.9))),
                           capture_output=True, text=True, timeout=600)
    assert small.returncode == 0, small.stderr[-3000:]
    got = json.loads(small.stdout.strip().splitlines()[-1])
    ds = robot.open(SO100)
    want = ds.embed("meancolor", episodes=[0, 1, 2])
    assert got["n"] == len(want) and got["batches"] > want.stats[SO100]["batches"]
    assert np.array_equal(np.asarray(got["v"], np.float32), _vectors(want.table).reshape(-1))
    tiny = subprocess.run([sys.executable, "-c", code], env=dict(env, MXFRAME_GPU_MEM_BUDGET="100000"), capture_output=True,
                          text=True, timeout=600)
    assert tiny.returncode == 0, tiny.stderr[-3000:]
    assert "one frame" in json.loads(tiny.stdout.strip().splitlines()[-1])["budget"]


def test_robot_embed_takes_a_reference_dataset_and_keeps_the_f230_form(robot):
    import warnings
    from omxcore.robot._ref.dataset import open_lerobot
    ref = open_lerobot(SO100)
    idx = robot.embed(ref, "meancolor", episodes=[0, 1])               # the same folder, natively, under the repo id
    assert list(idx.stats) == [SO100] and len(idx) == idx.stats[SO100]["frames"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            robot.embed(ref, [0], fps=0.5, log=None)                   # F-230's form: the default plugin (its model: robotics env)
        except (robot.PluginError, ImportError):
            pass
    assert any(issubclass(x.category, DeprecationWarning) and "robot.embed(datasets, embedder)" in str(x.message) for x in w)


# ---- F-239b: no GPU (dav1d), the shared call guard, threads on one Dataset ---------------------------------------------

@pytest.fixture(scope="module")
def dav1d(robot):
    r = subprocess.run(["bash", str(ROOT / "plugins/dav1d/build.sh")], capture_output=True, text=True)
    if r.returncode != 0 and "dav1d/dav1d.h" in r.stderr:
        pytest.skip("libdav1d's headers are not installed (dav1d/dav1d.h)")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def _first_three(path) -> pa.Table:
    t = pq.read_table(path)
    return t.filter(pc.is_in(t["episode"], pa.array([0, 1, 2], t["episode"].type)))


def _py(code: str, env: dict | None = None, timeout: int = 600):
    e = dict(os.environ, **(env or {}))
    e["PYTHONPATH"] = os.pathsep.join([_shim_path(), e.get("PYTHONPATH", "")])
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=e, capture_output=True, text=True, timeout=timeout)


def test_embed_without_a_gpu_runs_through_dav1d_from_c_python_and_mx(robot, c_exe, c_index, dav1d, tmp_path):
    """CUDA_VISIBLE_DEVICES="": embed decodes through dav1d on the CPU (no NVDEC check in front of it) and makes the GPU's rows
    bit for bit, from C (a zeroed options struct), Python and mx; device frames are NoGPUError."""
    from mx_oracle import mx_binary
    want = _first_three(c_index)
    hidden = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    c_out = tmp_path / "c_cpu.parquet"
    r = subprocess.run([str(c_exe), str(so100_root()), SO100, str(c_out), "cpu"], capture_output=True, text=True, timeout=600,
                       env=hidden)
    assert r.returncode == 0 and r.stderr == "", r.stdout[-4000:] + r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1].startswith("ok "), r.stdout
    _same_tables(pq.read_table(c_out), want)
    py_out = tmp_path / "py_cpu.parquet"
    r = _py(f"""
import json, numpy as np, omxcore.robot as robot
from omxcore.robot import _lib
class DevOnly:
    kind, name, version, abi, caps, model_id, dim, normalized = "embedder", "f239b_dev_only", "0.1", 1, {{"device_input"}}, "t/d@1", 4, True
    def embed_frames(self, frames):
        return np.tile(np.array([1, 0, 0, 0], np.float32), (frames.shape[0], 1))
    def embed_text(self, texts):
        raise NotImplementedError
ds = robot.open({SO100!r})
idx = ds.embed("meancolor", episodes=[0, 1, 2])
idx.save({str(py_out)!r})
out = {{"gpu": _lib.gpu_available(), "on_device": idx.stats[{SO100!r}]["on_device"]}}
robot.plugins.register(DevOnly := DevOnly())
for key, kw in (("cuda", {{"device": "cuda"}}), ("dev_only", {{}})):
    try:
        ds.embed(DevOnly, episodes=[0], **kw)
        out[key] = None
    except robot.NoGPUError as e:
        out[key] = str(e)
print(json.dumps(out))
""", env={"CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["gpu"] is False and got["on_device"] is False, got
    assert got["cuda"] and "needs a GPU" in got["cuda"] and got["dev_only"] and "device frames only" in got["dev_only"], got
    _same_tables(pq.read_table(py_out), want)
    mx_out = tmp_path / "mx_cpu.parquet"
    p = subprocess.run([str(mx_binary()), "robot", "embed", SO100, "--embedder", "meancolor", "--episodes", "0,1,2", "--out", str(mx_out),
                        "--json"], capture_output=True, text=True, timeout=600, env=hidden)
    assert p.returncode == 0 and p.stderr == "", p.stdout + p.stderr
    _same_tables(pq.read_table(mx_out), want)


COUNTER_PLUGIN = r"""
#define _POSIX_C_SOURCE 199309L
#include <stdatomic.h>
#include <time.h>
#include "omxcore_robot.h"
/* two embedders over one counter of calls inside embed_frames at once: `f239b_counter` (not thread safe: the engine and Python
   take its call guard) and `f239b_counter_ts` (declares OMX_CAP_THREAD_SAFE: nobody does, the control) */
static atomic_long active[2], overlaps[2], calls[2];
static int ids[2] = { 0, 1 };
__attribute__((visibility("default"))) long counter_overlaps(int k) { return atomic_load(&overlaps[k]); }
__attribute__((visibility("default"))) long counter_calls(int k) { return atomic_load(&calls[k]); }
static omx_status frames(void *self, const omx_frames_view *f, float *out) {
    int k = *(const int *)self;
    if (atomic_fetch_add(&active[k], 1) > 0) atomic_fetch_add(&overlaps[k], 1);
    atomic_fetch_add(&calls[k], 1);
    struct timespec ts = { 0, 2000000 };
    nanosleep(&ts, NULL);
    for (int64_t i = 0; i < f->n; i++)
        for (int j = 0; j < 4; j++) out[i * 4 + j] = j == 0 ? 1.0f : 0.0f;
    atomic_fetch_sub(&active[k], 1);
    return OMX_OK;
}
static const omx_embedder e[2] = {
    { .base = { .size = sizeof(omx_embedder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_EMBEDDER, .name = "f239b_counter",
                .version = "1", .caps = OMX_CAP_HOST_INPUT, .self = &ids[0] },
      .info = { .model_id = "test/counter@1", .dim = 4, .normalized = 1 }, .embed_frames = frames },
    { .base = { .size = sizeof(omx_embedder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_EMBEDDER, .name = "f239b_counter_ts",
                .version = "1", .caps = OMX_CAP_HOST_INPUT | OMX_CAP_THREAD_SAFE, .self = &ids[1] },
      .info = { .model_id = "test/counter@1", .dim = 4, .normalized = 1 }, .embed_frames = frames },
};
__attribute__((visibility("default"))) const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count) {
    static const omx_plugin *out[2] = { &e[0].base, &e[1].base };
    if (host_abi != OMX_PLUGIN_ABI_VERSION) { *count = 0; return NULL; }
    *count = 2;
    return out;
}
"""


def test_python_and_engine_calls_into_one_plugin_never_overlap(robot, tmp_path):
    """D-W238-12: NativePlugin.lock() is the engine's own call guard (omx_plugin_call_begin), so a Python embed_frames loop and
    ds.embed on the same plugin from two threads never run inside it at once; the thread-safe twin (no guard) does overlap."""
    import threading
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no system C compiler")
    src, so = tmp_path / "counter.c", tmp_path / "libf239b_counter.so"
    src.write_text(COUNTER_PLUGIN)
    r = subprocess.run([cc, "-std=c11", "-O1", "-fPIC", "-shared", "-Wall", "-Werror", "-I", str(ROOT / "include"), str(src), "-o",
                        str(so)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    so.chmod(0o755)
    robot.plugins.load_library(str(so))
    lib = C.CDLL(str(so))                                    # the same library the engine opened (one instance)
    lib.counter_overlaps.restype = lib.counter_calls.restype = C.c_long
    frames = np.zeros((2, 3, 48, 64), np.uint8)
    ds = robot.open(SO100)
    for k, name in enumerate(["f239b_counter", "f239b_counter_ts"]):
        p = robot.plugins.get("embedder", name)
        assert isinstance(p, robot.plugins.NativePlugin) and ("thread_safe" in p.caps) == (k == 1)
        stop, errors = threading.Event(), []

        def python_loop():
            try:
                while not stop.is_set():
                    assert np.array_equal(p.embed_frames(frames)[:, 0], [1, 1])
            except BaseException as e:                       # noqa: BLE001
                errors.append(e)

        t = threading.Thread(target=python_loop)
        t.start()
        try:
            for _ in range(3):
                idx = ds.embed(p, episodes=[0, 1], batch=1)  # one engine call a frame
                assert len(idx) > 0
        finally:
            stop.set()
            t.join()
        assert not errors, errors
        engine_calls = lib.counter_calls(k)
        assert engine_calls > 30, engine_calls
        if k == 0:
            assert lib.counter_overlaps(0) == 0, lib.counter_overlaps(0)
        else:
            assert lib.counter_overlaps(1) > 0                # the control: without the guard the two do overlap


def test_threads_share_one_dataset(robot):
    """Eight threads calling ds.embed / ds.decode on one Dataset get the answers one thread gets (the C handle takes turns), and
    close() during their calls waits for the call in flight: later calls raise ClosedError, nothing crashes (in a subprocess)."""
    r = _py(f"""
import json, threading, numpy as np, omxcore.robot as robot
ds = robot.open({SO100!r})
want_v = {{e: np.asarray(ds.embed("meancolor", episodes=[e]).table["vector"].combine_chunks().values) for e in range(8)}}
want_f = {{e: ds.decode(e, [0.5, 1.5], device="cpu").numpy() for e in range(8)}}
bad, closed = [], []
def work(e):
    for _ in range(3):
        v = np.asarray(ds.embed("meancolor", episodes=[e]).table["vector"].combine_chunks().values)
        f = ds.decode(e, [0.5, 1.5], device="cpu").numpy()
        if not (np.array_equal(v, want_v[e]) and np.array_equal(f, want_f[e])):
            bad.append(e)
ts = [threading.Thread(target=work, args=(e,)) for e in range(8)]
[t.start() for t in ts]
[t.join() for t in ts]
def until_closed(e):
    try:
        for _ in range(50):
            ds.decode(e, [0.5], device="cpu")
            ds.embed("meancolor", episodes=[e])
    except robot.ClosedError:
        closed.append(e)
ts = [threading.Thread(target=until_closed, args=(e,)) for e in range(8)]
[t.start() for t in ts]
import time; time.sleep(0.5)
ds.close()
[t.join() for t in ts]
print(json.dumps({{"bad": bad, "closed": sorted(closed)}}))
""")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got == {"bad": [], "closed": list(range(8))}, got


def test_robot_embed_refuses_a_dataset_named_twice(robot):
    from mx_oracle import mx_binary
    with pytest.raises(robot.ArgError, match="named twice"):
        robot.embed([SO100, SO100], "meancolor", episodes=[0])
    p = subprocess.run([str(mx_binary()), "robot", "embed", SO100, SO100, "--embedder", "meancolor", "--episodes", "0", "--out",
                        "/nonexistent/x.parquet", "--json"], capture_output=True, text=True, timeout=300)
    assert p.returncode == 2 and "named twice" in json.loads(p.stdout)["error"]["message"], p.stdout + p.stderr


def test_a_dataset_without_a_camera_is_an_arg_error(robot, tmp_path):
    """`camera or cameras[0]` on a dataset with no video feature was an IndexError; embed and decode say ArgError."""
    src = so100_root()
    root = tmp_path / "no_video"
    shutil.copytree(src / "meta", root / "meta")
    shutil.copytree(src / "data", root / "data")
    info = json.loads((root / "meta" / "info.json").read_text())
    info["features"] = {k: v for k, v in info["features"].items() if v.get("dtype") != "video"}
    info.pop("video_path", None)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    ds = robot.open(root)
    assert ds.cameras == []
    with pytest.raises(robot.ArgError, match="no camera"):
        ds.embed("meancolor", episodes=[0])
    with pytest.raises(robot.ArgError, match="no camera"):
        ds.decode(0, [0.0])
