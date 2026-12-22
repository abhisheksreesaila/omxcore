"""F-236: the Python entry point (docs/design/robot-api.md 1.1-1.3): `robot.open` over the native library, `Frames`, the
deprecated names, and the quick start of the package docstring.

- `import omxcore.robot` with torch, torchcodec and duckdb blocked works, and `robot.open(...).sql(...)` runs;
- the quick start in `omxcore.robot.__doc__` runs as written from a fresh interpreter;
- open: a folder, a cached repo id, a repo id downloaded through huggingface_hub (faked), and the refusals;
- every Dataset verb equals the reference (tests/reference/robot_ref/, the oracle) where both exist: tables, describe on the four cached datasets,
  episode(e), decode (to the native path bit for bit, to torchcodec within 3/255), search (like / vector / where / units);
- `Frames`: torch.from_dlpack and __cuda_array_interface__ share the engine's device pointer; the memory outlives close()
  while a tensor holds it; numpy() copies;
- the deprecated names warn, keep their old types and run the native verbs (F-243); `omxcore.robot.native` is `omxcore.robot._lib`.
F-236c (the first five minutes): the quick start through `pixi run` in both environments with no PYTHONPATH (the activation
shim), no traceback at exit when a tensor outlives closed Frames, repr and errors naming `org/name`, `dir(robot)` and every
error class, sql() TEXT as plain strings, decode(episode) as the whole episode (or at fps=), export refusals like the engine's.
Runs in both environments: the torch parts skip in the default one (`pixi run test`), all run in robotics.
"""
import importlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

import real_hub_path  # noqa: F401  (before huggingface_hub)
from capi_common import ROOT, build_lib, so100_root

SO100 = "lerobot/svla_so100_pickplace"
FOUR = [SO100, "lerobot/svla_so100_sorting", "lerobot/svla_so100_stacking", "lerobot/libero"]
INDEX = ROOT / "build" / "robotics" / "index.parquet"


def _shim_path() -> str:
    import omxcore
    return str(Path(omxcore.__file__).parent.parent)


def _run(code: str, cwd=ROOT, env=None, timeout=600):
    e = dict(os.environ, **(env or {}))
    e["PYTHONPATH"] = os.pathsep.join([_shim_path(), e.get("PYTHONPATH", "")])
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, env=e, capture_output=True, text=True, timeout=timeout)


@pytest.fixture(scope="module")
def robot():
    build_lib()
    import omxcore.robot as r
    return r


@pytest.fixture(scope="module")
def ds(robot):
    if so100_root() is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    d = robot.open(SO100)
    yield d
    d.close()


def _nvdec(robot):
    from omxcore.robot import _lib
    if not _lib.nvdec_available():
        pytest.skip("no NVDEC")


def _ref(repo):
    from robot_ref.dataset import open_lerobot
    try:
        return open_lerobot(repo)
    except Exception as e:                         # not downloaded and no network
        pytest.skip(f"{repo}: {e}")


# ---- the import and the quick start ----------------------------------------------------------------------------------

BLOCK = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "torchcodec", "duckdb"):
            raise ImportError(f"blocked: {name}")
sys.meta_path.insert(0, Block())
"""


def test_import_with_torch_torchcodec_duckdb_blocked(robot):
    root = so100_root()
    code = BLOCK + f"""
import omxcore.robot as robot
assert not {{"torch", "torchcodec", "duckdb"}} & set(sys.modules), sorted(sys.modules)
ds = robot.open({str(root)!r}) if {root is not None} else None
if ds is not None:
    t = ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task")
    print(t.num_rows, t.column("n").to_pylist(), ds.episodes.num_rows)
import omxcore.robot.errors, omxcore.robot.hub, omxcore.robot.pixels, omxcore.robot.index, omxcore.robot._lib
assert not {{"torch", "torchcodec", "duckdb"}} & set(sys.modules)
print("ok")
"""
    r = _run(code)
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout.strip().endswith("ok")
    if root is not None:
        assert r.stdout.splitlines()[0] == "1 [50] 50"


def _quickstart(robot) -> str:
    doc = robot.__doc__
    a = doc.index("```python\n") + len("```python\n")
    return doc[a:doc.index("```", a)]


def test_quick_start_is_ten_lines(robot):
    lines = [x for x in _quickstart(robot).splitlines() if x.strip()]
    assert len(lines) <= 10 and lines[0] == "import omxcore.robot as robot"


def test_quick_start_runs_from_a_fresh_interpreter(robot, tmp_path):
    if so100_root() is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    _nvdec(robot)
    r = _run(_quickstart(robot), cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    _quickstart_output_is_right(r, tmp_path)


def _quickstart_output_is_right(r, tmp_path):
    out = r.stdout.splitlines()
    assert out[0].startswith("<Dataset lerobot/svla_so100_pickplace: so100, 30 fps, 50 episodes, 19631 frames")
    assert "task: string" in out and 'task: [["Pick up the cube and place it in the box."]]' in out   # prints as text
    assert any(x.startswith("(4, 3, 480, 640) ") for x in out)
    assert "(70, 3, 480, 640)" in out                    # episode 3: 416 frames at 30 fps (13.87 s), every 0.2 s
    info = json.loads((tmp_path / "out" / "picked" / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 2
    assert "Warning" not in r.stderr, r.stderr                                 # no deprecation noise from the new names


@pytest.mark.parametrize("env", ["default", "robotics"])
def test_quick_start_runs_in_both_pixi_envs(robot, tmp_path, env):
    """`pixi run [-e robotics] python` with no PYTHONPATH imports this checkout's package (scripts/activate_shim.sh, pixi
    activation): before F-236c `import omxcore.robot` failed in the robotics environment."""
    import shutil
    if shutil.which("pixi") is None:
        pytest.skip("no pixi")
    if so100_root() is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    _nvdec(robot)
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PIXI_ENVIRONMENT_NAME", "PIXI_PROJECT_ROOT",
                                                          "CONDA_PREFIX", "PIXI_IN_SHELL")}
    code = "import omxcore.robot as _r; print(_r.__file__)\n" + _quickstart(robot)
    r = subprocess.run(["pixi", "run", "--manifest-path", str(ROOT / "pixi.toml"), "-e", env, "python", "-c", code],
                       cwd=tmp_path, env=e, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    first, rest = r.stdout.split("\n", 1)
    assert Path(first).resolve() == (ROOT / "python" / "omxcore" / "robot" / "__init__.py").resolve()        # this checkout, not another one
    r.stdout = rest
    _quickstart_output_is_right(r, tmp_path)


# ---- open ------------------------------------------------------------------------------------------------------------

def test_open_folder_and_repo_id_are_the_same_dataset(robot, ds):
    with robot.open(ds.root) as by_folder:               # a snapshot folder goes by its repo id, not its commit hash (F-236c)
        assert by_folder.root == ds.root and by_folder.repo == SO100 and repr(by_folder).startswith(f"<Dataset {SO100}: ")
        assert by_folder.episodes.num_rows == ds.episodes.num_rows == 50
    assert ds.repo == SO100 and ds.reader == "lerobot"
    assert ds.device in ("cpu", "cuda:0")


def test_open_a_repo_id_not_cached(robot, ds, monkeypatch):
    from omxcore.robot import hub
    absent = "lerobot/omxcore_test_not_cached"           # the real cache stays set: the engine trusts only its blob store
    assert hub.cached(absent) is None and hub.cached(SO100) == ds.root
    with pytest.raises(robot.FileError, match="not in the Hugging Face cache") as e:
        robot.open(absent, download=False)
    assert f"huggingface-cli download --repo-type dataset {absent}" in e.value.hint
    calls = []
    import huggingface_hub

    def fake(repo_id, repo_type, revision, allow_patterns):
        calls.append((repo_id, repo_type, revision, tuple(allow_patterns)))
        return str(ds.root)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    with robot.open(absent, revision="v3.0") as got:
        assert got.repo == absent and got.root == ds.root and got.episodes.num_rows == 50
    assert calls == [(absent, "dataset", "v3.0", ("meta/**", "data/**", "videos/**"))]
    with robot.open(SO100) as cached:                     # a cached id never asks the hub
        assert cached.root == ds.root and len(calls) == 1

    def offline(*a, **kw):
        raise OSError("we are offline")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    with pytest.raises(robot.FileError, match="could not download .*we are offline"):
        robot.open(absent)


def test_open_refusals(robot, ds, tmp_path):
    with pytest.raises(robot.FileError, match="is not a folder"):
        robot.open(tmp_path / "missing" / "deeper")
    with pytest.raises(FileNotFoundError, match="has no meta/info.json"):
        robot.open(tmp_path)
    with pytest.raises(robot.PluginError, match="no reader `hdf5`"):
        robot.open(ds.root, reader="hdf5")
    with pytest.raises(robot.ArgError, match="device `tpu`"):
        robot.open(ds.root, device="tpu")
    with pytest.raises(robot.UnsupportedError, match="first GPU only"):
        robot.open(ds.root, device="cuda:3")
    with pytest.raises(robot.ArgError, match="gpu_budget"):
        robot.open(ds.root, gpu_budget="lots")
    assert robot.open(ds.root, device="cpu").device == "cpu"


def test_gpu_budget_sizes(monkeypatch):
    from omxcore.robot.dataset import parse_budget
    assert parse_budget(4096) == 4096
    assert parse_budget("4G") == 4 << 30 and parse_budget("512M") == 512 << 20 and parse_budget("1.5GiB") == 3 << 29
    monkeypatch.delenv("OMXCORE_GPU_BUDGET", raising=False)
    assert parse_budget(None) is None
    monkeypatch.setenv("OMXCORE_GPU_BUDGET", "2k")
    assert parse_budget(None) == 2048
    with pytest.raises(ValueError):
        parse_budget(0)


# ---- tables, sql, describe, episode ----------------------------------------------------------------------------------

def test_tables_equal_the_reference(robot, ds):
    ref = _ref(SO100)
    assert ds.episodes is ds.episodes                                        # cached
    for c in ("episode_index", "length", "dataset_from_index", "seconds"):
        assert ds.episodes.column(c).to_pylist() == ref.episodes.column(c).to_pylist(), c
    assert ds.episodes.column("task").to_pylist() == ref.episodes.column("task").to_pylist()
    for c in ("index", "episode_index", "frame_index", "timestamp", "observation.images.top.ts"):
        assert ds.frames.column(c).to_pylist() == ref.frames.column(c).to_pylist(), c
    assert dict(zip(ds.tasks.column("task_index").to_pylist(), ds.tasks.column("task").to_pylist())) == ref.tasks
    assert ds.table("episodes") is ds.episodes
    assert (ds.robot, ds.fps, ds.cameras) == (ref.robot, ref.fps, ref.cameras)
    assert ds.info == ref.info
    e = ds.episode(17)
    want = ref.episode(17)
    assert {k: e[k] for k in want if k != "tasks"} == {k: want[k] for k in want if k != "tasks"}
    with pytest.raises(KeyError):
        ds.episode(999)


def test_sql_binds_vectors_in_order(robot, ds):
    q = np.asarray(ds.frames.column("observation.state").combine_chunks().flatten(), np.float32).reshape(-1, 6)[1234]
    got = ds.sql('SELECT "index", dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 5', q)
    want = ds.native.sql('SELECT "index", dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 5', [q])
    assert got.equals(want) and got.num_rows == 5
    st = np.asarray(ds.frames.column("observation.state").combine_chunks().flatten(), np.float32).reshape(-1, 6)
    order = np.lexsort((np.arange(len(st)), -(st @ q)))[:5]                 # the engine's order: score, then the lower row
    assert got.column("index").to_pylist() == np.asarray(ds.frames.column("index"))[order].tolist()
    with pytest.raises(robot.ArgError, match="parameter 1 has no value"):
        ds.sql('SELECT "index", dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 5')
    with pytest.raises(robot.ArgError):
        ds.sql("SELECT nope FROM episodes")


@pytest.mark.parametrize("repo", FOUR)
def test_describe_equals_the_reference(robot, repo):
    from robot_ref.dataset import describe
    ref = _ref(repo)
    want = describe(ref)
    with robot.open(repo) as d:
        got = d.describe()
        assert {k: got[k] for k in want} == want
        assert (got["root"], got["reader"]) == (str(ref.root), "lerobot")
        assert repr(d).startswith(f"<Dataset {repo}: {want['robot']}, {want['fps']:g} fps, {want['episodes']} episodes")


# ---- decode and Frames -----------------------------------------------------------------------------------------------

def test_decode_forms_equal_the_native_path(robot, ds):
    _nvdec(robot)
    cam = ds.cameras[1]
    native = ds.native.frames_at([(3, 0.0), (3, 0.5), (7, 2.0)], cam)
    with ds.decode(3, [0.0, 0.5], camera=cam, device="cpu") as a:
        assert a.device == "cpu" and a.shape == (2, 3, 480, 640) and np.array_equal(a.numpy(), native[:2])
    with ds.decode([3, 3, 7], [0.0, 0.5, 2.0], camera=cam) as b, ds.decode([(3, 0.0), (3, 0.5), (7, 2.0)], camera=cam) as c:
        assert np.array_equal(b.numpy(), native) and np.array_equal(np.asarray(c), native)
    rows = ds.sql("SELECT episode_index, timestamp FROM frames WHERE episode_index = 7 AND frame_index % 60 = 0 "
                  "ORDER BY frame_index")
    with ds.decode(rows) as d:
        want = ds.native.frames_at(list(zip(rows.column("episode_index").to_pylist(),
                                            pc.cast(rows.column("timestamp"), pa.float64()).to_pylist())))
        assert len(d) == rows.num_rows and np.array_equal(d.numpy(), want)
    with ds.decode(3, [1e6]) as e:                                           # times clamp into the episode
        assert e.shape[0] == 1


def test_decode_equals_the_reference_decoder(robot, ds):
    torch = pytest.importorskip("torch")
    _nvdec(robot)
    from robot_ref.decode import frames as ref_frames
    ref = _ref(SO100)
    got = ds.decode(17, [0.5, 1.7, 3.0]).numpy()
    want = ref_frames(ref, 17, [0.5, 1.7, 3.0]).cpu().numpy()
    mad = np.abs(got.astype(np.int16) - want.astype(np.int16)).mean(axis=(1, 2, 3))
    assert (mad <= 3.0).all(), mad


def test_decode_refusals(robot, ds, monkeypatch):
    with pytest.raises(robot.ArgError, match="no camera"):
        ds.decode(3, [0.0], camera="observation.images.side")
    with pytest.raises(robot.ArgError, match="2 episodes but 3 times"):
        ds.decode([3, 4], [0.0, 1.0, 2.0])
    with pytest.raises(robot.ArgError, match=r"episodes=3.7 \(float\) is not one of the accepted forms") as e:
        ds.decode(3.7, [0.0])                                                # F-236c: was a TypeError from list(3.7)
    assert all(f in str(e.value) for f in ("decode(3)", "decode(3, fps=5)", "decode(3, [0.0, 0.5])", "decode(table)"))
    with pytest.raises(robot.ArgError, match=r"episode 3.7 \(float\) is not an episode index"):
        ds.decode([3.7], [0.0])                                              # never truncated to episode 3
    with pytest.raises(robot.ArgError, match="accepted forms"):
        ds.decode("3", [0.0])
    with pytest.raises(robot.ArgError, match="without times"):
        ds.decode([3, 7])
    with pytest.raises(robot.ArgError, match="fps= samples a whole episode"):
        ds.decode(3, [0.0], fps=5)
    for bad in (0, -1, 31, float("nan"), "5"):
        with pytest.raises(robot.ArgError, match="at most the dataset's 30"):
            ds.decode(3, fps=bad)
    with pytest.raises(robot.ArgError, match=f"dataset `{SO100}` has no episode 999"):
        ds.decode(999)
    with pytest.raises(robot.ArgError, match="no frames"):
        ds.decode(3, [])
    with pytest.raises(robot.ArgError, match="needs columns episode_index and timestamp"):
        ds.decode(ds.sql("SELECT episode_index FROM episodes"))
    with pytest.raises(robot.PluginError, match="no decoder `no_such_decoder`") as e:
        ds.decode(3, [0.0], decoder="no_such_decoder")
    assert "plugins/dav1d" in e.value.hint
    # F-240: without NVDEC the decode runs on a CPU decoder plugin (dav1d) when one is registered; with none at all it is
    # NoGPUError naming plugins/dav1d (tests/test_robot_decoders.py: test_python_decode_without_a_gpu and
    # test_no_decoder_at_all_is_no_gpu_with_the_hint, with the GPU hidden and an installed library without plugins)


def test_decode_a_whole_episode(robot, ds):
    """decode(episode) with no times is every frame of it, as LeRobotDataset / torchcodec users expect (F-236c): the frames
    at the frames table's timestamps; fps= samples it every 1 / fps seconds."""
    _nvdec(robot)
    rows = ds.sql("SELECT episode_index, timestamp FROM frames WHERE episode_index = 3 ORDER BY frame_index")
    with ds.decode(3, device="cpu") as every, ds.decode(rows, device="cpu") as want:
        assert every.shape == (ds.episode(3)["length"], 3, 480, 640) == (416, 3, 480, 640)
        assert np.array_equal(every.numpy(), want.numpy())
        with ds.decode(3, fps=5, device="cpu") as five:
            assert five.shape[0] == 70                                       # 416 frames at 30 fps = 13.87 s: 0 .. 13.8 s
            assert np.array_equal(five.numpy(), every.numpy()[::6])          # k / 5 s is frame 6k
        with ds.decode(3, fps=30, device="cpu") as all30:
            assert np.array_equal(all30.numpy(), every.numpy())
    with ds.decode(np.int64(3), fps=1) as one:                                # the dataset's device
        assert one.shape[0] == 14


def test_decode_over_the_host_budget(robot, ds, monkeypatch):
    """A decode to the host that would not fit the memory available now is a BudgetError before any work, with the numbers
    (a whole episode of a long, high-resolution camera can be gigabytes)."""
    from omxcore.robot import dataset
    per = 3 * 480 * 640
    monkeypatch.setattr(dataset, "_host_available", lambda: int(100 * per / 0.9) + 10)
    with pytest.raises(robot.BudgetError, match="need .* bytes of host memory") as e:
        ds.decode(3, device="cpu")
    assert (e.value.needed, e.value.max_frames) == (416 * per, 100) and "fps=" in e.value.hint
    monkeypatch.setattr(dataset, "_host_available", lambda: None)            # the OS does not say: no check
    _nvdec(robot)
    with ds.decode(3, [0.0], device="cpu") as f:
        assert len(f) == 1


def test_device_frames_to_numpy_checks_the_host_budget(robot, ds, monkeypatch):
    """F-236c review: `decode(..., device="cuda").numpy()` copies to the host and had no host-memory check."""
    _nvdec(robot)
    from omxcore.robot import _lib, dataset
    if not _lib.gpu_available():
        pytest.skip("no GPU")
    per = 3 * 480 * 640
    with ds.decode(3, [0.0, 0.5, 1.0], device="cuda") as px:
        monkeypatch.setattr(dataset, "_host_available", lambda: int(2 * per / 0.9) + 10)
        with pytest.raises(robot.BudgetError, match="host memory") as e:
            px.numpy()
        assert (e.value.needed, e.value.max_frames) == (3 * per, 2) and "GPU" in e.value.hint
        with pytest.raises(robot.BudgetError):
            px.to("cpu")
        monkeypatch.setattr(dataset, "_host_available", lambda: None)
        assert px.numpy().shape == (3, 3, 480, 640)


def test_rename_leaves_unrelated_errors_alone(robot):
    """F-236c review: an error that names no snapshot folder keeps its own args."""
    from omxcore.robot import _lib
    from omxcore.robot.errors import ArgError
    d = _lib.Dataset.__new__(_lib.Dataset)
    d.path, d.name = "/x/datasets--org--name/snapshots/abc123", "org/name"
    e = ArgError("something else", hint="h")
    before = e.args
    d._rename(e)
    assert e.args is before
    e2 = ArgError("dataset `abc123`: no such episode", hint="h")
    d._rename(e2)
    assert e2.message == "dataset `org/name`: no such episode" and e2.args == (e2.message,)


def test_decode_over_the_gpu_budget(robot, ds):
    _nvdec(robot)
    from omxcore.robot import _lib
    if not _lib.gpu_available():
        pytest.skip("no GPU")
    with robot.open(ds.root, device="cuda", gpu_budget=3 * 480 * 640 * 2) as small:
        with small.decode(3, [0.0, 0.5]) as ok:
            assert ok.on_gpu
        with pytest.raises(robot.BudgetError) as e:
            small.decode(3, [0.0, 0.5, 1.0])
        assert (e.value.needed, e.value.available, e.value.max_frames) == (3 * 480 * 640 * 3, 3 * 480 * 640 * 2, 2)
        assert isinstance(e.value, MemoryError) and e.value.code == "OMX_E_BUDGET"


def test_frames_into_torch_without_a_copy(robot, ds):
    torch = pytest.importorskip("torch")
    _nvdec(robot)
    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    host = ds.decode(3, [0.0, 0.5, 1.0], device="cpu").numpy()
    px = ds.decode(3, [0.0, 0.5, 1.0], device="cuda")
    assert px.device == "cuda:0" and px.__dlpack_device__() == (2, 0)
    ptr = px.__cuda_array_interface__["data"][0]
    t = torch.from_dlpack(px)
    assert t.is_cuda and t.dtype == torch.uint8 and tuple(t.shape) == px.shape and t.data_ptr() == ptr
    v = torch.as_tensor(px, device="cuda")
    assert v.data_ptr() == ptr
    t2 = px.torch()
    assert t2.data_ptr() == ptr
    assert np.array_equal(t.cpu().numpy(), host) and np.array_equal(px.numpy(), host)
    on_host = px.to("cpu")
    assert on_host.device == "cpu" and np.array_equal(on_host.numpy(), host) and px.to("cuda") is px
    dev = px._dev
    del v
    px.close()                                        # two DLPack tensors still hold the memory
    assert not dev.closed and np.array_equal(t.cpu().numpy(), host)
    with pytest.raises(robot.ClosedError):
        px.numpy()
    del t
    assert not dev.closed
    del t2
    import gc
    gc.collect()
    assert dev.closed                                 # the last tensor gone: the engine has its memory back
    # a capsule nobody consumed is deleted by its destructor, as DLPack says
    q = ds.decode(3, [0.0], device="cuda")
    cap = q.__dlpack__()
    del cap
    q.close()
    assert q._dev.closed
    with pytest.raises(robot.UnsupportedError, match="no upload"):
        on_host.to("cuda")


def test_host_frames(robot, ds):
    _nvdec(robot)
    with ds.decode(3, [0.0, 0.5], device="cpu") as f:
        a = f.numpy()
        assert a is f.numpy() and np.asarray(f) is a and np.asarray(f, np.float32).dtype == np.float32
        assert f.__dlpack_device__() == (1, 0)
        assert np.array_equal(np.from_dlpack(f), a)
        assert not hasattr(f, "__cuda_array_interface__")
        assert f.to("cpu") is f and repr(f) == "<Frames (2, 3, 480, 640) uint8 on cpu>"
    assert f.closed
    with pytest.raises(robot.ArgError):
        robot.Frames(np.zeros((2, 4, 8, 8), np.uint8))


# ---- search over an attached index -----------------------------------------------------------------------------------

def _close(got: pa.Table, want: list, unit: str):
    """Same rows and scores as the reference (scores to its 4 decimals; ids equal where no near tie)."""
    assert got.num_rows == len(want)
    gs, ws = np.array(got.column("score").to_pylist()), np.array([w["score"] for w in want])
    assert np.allclose(gs, ws, atol=2e-4), (gs[:5], ws[:5])
    for i, w in enumerate(want):
        tie = any(abs(ws[i] - ws[j]) < 2e-4 for j in (i - 1, i + 1) if 0 <= j < len(ws))
        if not tie:
            g = got.slice(i, 1).to_pylist()[0]
            assert (g["episode"], g["row"], g["task"], g["robot"], g["dataset"]) == \
                (w["episode"], w["row"], w["task"], w["robot"], w["dataset"]), (i, g, w)
            if unit == "moment":
                assert g["t"] == w["t"]


def test_search_equals_the_reference(robot, ds):
    torch = pytest.importorskip("torch")
    if not INDEX.exists():
        pytest.skip("no build/robotics/index.parquet (scripts/robotics/build_index.sh)")
    from robot_ref.search import Index
    with pytest.raises(robot.NoIndexError):
        ds.search(like=3)
    ref = Index.load(INDEX, device="cuda" if torch.cuda.is_available() else "cpu")
    ds.use_index(INDEX)
    mine = f"dataset = '{SO100}'"
    _close(ds.search(like=3, k=10), ref.search((SO100, 3), k=10, where=mine), "episode")
    _close(ds.search(like=[3, 9], k=12), ref.search([(SO100, 3), (SO100, 9)], k=12, where=mine), "episode")
    _close(ds.search(like=3, k=8, where="seconds > 12"), ref.search((SO100, 3), k=8, where=mine + " AND seconds > 12"),
           "episode")
    v = ref.np[ref.table["dataset"].to_pylist().index(SO100) + 40]
    _close(ds.search(vector=v, k=10), ref.search(v, k=10, where=mine), "episode")
    _close(ds.search(vector=v, k=20, unit="moment"), ref.search(v, k=20, unit="moment", where=mine), "moment")
    _close(ds.search(like=3, k=20, unit="moment"), ref.search((SO100, 3), k=20, unit="moment", where=mine), "moment")
    _close(ds.search(vector=v, k=5, where=pc.field("seconds") > 14), ref.search(v, k=5, where=mine + " AND seconds > 14"),
           "episode")
    hits = ds.search(like=3, k=5)
    assert hits.column_names == ["dataset", "episode", "task", "robot", "score", "row"] and 3 not in hits["episode"].to_pylist()
    assert 3 in ds.search(like=3, k=50, exclude_examples=False)["episode"].to_pylist()
    with pytest.raises(robot.ArgError, match="exactly one"):
        ds.search(like=3, vector=v)
    with pytest.raises(robot.EmbedderMismatch):
        ds.search(vector=np.ones(5, np.float32))
    with pytest.raises(robot.ArgError, match="no moments"):
        ds.search(like=4000)
    assert ds.search(like=3, where="seconds > 1e9").num_rows == 0
    # `where` on a moment's time t runs in the engine's filter (F-237): equals the reference (F-236c)
    _close(ds.search(like=3, k=20, unit="moment", where="t > 5"),
           ref.search((SO100, 3), k=20, unit="moment", where=mine + " AND t > 5"), "moment")
    got = ds.search(like=3, k=20, unit="moment", where="t > 5")
    assert got.num_rows == 20 and min(got.column("t").to_pylist()) > 5


# ---- export ----------------------------------------------------------------------------------------------------------

def test_export_episodes_ranges_and_tables(robot, ds, tmp_path):
    out = ds.export(tmp_path / "a", episodes=[3, 7])
    assert out == tmp_path / "a" and json.loads((out / "meta/info.json").read_text())["total_episodes"] == 2
    t = ds.sql("SELECT episode_index FROM episodes WHERE episode_index IN (1, 2) ORDER BY episode_index")
    assert json.loads((ds.export(tmp_path / "b", episodes=t) / "meta/info.json").read_text())["total_episodes"] == 2
    hits = pa.table({"dataset": [SO100] * 3, "episode": [5, 5, 6]})       # a moments search: an episode per moment
    assert json.loads((ds.export(tmp_path / "c", episodes=hits) / "meta/info.json").read_text())["total_episodes"] == 2
    r = ds.export(tmp_path / "d", ranges=[(3, 1.0, 2.0)])
    assert json.loads((r / "meta/info.json").read_text())["total_frames"] == 30
    with pytest.raises(robot.ArgError, match="exactly one"):
        ds.export(tmp_path / "e")
    with pytest.raises(robot.ArgError, match="other datasets"):
        ds.export(tmp_path / "e", episodes=pa.table({"dataset": ["x/y"], "episode": [1]}))
    with pytest.raises(FileExistsError):
        ds.export(tmp_path / "a", episodes=[1])
    # F-236c: refused as the engine refuses them (only a search table is reduced to each episode once)
    with pytest.raises(robot.ArgError, match="episode 3 is listed twice"):
        ds.export(tmp_path / "f", episodes=[3, 3])
    with pytest.raises(robot.ArgError, match="listed twice"):
        ds.export(tmp_path / "f", episodes=pa.table({"episode_index": [3, 3]}))
    with pytest.raises(robot.ArgError, match="no episodes to export"):
        ds.export(tmp_path / "f", episodes=[])
    with pytest.raises(robot.ArgError, match="no ranges to export"):
        ds.export(tmp_path / "f", ranges=[])
    assert not (tmp_path / "f").exists()


# ---- F-236c: names, errors, dir, sql printing, interpreter exit ------------------------------------------------------

def test_a_snapshot_folder_goes_by_its_repo_id(tmp_path):
    from omxcore.robot.hub import repo_of_folder
    snap = tmp_path / "datasets--org-a--set_b.v2" / "snapshots" / "0123abcd"
    snap.mkdir(parents=True)
    assert repo_of_folder(snap) == "org-a/set_b.v2"
    (tmp_path / "link").symlink_to(snap)
    assert repo_of_folder(tmp_path / "link") == "org-a/set_b.v2"            # a link to a snapshot
    plain = tmp_path / "my_set"
    plain.mkdir()
    assert repo_of_folder(plain) == "my_set"
    odd = tmp_path / "models--x--y" / "snapshots" / "c0ffee"                 # a model snapshot, a bad name: the folder's name
    odd.mkdir(parents=True)
    bad = tmp_path / "datasets--nodash" / "snapshots" / "c0ffee"
    bad.mkdir(parents=True)
    assert repo_of_folder(odd) == "c0ffee" and repo_of_folder(bad) == "c0ffee"


def test_errors_name_the_repo_never_the_snapshot_hash(robot, ds, tmp_path):
    """The engine names a dataset by its folder; for a snapshot that is the commit hash. Every error says `org/name`."""
    commit = ds.root.name
    with robot.open(ds.root) as d:                                           # opened by folder: named by its repo id too
        for f in (lambda: d.decode(999, [0.0], device="cpu"), lambda: d.export(tmp_path / "x", episodes=[999]),
                  lambda: d.export(tmp_path / "y", ranges=[(999, 0.0, 1.0)]), lambda: d.native.frame_size(None, 999),
                  lambda: d.decode(999)):
            with pytest.raises(robot.ArgError) as e:
                f()
            assert f"dataset `{SO100}`" in str(e.value) and f"`{commit}`" not in str(e.value), str(e.value)
            assert e.value.args == (e.value.message,)
        with pytest.raises(robot.ArgError, match=f"inside the dataset `{SO100}`"):
            d.export(d.root / "out", episodes=[3])
    with robot.open(ds.root) as d, pytest.raises(robot.ArgError, match=f"dataset `{commit}`"):
        d.native.name = None                                                 # the engine's own words without a name
        d.native.frame_size(None, 999)


def test_dir_lists_the_lazy_names_and_every_error_class(robot):
    import omxcore.robot.errors as errors
    names = dir(robot)
    for n in ("plugins", "VectorIndex", "Video", "load_embedder", "open", "Dataset", "Frames", "MomentIndex", "embed"):
        assert n in names, n
    classes = {n for n, v in vars(errors).items() if isinstance(v, type) and issubclass(v, errors.OmxError)
               and v.__name__ == n and n != "EngineError"}                   # EngineError: the deprecated name of OmxError
    assert {"PluginNotFoundError", "PluginContractError", "NoIndexError", "VersionError"} <= classes
    for n in classes:
        assert getattr(robot, n) is getattr(errors, n) and n in robot.__all__ and n in names, n
    assert set(robot.__all__) <= set(names)
    with pytest.raises(robot.PluginNotFoundError):
        robot.plugins.get("embedder", "no_such_embedder_f236c")


def test_sql_text_prints_as_strings(robot, ds):
    """sql() gives TEXT as plain strings (prints, compares and converts as text); dictionary=True keeps the zero-copy codes."""
    t = ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task")
    assert t.schema.field("task").type == pa.string() and t.column("task").to_pylist() == [
        "Pick up the cube and place it in the box."]
    assert 'task: [["Pick up the cube and place it in the box."]]' in str(t) and "dictionary" not in str(t)
    z = ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task", dictionary=True)
    assert pa.types.is_dictionary(z.schema.field("task").type) and z.column("task").to_pylist() == t.column("task").to_pylist()
    assert z.column("n").equals(t.column("n"))
    nums = ds.sql('SELECT "index", timestamp FROM frames WHERE episode_index = 2')      # no TEXT: the engine's buffers as they are
    assert nums.equals(ds.native.sql('SELECT "index", timestamp FROM frames WHERE episode_index = 2'))
    nulls = ds.sql("SELECT CASE WHEN episode_index = 0 THEN task END AS t FROM episodes ORDER BY episode_index LIMIT 2")
    assert nulls.schema.field("t").type == pa.string() and nulls.column("t").to_pylist()[1] is None


def test_no_traceback_at_exit_when_a_tensor_outlives_its_frames(robot):
    """A torch tensor from closed device Frames still alive at interpreter exit: its DLPack deleter runs while the interpreter
    finalizes and must print nothing (it printed an ImportError traceback: sys.meta_path is None)."""
    pytest.importorskip("torch")
    _nvdec(robot)
    from omxcore.robot import _lib
    if not _lib.gpu_available():
        pytest.skip("needs the GPU")
    r = _run(f"""
import torch, omxcore.robot as robot
ds = robot.open({SO100!r})
px = ds.decode(3, [0.0, 0.5], device="cuda")
keep = torch.from_dlpack(px)                     # outlives px to the end of the interpreter
px.close()
q = ds.decode(3, [0.0], device="cuda")
unconsumed = q.__dlpack__()                      # a capsule nobody consumed, also alive at exit
print(int(keep.sum() > 0))
""")
    assert r.returncode == 0 and r.stdout.strip() == "1", r.stderr[-3000:]
    assert r.stderr == "", r.stderr


@pytest.mark.parametrize("mode", ["tensor", "tensor_open", "capsule"])
def test_no_crash_at_exit_when_an_export_sits_in_a_reference_cycle(robot, mode):
    """F-236c review: a tensor or capsule held by an object in a reference cycle is freed by the last collection, after the
    module globals are gone; it crashed the process (exit 139) reading the freed managed-tensor struct."""
    pytest.importorskip("torch")
    _nvdec(robot)
    from omxcore.robot import _lib
    if not _lib.gpu_available():
        pytest.skip("needs the GPU")
    hold = {"tensor": "px = ds.decode(3, [0.0], device='cuda'); b.t = torch.from_dlpack(px); px.close()",
            "tensor_open": "px = ds.decode(3, [0.0], device='cuda'); b.t = torch.from_dlpack(px)",
            "capsule": "b.cap = ds.decode(3, [0.5], device='cuda').__dlpack__()"}[mode]
    r = _run(f"""
import torch, omxcore.robot as robot
ds = robot.open({SO100!r})
class Box: pass
b = Box(); b.self = b
{hold}
print("ok")                                       # b, in a cycle, lives to the last collection
""")
    assert r.returncode == 0 and r.stdout.strip() == "ok", (r.returncode, r.stderr[-3000:])
    assert r.stderr == "", r.stderr


# ---- closed datasets, deprecated names -------------------------------------------------------------------------------

def test_a_closed_dataset_refuses_every_verb(robot, ds):
    d = robot.open(ds.root)
    ep = d.episodes
    d.close()
    d.close()
    assert d.closed and ep.num_rows == 50 and "closed" in repr(d)      # tables already returned stay valid
    for f in (lambda: d.episodes, lambda: d.sql("SELECT 1"), lambda: d.decode(3, [0.0]), lambda: d.describe(),
              lambda: d.export("x", episodes=[1]), lambda: d.search(like=1), lambda: d.fps, lambda: d.info):
        with pytest.raises(robot.ClosedError):
            f()


def test_native_module_is_the_lib_and_warns(robot):
    r = _run("import warnings; warnings.simplefilter('error', DeprecationWarning)\n"
             "try:\n    import omxcore.robot.native\nexcept DeprecationWarning as e:\n    print('warned', e)\n")
    assert r.returncode == 0 and r.stdout.startswith("warned omxcore.robot.native is deprecated"), r.stderr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from omxcore.robot import native, _lib
    assert native is _lib and native.Dataset is _lib.Dataset


def test_alias_modules_warn_and_route_to_native(robot):
    """F-243: `omxcore.robot.search`, `.decode` and `.exporter` keep their public names for one release, warn on import, and
    are the native shims (robot/_compat.py), never the reference; the reference is not in the package."""
    from omxcore.robot import _compat
    names = {"search": ["Index", "moments_table", "embedder_info", "recorded_embedder", "DIM", "EMBEDDER_KEY",
                        "EmbedderMismatch", "FormatError"],
             "decode": ["frames", "frames_at", "sample_times"], "exporter": ["export"]}
    for mod, attrs in names.items():
        r = _run("import warnings; warnings.simplefilter('error', DeprecationWarning)\n"
                 f"try:\n    import omxcore.robot.{mod}\nexcept DeprecationWarning as e:\n    print('warned', e)\n")
        assert r.returncode == 0 and r.stdout.startswith(f"warned omxcore.robot.{mod} is deprecated"), r.stderr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            m = importlib.import_module(f"omxcore.robot.{mod}")
        for a in attrs:
            assert getattr(m, a) is getattr(_compat, a), (mod, a)
    with pytest.raises(ImportError):
        importlib.import_module("omxcore.robot._ref")
    assert _compat.sample_times(2.0, 2.0) == [0.0, 0.5, 1.0, 1.5] and _compat.sample_times(0.1, 1.0) == [0.0]


def test_deprecated_names_warn_and_run_native(robot, ds, tmp_path):
    from robot_ref.dataset import open_lerobot as ref_open
    with pytest.warns(DeprecationWarning, match="robot.open"):
        old = robot.open_lerobot(SO100)
    assert isinstance(old, robot.Dataset) and old.root == ds.root and old.episodes.num_rows == 50
    ref = ref_open(SO100)                                         # an oracle dataset a caller still holds: opened natively
    with pytest.warns(DeprecationWarning, match=r"ds.describe\(\)"):
        assert robot.describe(ref) == ds.describe()
    with pytest.warns(DeprecationWarning):
        assert robot.describe(ds) == ds.describe()
    with pytest.warns(DeprecationWarning, match="ds.export"):
        out = robot.export(old, [3], tmp_path / "old")
    assert isinstance(out, Path) and out == tmp_path / "old"
    ds.export(tmp_path / "nat", episodes=[3])                              # the alias's files are the native export's
    assert json.loads((out / "meta/info.json").read_text()) == json.loads((tmp_path / "nat/meta/info.json").read_text())
    data = "data/chunk-000/file-000.parquet"
    assert pq.read_table(out / data).equals(pq.read_table(tmp_path / "nat" / data))
    with pytest.warns(DeprecationWarning):
        assert robot.export(ds, [3], tmp_path / "nat2") == tmp_path / "nat2"


def test_deprecated_index_is_the_native_one(robot, tmp_path):
    """`robot.Index` / `robot.moments_table` (deprecated): the old signatures over the native MomentIndex, answers equal to it."""
    from omxcore.robot import _compat
    with pytest.warns(DeprecationWarning, match="Index"):
        assert robot.Index is _compat.Index
    with pytest.warns(DeprecationWarning):
        assert robot.moments_table is _compat.moments_table
    rng = np.random.default_rng(3)
    v = rng.standard_normal((24, 16)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    eps = [e for e in range(6) for _ in range(4)]
    t = _compat.moments_table(["d"] * 24, ["panda" if e % 2 else "so100" for e in eps], eps, [float(i % 4) for i in range(24)],
                              [f"task{e % 3}" for e in eps], [4.0] * 24, v)
    old = _compat.Index(t, device="cpu")
    assert len(old) == 24 and old.embedder_info is None and old.table.num_rows == 24
    new = old.native
    hits = old.search(v[5], k=4, unit="moment")
    want = new.search(vector=v[5], k=4, unit="moment", device="cpu").to_pylist()
    assert [h["row"] for h in hits] == [w["row"] for w in want] and hits[0]["row"] == 5
    assert all(h["score"] == round(w["score"], 4) for h, w in zip(hits, want)) and list(hits[0]) == list(want[0])
    assert old.search(("d", 2), k=3) == [dict(w, score=round(w["score"], 4)) for w in
                                          new.search(like=("d", 2), k=3, device="cpu").to_pylist()]
    assert [h["episode"] for h in old.search([("d", 1), ("d", 2)], k=6)] == \
        new.search(like=[("d", 1), ("d", 2)], k=6, device="cpu").column("episode").to_pylist()
    got = old.search(v[0], k=10, where="robot = 'panda' AND t >= 1", unit="moment")
    assert got and all(eps[h["row"]] % 2 == 1 and h["t"] >= 1 for h in got)
    assert [h["row"] for h in old.search(v[0], k=10, where=pc.field("robot") == "panda", unit="moment")] == \
        [h["row"] for h in old.search(v[0], k=10, where="robot = 'panda'", unit="moment")]
    old.save(tmp_path / "p.parquet")
    again = _compat.Index.load(tmp_path / "p.parquet", device="cpu")
    assert again.search(v[5], k=4, unit="moment") == hits
    with pytest.raises(robot.EmbedderMismatch):
        old.search(np.zeros(8, np.float32))


def test_deprecated_index_equals_the_reference(robot):
    """The deprecated Index (native underneath) answers the real pool as the oracle does (F-237's tolerance: scores within 1e-4,
    the same rows wherever the gap to the neighbours is clear of float rounding)."""
    torch = pytest.importorskip("torch")
    if not INDEX.exists():
        pytest.skip("no build/robotics/index.parquet (scripts/robotics/build_index.sh)")
    from omxcore.robot import _compat
    from robot_ref.search import Index as RefIndex
    ref = RefIndex.load(INDEX, device="cuda" if torch.cuda.is_available() else "cpu")
    old = _compat.Index.load(INDEX)
    assert len(old) == len(ref) and old.embedder_info == ref.embedder_info
    v = ref.np[1234]
    cases = [((SO100, 3), {}), ([(SO100, 3), (SO100, 9)], {"k": 12}), (v, {}), (v, {"unit": "moment", "k": 20}),
             ((SO100, 3), {"where": "robot = 'so100' AND seconds > 12"}), (v, {"where": pc.field("seconds") > 14})]
    for q, kw in cases:
        got, want = old.search(q, **kw), ref.search(q, **kw)
        assert len(got) == len(want), kw
        ws = [w["score"] for w in want]
        for i, (g, w) in enumerate(zip(got, want)):
            assert abs(g["score"] - w["score"]) <= 1e-4, (kw, i, g, w)
            near = [abs(ws[i] - ws[j]) < 1e-4 for j in (i - 1, i + 1) if 0 <= j < len(ws)]
            if not any(near):
                assert (g["dataset"], g["episode"], g["row"], g.get("t")) == (w["dataset"], w["episode"], w["row"], w.get("t")), (kw, i)


def test_deprecated_torch_names(robot, ds):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    _nvdec(robot)
    from robot_ref.decode import frames as ref_frames, frames_at as ref_frames_at
    ref = _ref(SO100)
    with pytest.warns(DeprecationWarning, match="robot.open"):
        old = robot.open_lerobot(SO100)
    with pytest.warns(DeprecationWarning, match=r"ds.decode"):
        x = robot.frames(old, 3, [0.0, 1.0])
    assert isinstance(x, torch.Tensor) and tuple(x.shape) == (2, 3, 480, 640) and x.is_cuda
    assert np.array_equal(x.cpu().numpy(), ds.decode(3, [0.0, 1.0], device="cpu").numpy())
    times = [0.5, 1.7, 3.0]                                                   # the oracle (torchcodec) within 3/255, at
    got = robot.frames(old, 17, times).cpu().numpy()                         # the times F-236 proved it on (a frame
    want = ref_frames(ref, 17, times).cpu().numpy()                           # boundary such as t=0 can pick a neighbour)
    assert (np.abs(got.astype(np.int16) - want.astype(np.int16)).mean(axis=(1, 2, 3)) <= 3.0).all()
    with pytest.warns(DeprecationWarning):
        y = robot.frames_at(old, [(3, 0.0), (7, 1.0)], device="cpu")
    assert isinstance(y, torch.Tensor) and not y.is_cuda
    assert np.array_equal(y.numpy(), ds.native.frames_at([(3, 0.0), (7, 1.0)]))
    rows = [(17, t) for t in times]
    with pytest.warns(DeprecationWarning):
        got = robot.frames_at(old, rows, device="cpu").numpy()
    want = ref_frames_at(ref, rows, device="cpu").numpy()
    assert (np.abs(got.astype(np.int16) - want.astype(np.int16)).mean(axis=(1, 2, 3)) <= 3.0).all()
    with pytest.warns(DeprecationWarning):
        z = robot.frames(ref, 3, [0.0, 1.0])                                  # an oracle dataset: opened natively
    assert z.is_cuda and np.array_equal(z.cpu().numpy(), x.cpu().numpy())
