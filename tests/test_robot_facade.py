"""F-236: the Python entry point (docs/design/robot-api.md 1.1-1.3): `robot.open` over the native library, `Frames`, the
deprecated names, and the quick start of the package docstring.

- `import omxcore.robot` with torch, torchcodec and duckdb blocked works, and `robot.open(...).sql(...)` runs;
- the quick start in `omxcore.robot.__doc__` runs as written from a fresh interpreter;
- open: a folder, a cached repo id, a repo id downloaded through huggingface_hub (faked), and the refusals;
- every Dataset verb equals the reference (`robot/_ref/`) where both exist: tables, describe on the four cached datasets,
  episode(e), decode (to the native path bit for bit, to torchcodec within 3/255), search (like / vector / where / units);
- `Frames`: torch.from_dlpack and __cuda_array_interface__ share the engine's device pointer; the memory outlives close()
  while a tensor holds it; numpy() copies;
- the deprecated names warn and keep their old types; `omxcore.robot.native` is `omxcore.robot._lib`.
Runs in both environments: the torch parts skip in the default one (`pixi run test`), all run in robotics.
"""
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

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
    from omxcore.robot._ref.dataset import open_lerobot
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
    out = r.stdout.splitlines()
    assert out[0].startswith("<Dataset lerobot/svla_so100_pickplace: so100, 30 fps, 50 episodes, 19631 frames")
    assert any(x.startswith("(4, 3, 480, 640) ") for x in out)
    info = json.loads((tmp_path / "out" / "picked" / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 2
    assert "Warning" not in r.stderr, r.stderr                                 # no deprecation noise from the new names


# ---- open ------------------------------------------------------------------------------------------------------------

def test_open_folder_and_repo_id_are_the_same_dataset(robot, ds):
    with robot.open(ds.root) as by_folder:
        assert by_folder.root == ds.root and by_folder.repo == ds.root.name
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
    from omxcore.robot._ref.dataset import describe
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
    from omxcore.robot._ref.decode import frames as ref_frames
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
    with pytest.raises(robot.ArgError, match="times .* are missing"):
        ds.decode(3)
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
    from omxcore.robot._ref.search import Index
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
    r = _run("import warnings; warnings.simplefilter('error', PendingDeprecationWarning)\n"
             "try:\n    import omxcore.robot.native\nexcept PendingDeprecationWarning as e:\n    print('warned', e)\n")
    assert r.returncode == 0 and r.stdout.startswith("warned omxcore.robot.native is deprecated"), r.stderr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        from omxcore.robot import native, _lib
    assert native is _lib and native.Dataset is _lib.Dataset


def test_reference_modules_keep_their_old_names(robot):
    pytest.importorskip("torch")
    import omxcore.robot.search as s, omxcore.robot.decode as d, omxcore.robot.exporter as x
    from omxcore.robot._ref import search, decode, exporter
    assert (s, d, x) == (search, decode, exporter)


def test_deprecated_names_warn_and_keep_their_types(robot, ds, tmp_path):
    from omxcore.robot._ref.dataset import Dataset as RefDataset
    with pytest.warns(DeprecationWarning, match="robot.open"):
        ref = robot.open_lerobot(SO100)
    assert isinstance(ref, RefDataset)
    with pytest.warns(DeprecationWarning, match=r"ds.describe\(\)"):
        assert robot.describe(ref)["episodes"] == 50
    with pytest.warns(DeprecationWarning):
        assert robot.describe(ds) == ds.describe()
    with pytest.warns(DeprecationWarning, match="ds.export"):
        out = robot.export(ref, [3], tmp_path / "ref")
    assert isinstance(out, Path) and json.loads((out / "meta/info.json").read_text())["exported_from"]["by"] == "omxcore.robot.export"
    with pytest.warns(DeprecationWarning):
        assert robot.export(ds, [3], tmp_path / "nat") == tmp_path / "nat"


def test_deprecated_torch_names(robot, ds):
    torch = pytest.importorskip("torch")
    from omxcore.robot._ref import search
    with pytest.warns(DeprecationWarning, match="Index"):
        assert robot.Index is search.Index
    with pytest.warns(DeprecationWarning):
        assert robot.moments_table is search.moments_table
    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    _nvdec(robot)
    ref = _ref(SO100)
    with pytest.warns(DeprecationWarning, match=r"ds.decode"):
        x = robot.frames(ref, 3, [0.0, 1.0])
    assert isinstance(x, torch.Tensor) and tuple(x.shape) == (2, 3, 480, 640)
    with pytest.warns(DeprecationWarning):
        y = robot.frames_at(ref, [(3, 0.0), (7, 1.0)], device="cpu")
    assert isinstance(y, torch.Tensor) and not y.is_cuda
    with pytest.warns(DeprecationWarning):
        z = robot.frames(ds, 3, [0.0, 1.0])
    assert isinstance(z, torch.Tensor) and z.is_cuda
    assert np.array_equal(z.cpu().numpy(), ds.decode(3, [0.0, 1.0], device="cpu").numpy())
    with pytest.warns(DeprecationWarning):
        w = robot.frames_at(ds, [(3, 0.0), (7, 1.0)], device="cpu")
    assert not w.is_cuda and np.array_equal(w.numpy(), ds.native.frames_at([(3, 0.0), (7, 1.0)]))
