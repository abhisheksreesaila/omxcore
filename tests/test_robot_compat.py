"""F-243b (the F-243 review): the deprecated names over the facade keep their old behaviour without paying for it twice.

- a phrase search makes its embedder plugin once (the registry's instance, `plugins.get`), not once a query: two searches on
  one index, the deprecated `Index.search("phrase")`, and `python -W error -m omxcore.robot search --phrase` with no
  `--embedder` (no deprecated name is called inside the package);
- the facade `Dataset.episode_frames(e)` and `.video_path(e, camera)` equal the oracle's (tests/reference/robot_ref/) on SO-100
  and LIBERO; `robot.open_lerobot` returns a facade Dataset that also keeps the reference's `tasks` dict, `task_of`,
  `data_files` and `video_path(camera, chunk, file)`;
- an old reference dataset handed to a deprecated verb is opened natively once per folder, not once a call.
"""
import importlib.util
import json
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

import real_hub_path  # noqa: F401  (before huggingface_hub)
from capi_common import ROOT, build_lib, same_column, so100_root

SO100 = "lerobot/svla_so100_pickplace"
LIBERO = "lerobot/libero"

PLUGIN = '''
import numpy as np
made = []

class CountStub:
    name, version = "countstub", "1.0"
    model_id, dim, normalized = "stub/count-1", 4, True

    def __init__(self, **kw):
        made.append(1)
        with open(__file__ + ".made", "a") as f:     # the count, readable from another process too
            f.write("1")

    def embed_frames(self, frames):
        return np.zeros((len(frames), 4), np.float32)

    def embed_text(self, texts):
        return np.tile(np.array([0, 0, 1, 0], np.float32), (len(texts), 1))

plugin = CountStub
'''


@pytest.fixture(scope="module")
def robot():
    build_lib()
    import omxcore.robot as r
    return r


@pytest.fixture
def countstub(tmp_path, monkeypatch):
    """A checkout-style embedder plugin `countstub` (package omx_countstub) that counts its constructions, and a pool of 5
    moments recording it as the embedder."""
    pkg = tmp_path / "plug" / "omx_countstub"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(PLUGIN)
    monkeypatch.syspath_prepend(str(tmp_path / "plug"))
    from omxcore.robot import _compat
    v = np.eye(4, dtype=np.float32)[[0, 0, 1, 2, 3]]
    t = _compat.moments_table(["d"] * 5, ["r"] * 5, [1, 1, 2, 3, 4], [0.0, 1.0, 0.0, 0.0, 0.0], ["t"] * 5, [2.0] * 5, v)
    info = {"model_id": "stub/count-1", "dim": 4, "normalized": True, "plugin": "countstub", "plugin_version": "1.0"}
    t = t.replace_schema_metadata({b"omxcore.embedder": json.dumps(info).encode()})
    pq.write_table(t, tmp_path / "pool.parquet")
    made = pkg / "__init__.py.made"
    yield types.SimpleNamespace(pool=tmp_path / "pool.parquet", plug=tmp_path / "plug",
                                count=lambda: len(made.read_text()) if made.exists() else 0)
    sys.modules.pop("omx_countstub", None)


def test_two_phrase_searches_make_the_embedder_once(robot, countstub):
    idx = robot.load_index(countstub.pool)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # no deprecated name inside the package (D-W243-2)
        a = idx.search(phrase="pick up the cube", k=1)
        b = idx.search(phrase="put it down", k=1)
    assert a.column("episode").to_pylist() == b.column("episode").to_pylist() == [3]
    assert countstub.count() == 1
    with pytest.warns(DeprecationWarning):
        old = robot.Index.load(countstub.pool)
    for q in ("one", "two", "three"):                      # the deprecated Index's phrase path, the same plugin
        assert old.search(q, k=1)[0]["episode"] == 3
    assert countstub.count() <= 2                          # at most one more (a fresh index), never one a query


def test_the_cli_searches_by_phrase_with_warnings_as_errors(robot, countstub):
    import omxcore
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(Path(omxcore.__file__).parent.parent), str(countstub.plug),
                                         env.get("PYTHONPATH", "")])
    r = subprocess.run([sys.executable, "-W", "error", "-m", "omxcore.robot", "search", "--index", str(countstub.pool),
                        "--phrase", "pick up the cube", "-k", "1", "--json"], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    assert [h["episode"] for h in json.loads(r.stdout)["hits"]] == [3]
    assert countstub.count() == 1


# ---- the facade Dataset's episode_frames / video_path, and open_lerobot's old names --------------------------------------

def _cached(repo: str) -> bool:
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    snaps = sorted((hub / ("datasets--" + repo.replace("/", "--")) / "snapshots").glob("*"))
    return bool(snaps) and (snaps[-1] / "meta" / "info.json").exists() and (snaps[-1] / "videos").exists()


@pytest.mark.parametrize("repo", [SO100, LIBERO])
def test_episode_frames_and_video_path_equal_the_oracle(robot, repo):
    if not _cached(repo):
        pytest.skip(f"{repo} is not in the Hugging Face cache")
    from robot_ref.dataset import open_lerobot as ref_open
    ref = ref_open(repo)
    n = ref.episodes.num_rows
    with robot.open(repo) as ds:
        for e in sorted({0, 1, 3, n // 2, n - 1}):
            got, want = ds.episode_frames(e), ref.episode_frames(e)
            assert got.num_rows == want.num_rows == ref.episode(e)["length"], (repo, e)
            assert got.column_names == want.column_names
            for c in want.column_names:
                same_column(got.column(c), want.column(c), f"{repo} episode {e} {c}")
            r = ref.episode(e)
            for cam in ref.cameras:
                old = ref.video_path(cam, r[f"videos/{cam}/chunk_index"], r[f"videos/{cam}/file_index"])
                assert ds.video_path(e, cam) == old and old.is_file(), (repo, e, cam)
            assert ds.video_path(e) == ds.video_path(e, ref.cameras[0])
        with pytest.raises(KeyError, match="no episode"):
            ds.episode_frames(n + 5)
        with pytest.raises(KeyError, match="no camera"):
            ds.video_path(0, "observation.images.nope")


@pytest.mark.parametrize("repo", [SO100, LIBERO])
def test_open_lerobot_keeps_the_reference_names(robot, repo):
    if not _cached(repo):
        pytest.skip(f"{repo} is not in the Hugging Face cache")
    from robot_ref.dataset import open_lerobot as ref_open
    ref = ref_open(repo)
    with pytest.warns(DeprecationWarning, match="open_lerobot"):
        old = robot.open_lerobot(repo)
    with old:
        assert isinstance(old, robot.Dataset)              # the facade, with every verb
        assert isinstance(old.tasks, dict) and old.tasks == ref.tasks
        assert old.data_files() == ref.data_files()
        for e in (0, 3, ref.episodes.num_rows - 1):
            assert old.task_of(e) == ref.task_of(e)
            r = ref.episode(e)
            for cam in ref.cameras:
                ch, fi = r[f"videos/{cam}/chunk_index"], r[f"videos/{cam}/file_index"]
                assert old.video_path(cam, ch, fi) == ref.video_path(cam, ch, fi) == old.video_path(e, cam)
            assert old.episode_frames(e).num_rows == ref.episode_frames(e).num_rows
        assert old.table("tasks").num_rows == len(ref.tasks)      # the table stays reachable by name
        assert old.sql("SELECT count(*) AS n FROM tasks").column("n").to_pylist() == [len(ref.tasks)]


# ---- an old reference dataset is opened once per folder -----------------------------------------------------------------

def test_a_reference_dataset_is_opened_once(robot, monkeypatch):
    root = so100_root()
    if root is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    from omxcore.robot import _compat, dataset
    monkeypatch.setattr(_compat, "_OPENED", {})
    opened = []
    real = dataset.open

    def counting(*a, **k):
        opened.append(a)
        return real(*a, **k)

    monkeypatch.setattr(dataset, "open", counting)
    old = types.SimpleNamespace(root=root, repo=SO100)          # what a caller holding a reference Dataset has
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for _ in range(5):
            assert robot.describe(old)["episodes"] == 50
        from omxcore.robot import _lib
        if importlib.util.find_spec("torch") is not None and _lib.nvdec_available():   # robotics env: the review's loop
            for t in (0.0, 0.5, 1.0):
                assert tuple(robot.frames(old, 3, [t]).shape) == (1, 3, 480, 640)
    assert len(opened) == 1
    assert _compat._dataset(old) is _compat._dataset(types.SimpleNamespace(root=Path(root), repo=SO100))
    d = _compat._dataset(old)
    d.close()                                                       # a closed one is opened again, not handed out
    assert not _compat._dataset(old).closed and len(opened) == 2
    _compat._close_opened()
    assert _compat._OPENED == {}


def test_legacy_video_path_takes_every_form(robot):
    """F-243b re-review: what open_lerobot returns accepts the facade's `video_path(e, camera=...)` and the reference's
    keyword form, and says what it wants when the old form is incomplete."""
    if not _cached(SO100):
        pytest.skip(f"{SO100} is not in the Hugging Face cache")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        old = robot.open_lerobot(SO100)
    with old:
        cam = old.cameras[0]
        r = old.episode(0)
        ch, fi = r[f"videos/{cam}/chunk_index"], r[f"videos/{cam}/file_index"]
        want = old.video_path(cam, ch, fi)
        assert old.video_path(0, camera=cam) == want == old.video_path(0) == old.video_path(e=0, camera=cam)
        assert old.video_path(camera=cam, chunk=ch, file=fi) == want
        assert old.video_path(cam, chunk=ch, file=fi) == want == old.video_path(cam, ch, file=fi)
        with pytest.raises(TypeError, match="positional"):
            old.video_path(cam, ch, fi, 99)
        with pytest.raises(TypeError, match="twice"):
            old.video_path(cam, ch, chunk=ch)
        with pytest.raises(TypeError, match="all three"):
            old.video_path(cam, ch)
        with pytest.raises(TypeError, match="old form"):
            old.video_path(0, cam, chunk=ch)


def test_a_replaced_folder_is_opened_afresh(robot, tmp_path):
    """F-243b re-review: the per-folder open cache keyed on the path alone kept serving a folder replaced under it."""
    root = so100_root()
    if root is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    import shutil
    from omxcore.robot import _compat
    a = tmp_path / "a"
    a.mkdir()
    for sub in ("meta", "data"):
        shutil.copytree(Path(root) / sub, a / sub)
    ref = types.SimpleNamespace(root=a, repo="x/a")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert robot.describe(ref)["episodes"] == 50
        a.rename(tmp_path / "b")
        with robot.open(root) as d:                                 # a different dataset now lives at `a`
            d.export(a, episodes=[3, 7])
        assert robot.describe(ref)["episodes"] == 2
    assert sum(1 for k in _compat._OPENED if k[0] == str(a.resolve())) == 1     # the replaced folder's entry is dropped
    _compat._close_opened()
