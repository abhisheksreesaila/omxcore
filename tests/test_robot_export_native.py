"""F-229: a LeRobot v3 dataset exported by the engine (robot/export.mojo through the C interface: omxcore.robot._lib.Dataset.export)
- loads in lerobot 0.7's LeRobotDataset, and every checked frame, action, state, timestamp and task equals what lerobot reads from the
  source dataset (frames bit for bit: the video is linked, not re-encoded, D-R11);
- equals the Python reference's export (tests/reference/robot_ref/exporter.py) of the same episodes: the data file table for table (types and values), the
  episodes file's non-stats columns, info.json but `exported_from`, tasks.parquet byte for byte, stats.json and the per-episode stats
  (their Arrow types, list<double> / list<int64> / the cameras' (C, 1, 1) lists, and their values in float64);
- F-229 review: info.json paths that would write through a link into the source are refused with the source unchanged; a failed
  export leaves `out` as it was; lerobot's own delete tool run on an export writes the stats.json it writes from the source;
- the moments form: ranges (episode, t0, t1) load in lerobot, each row's frame equals the source's frame at the same time;
- every refusal, with nothing written.
Robotics env: `pixi run -e robotics bash scripts/run_tests.sh tests/test_robot_export_native.py`.
"""
import filecmp
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from robot_common import SO100, torch
from capi_common import build_lib
from omxcore import robot
from robot_ref.dataset import open_lerobot as ref_open
from robot_ref.exporter import export as ref_export

LIBERO = "lerobot/libero"
CASES = [(SO100, [31, 4, 17]), (LIBERO, [900, 12])]

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


@pytest.fixture(scope="module")
def native():
    build_lib()
    from omxcore.robot import _lib as native
    return native


def _open(native, repo):
    try:
        ref = ref_open(repo)
    except Exception as e:                                        # not downloaded and no network: skip, as the other robot tests do
        pytest.skip(f"{repo}: {e}")
    return ref, native.Dataset(ref.root)


def _lerobot(root, repo_id="local/export"):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    return LeRobotDataset(repo_id, root=root)


def _data_table(root):
    files = sorted((root / "data").rglob("*.parquet"))
    assert len(files) == 1
    return pq.read_table(files[0])


def _episodes_table(root):
    return pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet")


@pytest.mark.parametrize("repo,episodes", CASES)
def test_lerobot_loads_the_native_export(native, tmp_path, repo, episodes):
    ref, ds = _open(native, repo)
    t = time.perf_counter()
    out = ds.export(tmp_path / "native", episodes=episodes)
    secs = time.perf_counter() - t
    t = time.perf_counter()
    want_out = ref_export(ref, episodes, tmp_path / "ref")
    ref_secs = time.perf_counter() - t
    print(f"\n{repo}: native export {secs * 1000:.0f} ms, Python reference {ref_secs * 1000:.0f} ms ({len(episodes)} episodes)")

    got = _lerobot(out)
    source = _lerobot(ref.root, repo)
    lengths = [ref.episode(e)["length"] for e in episodes]
    assert got.num_episodes == len(episodes) and len(got) == sum(lengths)
    starts = np.cumsum([0] + lengths)
    for new, e in enumerate(episodes):
        for fi in (0, lengths[new] // 2, lengths[new] - 1):
            item = got[int(starts[new] + fi)]
            want = source[int(ref.episode(e)["dataset_from_index"] + fi)]
            assert int(want["episode_index"]) == e and int(want["frame_index"]) == fi
            assert int(item["episode_index"]) == new and int(item["frame_index"]) == fi and int(item["index"]) == starts[new] + fi
            assert item["task"] == want["task"] == ref.episode(e)["task"]
            for k in ("action", "observation.state", "timestamp", "task_index"):
                assert torch.equal(item[k], want[k]), k                  # bit for bit
            for cam in ref.cameras:                                     # the same frame through lerobot's own loader, D-R11
                assert torch.equal(item[cam], want[cam]), cam

    # equal to the Python reference's export
    mine, theirs = _data_table(out), _data_table(want_out)
    src_schema = pq.read_schema(ref.data_files()[0]).remove_metadata()
    assert mine.schema.remove_metadata() == src_schema, "the source's Arrow types (list<float>, float, int64)"
    assert mine.replace_schema_metadata(None).equals(theirs.replace_schema_metadata(None)), "the data rows equal the reference's"
    me, te = _episodes_table(out), _episodes_table(want_out)
    plain = [c for c in te.column_names if not c.startswith("stats/")]
    assert [c for c in me.column_names if not c.startswith("stats/")] == plain
    assert me.select(plain).equals(te.select(plain)), "the episodes file equals the reference's (stats aside)"
    assert sorted(me.column_names) == sorted(te.column_names)
    assert me.column_names == te.column_names, "lerobot's stats column order (info.json's features)"
    src_names = pq.read_schema(sorted((ref.root / "meta/episodes").rglob("*.parquet"))[0]).names
    has = lambda names: any(c.startswith(f"stats/{ref.cameras[0]}/") for c in names)
    assert has(me.column_names) == has(src_names), "the cameras' per-episode stats when the source has them (SO-100 yes, LIBERO none)"
    for c in te.column_names:
        if c.startswith("stats/"):
            assert me.schema.field(c).type == te.schema.field(c).type, c   # list<double>, list<int64>, list<list<list<double>>>
            a = np.asarray(me[c].to_pylist(), np.float64)
            b = np.asarray(te[c].to_pylist(), np.float64)
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, err_msg=c)  # the same float64 stats
    a_info = json.loads((out / "meta/info.json").read_text())
    b_info = json.loads((want_out / "meta/info.json").read_text())
    assert a_info.pop("exported_from")["episodes"] == b_info.pop("exported_from")["episodes"] == episodes
    assert a_info == b_info
    assert filecmp.cmp(out / "meta/tasks.parquet", want_out / "meta/tasks.parquet", shallow=False)
    a_st = json.loads((out / "meta/stats.json").read_text())
    b_st = json.loads((want_out / "meta/stats.json").read_text())
    assert a_st.keys() == b_st.keys()
    for k in b_st:
        if k in ref.cameras:
            assert a_st[k] == b_st[k], k                                # copied from the source
        else:
            for s in b_st[k]:
                np.testing.assert_allclose(np.asarray(a_st[k][s], np.float64), np.asarray(b_st[k][s], np.float64), rtol=1e-12,
                                           atol=1e-12, err_msg=f"{k}/{s}")
    for f in (want_out / "videos").rglob("*.mp4"):                    # the same files at the same paths, the source's bytes
        mine_f = out / f.relative_to(want_out)
        assert mine_f.exists() and os.path.getsize(mine_f) == os.path.getsize(f)
        assert os.path.samefile(mine_f, f.resolve()) or filecmp.cmp(mine_f, f, shallow=False)
    assert sorted(p.relative_to(out) for p in (out / "videos").rglob("*.mp4")) == \
        sorted(p.relative_to(want_out) for p in (want_out / "videos").rglob("*.mp4"))


MOMENTS = [(SO100, [(4, 1.0, 3.0), (17, 0.5, 2.0), (4, 2.0, 4.5)]), (LIBERO, [(12, 0.5, 2.0), (900, 0.0, 1.05), (12, 1.0, 9.0)])]


@pytest.mark.parametrize("repo,ranges", MOMENTS)
def test_moments_load_in_lerobot(native, tmp_path, repo, ranges):
    ref, ds = _open(native, repo)
    out = ds.export(tmp_path / "moments", ranges=ranges)
    got = _lerobot(out)
    source = _lerobot(ref.root, repo)
    assert got.num_episodes == len(ranges)
    at = 0
    for new, (e, t0, t1) in enumerate(ranges):
        src = ref.episode_frames(e).sort_by("frame_index")
        ts = np.asarray(src["timestamp"].to_pylist(), np.float64)
        keep = np.nonzero((ts >= t0) & (ts < t1))[0]
        assert got.meta.episodes[new]["length"] == len(keep)
        first = int(keep[0])
        for k in (0, len(keep) // 2, len(keep) - 1):
            item = got[at + k]
            want = source[int(ref.episode(e)["dataset_from_index"] + keep[k])]
            assert int(item["episode_index"]) == new and int(item["frame_index"]) == k
            assert int(want["frame_index"]) == keep[k]
            assert torch.equal(item["action"], want["action"]) and torch.equal(item["observation.state"], want["observation.state"])
            assert abs(float(item["timestamp"]) - (ts[keep[k]] - ts[first])) < 1e-6, "re-based timestamps"
            assert item["task"] == want["task"]
            for cam in ref.cameras:                                     # the frame at the same time in the same file
                assert torch.equal(item[cam], want[cam]), (cam, new, k)
        at += len(keep)
    assert len(got) == at


def test_export_takes_a_table_of_episodes(native, tmp_path):
    ref, ds = _open(native, SO100)
    out = ds.export(tmp_path / "t", episodes=pa.table({"episode_index": [7, 2], "score": [0.9, 0.8]}))
    e = _episodes_table(out)
    assert e["length"].to_pylist() == [ref.episode(7)["length"], ref.episode(2)["length"]]


def test_export_refusals(native, tmp_path):
    ref, ds = _open(native, SO100)
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("keep")
    with pytest.raises(FileExistsError):
        ds.export(tmp_path / "full", episodes=[1])
    bad = [
        (dict(episodes=[1, 1]), "listed twice"),
        (dict(episodes=[999999]), "no episode"),
        (dict(episodes=[]), "no episodes"),
        (dict(), "exactly one"),
        (dict(episodes=[1], ranges=[(1, 0.0, 1.0)]), "exactly one"),
        (dict(ranges=[(1, 2.0, 1.0)]), "t1 must be after t0"),
        (dict(ranges=[(1, float("nan"), 1.0)]), "NaN"),
        (dict(ranges=[(1, 1e6, 1e6 + 1)]), "holds no frames"),
        (dict(ranges=[(999999, 0.0, 1.0)]), "no episode"),
    ]
    for kw, needle in bad:
        with pytest.raises(ValueError, match=needle):
            ds.export(tmp_path / "never", **kw)
        assert not (tmp_path / "never").exists(), kw
    with pytest.raises(ValueError, match="inside the dataset"):
        ds.export(ref.root / "meta" / "my_export", episodes=[1])
    assert not (ref.root / "meta" / "my_export").exists()
    (tmp_path / "file").write_text("x")
    with pytest.raises(ValueError, match="not a folder"):
        ds.export(tmp_path / "file", episodes=[1])


@pytest.mark.parametrize("repo,n", [(SO100, 9), (LIBERO, 9), (LIBERO, 100)])
def test_export_time(native, tmp_path, repo, n):
    ref, ds = _open(native, repo)
    eps = list(range(n))
    t = time.perf_counter()
    ds.export(tmp_path / "native", episodes=eps)
    secs = time.perf_counter() - t
    t = time.perf_counter()
    ref_export(ref, eps, tmp_path / "ref")
    ref_secs = time.perf_counter() - t
    print(f"\n{repo}: {n} episodes exported natively in {secs * 1000:.0f} ms (Python reference {ref_secs * 1000:.0f} ms)")
    assert _data_table(tmp_path / "native").equals(_data_table(tmp_path / "ref"))


# ── F-229 review: no write through a link, paths that are not the export's own, rollback, lerobot's edit tools ──────────────────────

VID = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
DAT = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


def _copy(src, dst, video_path=VID, data_path=DAT):
    """A copy of a dataset: Parquet and MP4 files hard-linked (copied across filesystems), meta/stats.json copied byte for byte (so a
    regression cannot write into the Hugging Face cache), info.json with these templates."""
    import shutil
    for f in src.rglob("*"):
        if f.is_dir() or f.name in ("info.json", "stats.json") and f.parent.name == "meta":
            continue
        d = dst / f.relative_to(src)
        d.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(os.path.realpath(f), d)
        except OSError:
            shutil.copyfile(f, d)
    shutil.copyfile(src / "meta/stats.json", dst / "meta/stats.json")
    info = json.loads((src / "meta/info.json").read_text())
    info.update(video_path=video_path, data_path=data_path)
    (dst / "meta/info.json").write_text(json.dumps(info, indent=2))
    return dst


@pytest.mark.parametrize("video_path,data_path,needle", [
    ("meta/stats.json", DAT, "not a .mp4 file"),                                   # the reviewer's probe: a link into meta/stats.json
    (VID, "videos/observation.images.top/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4", "not a .parquet file"),
    (VID, "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "under meta/"),
    ("meta/{video_key}.mp4", DAT, "under meta/"),
])
def test_export_refuses_paths_that_are_not_its_own(native, tmp_path, video_path, data_path, needle):
    ref, _ = _open(native, SO100)
    src = _copy(ref.root, tmp_path / "src", video_path, data_path)
    before = {p: p.read_bytes() for p in (src / "meta/stats.json", src / "data/chunk-000/file-000.parquet")}
    ds = native.Dataset(src)
    with pytest.raises(ValueError, match=needle):
        ds.export(tmp_path / "out", episodes=[0])
    assert not (tmp_path / "out").exists()
    for p, b in before.items():
        assert p.read_bytes() == b, f"{p} unchanged"


def test_failed_export_leaves_out_as_it_was(native, tmp_path):
    """The data file's folder would be the top camera's MP4, which is written first: the export fails mid-write (OMX_E_IO)."""
    ref, _ = _open(native, SO100)
    src = _copy(ref.root, tmp_path / "src", VID, "videos/observation.images.top/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4/d.parquet")
    ds = native.Dataset(src)
    with pytest.raises(FileNotFoundError, match="OMX_E_IO"):
        ds.export(tmp_path / "new" / "out", episodes=[0])
    assert not (tmp_path / "new").exists(), "the folders the export made are removed"
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="OMX_E_IO"):
        ds.export(tmp_path / "empty", episodes=[0])
    assert list((tmp_path / "empty").iterdir()) == []
    good = native.Dataset(_copy(ref.root, tmp_path / "good"))                   # the same copy with the real data path exports there
    good.export(tmp_path / "empty", episodes=[0])
    assert (tmp_path / "empty/meta/info.json").exists() and not (tmp_path / "empty/.omx-export-tmp").exists()


def test_lerobot_delete_on_an_export_writes_lerobot_stats(native, tmp_path):
    """lerobot's own delete tool (dataset_tools.delete_episodes, which rebuilds stats.json from the per-episode stats columns) run on an
    export of SO-100 episodes 4, 17, 31 deleting 17 writes the stats.json it writes deleting every other episode from the source: the
    cameras' exactly (copied per episode, aggregated the same way), the numeric features' within the source's float32-stored per-episode
    stats, and exactly (float64) lerobot's aggregate of lerobot's own get_feature_stats over the kept rows. `index` and `episode_index`
    are the export's renumbered values (lerobot's delete keeps them as they were in its input), so they are checked against those rows."""
    from lerobot.datasets.compute_stats import aggregate_stats, get_feature_stats
    from lerobot.datasets.dataset_tools import delete_episodes
    ref, ds = _open(native, SO100)
    out = ds.export(tmp_path / "exp", episodes=[4, 17, 31])
    delete_episodes(_lerobot(out), [1], output_dir=tmp_path / "del_exp", repo_id="local/del_exp")
    delete_episodes(_lerobot(ref.root, SO100), [e for e in range(ref.episodes.num_rows) if e not in (4, 31)],
                    output_dir=tmp_path / "del_src", repo_id="local/del_src")
    a = json.loads((tmp_path / "del_exp/meta/stats.json").read_text())
    b = json.loads((tmp_path / "del_src/meta/stats.json").read_text())
    assert sorted(a) == sorted(b)
    data = _data_table(out).to_pandas()
    kept = [data[data["episode_index"] == e] for e in (0, 2)]                     # the export's episodes 0 and 2: source 4 and 31
    numeric = [k for k in b if k not in ref.cameras]
    own = aggregate_stats([{k: {s: v for s, v in get_feature_stats(np.stack(part[k].to_numpy()).astype(np.float64)
                                                                     if part[k].dtype == object else part[k].to_numpy(np.float64),
                                                                     axis=0, keepdims=part[k].dtype != object).items()
                                if s in ("min", "max", "mean", "std", "count")} for k in numeric} for part in kept])
    for k in b:
        for s in b[k]:
            x = np.asarray(a[k][s], np.float64)
            if k in ref.cameras:
                assert a[k][s] == b[k][s], f"{k}/{s}"
                continue
            y = np.asarray(own[k][s], np.float64).reshape(x.shape)
            np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-10, err_msg=f"{k}/{s}: lerobot's own float64 stats")
            if k not in ("index", "episode_index"):
                np.testing.assert_allclose(x, np.asarray(b[k][s], np.float64), rtol=1e-6, atol=1e-6, err_msg=f"{k}/{s}")


def test_export_reads_stats_json_through_the_trust_rule(native, tmp_path):
    """A meta/stats.json that is a link to JSON outside the dataset (members named like a camera) is refused (OMX_E_FORMAT), not copied
    into the export."""
    ref, _ = _open(native, SO100)
    src = _copy(ref.root, tmp_path / "src")
    outside = tmp_path / "secret.json"
    outside.write_text(json.dumps({"observation.images.top": {"secret": [1]}}))
    (src / "meta/stats.json").unlink()
    (src / "meta/stats.json").symlink_to(outside)
    ds = native.Dataset(src)
    with pytest.raises(native.EngineError, match="outside the dataset folder"):
        ds.export(tmp_path / "out", episodes=[0])
    assert not (tmp_path / "out").exists()


_EXPORT_SMALL = r'''
import sys
from omxcore.robot import _lib as native
ds = native.Dataset(sys.argv[1])
try:
    ds.export(sys.argv[2], episodes=[0])
except Exception as e:
    print(type(e).__name__, e)
    sys.exit(3)
print("exported")
'''


def test_export_on_a_full_disk_raises_and_leaves_nothing(native, tmp_path):
    """F-231e: ds.export (omx_dataset_export underneath, the C call) copied a video with FileHandle.write_bytes, which aborted the
    process on a full disk (SIGILL) and left out/.omx-export-tmp/.../file-000.mp4.omx-part. Now an OmxError (OMX_E_IO naming the file
    in `out`, no space left) and nothing in the folder. Run in a 512 KB tmpfs (tests/small_fs.py), as a subprocess: an abort is a signal."""
    import sys
    from small_fs import run_small
    ref, _ = _open(native, SO100)
    small = tmp_path / "small"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    p, left = run_small([sys.executable, "-c", _EXPORT_SMALL, ref.root, small / "o"], small, size="512k", env=env)
    assert p.returncode == 3, (p.returncode, p.stdout[-600:], p.stderr[-600:])
    assert "OMX_E_IO" in p.stdout and f"`{small / 'o'}/" in p.stdout and "no space left" in p.stdout, p.stdout
    assert left == [], left
