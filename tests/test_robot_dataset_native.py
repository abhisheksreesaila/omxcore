"""F-227: a LeRobot v3 dataset opened natively by the engine (robot/readers/lerobot.mojo, through the C interface: omxcore.robot._lib.Dataset)
equals the Python reference (tests/reference/robot_ref `open_lerobot`: pyarrow over the same files) and its answers:
- the episodes and frames tables, column by column (state / action as VECTOR equal the float32 lists), the video reference columns;
- SQL over them equals DuckDB over the reference's Arrow tables (tests/test_robot_open.py's queries, GROUP BY task, a join, nearest-k);
- frames through the dataset equal tests/reference/robot_ref/decode.py's (torchcodec on NVDEC) within 3/255 mean absolute difference per frame.
Prints the numbers the ticket asks for: open time for LIBERO and SO-100, frames/s through the dataset API.
Robotics env: `pixi run -e robotics bash scripts/run_tests.sh tests/test_robot_dataset_native.py`.
"""
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from robot_common import SO100, torch
from capi_common import build_lib
from omxcore import robot
from robot_ref.dataset import open_lerobot as ref_open
from robot_ref.decode import frames as ref_frames, frames_at as ref_frames_at

LIBERO = "lerobot/libero"


@pytest.fixture(scope="module")
def native():
    build_lib()
    from omxcore.robot import _lib as native
    return native


def _open_both(native, repo):
    try:
        ref = ref_open(repo)
    except Exception as e:                                        # not downloaded and no network: skip, as the other robot tests do
        pytest.skip(f"{repo}: {e}")
    t = time.perf_counter()
    ds = native.Dataset(ref.root)
    secs = time.perf_counter() - t
    print(f"\n{repo}: native open {secs * 1000:.0f} ms ({ds.frame_count} frames, {ds.episodes} episodes)")
    return ref, ds, secs


@pytest.fixture(scope="module")
def so100(native):
    ref, ds, _ = _open_both(native, SO100)
    yield ref, ds
    ds.close()


def same_column(got: pa.Array, want: pa.Array, name: str):
    want = want.combine_chunks() if isinstance(want, pa.ChunkedArray) else want
    got = got.combine_chunks() if isinstance(got, pa.ChunkedArray) else got
    if pa.types.is_list(want.type) or pa.types.is_large_list(want.type) or pa.types.is_fixed_size_list(want.type):
        if pa.types.is_string(want.type.value_type):              # LeRobot's `tasks`: one string a row, read as TEXT
            assert got.to_pylist() == [None if v is None else v[0] for v in want.to_pylist()], name
            return
        assert pa.types.is_fixed_size_list(got.type), (name, got.type)
        d = got.type.list_size
        w = np.asarray(want.flatten(), dtype=np.float32).reshape(-1, d)
        g = np.asarray(got.flatten()).reshape(-1, d)
        assert g.view(np.uint32).tolist() == w.view(np.uint32).tolist(), name
        return
    if pa.types.is_floating(want.type):
        w = np.asarray(want.cast(pa.float64()), dtype=np.float64)
        g = np.asarray(got, dtype=np.float64)
        assert g.view(np.int64).tolist() == w.view(np.int64).tolist(), name       # bit for bit
        return
    assert got.to_pylist() == want.to_pylist(), name


def check_tables(ref, ds):
    ep = ds.table("episodes")
    assert ep.num_rows == ref.episodes.num_rows == ref.info["total_episodes"]
    for c in ref.episodes.column_names:
        same_column(ep.column(c), ref.episodes.column(c), "episodes." + c)
    assert set(ep.column("robot").to_pylist()) == {ref.robot}
    fr = ds.table("frames")
    want = ref.frames
    assert fr.num_rows == want.num_rows == ref.info["total_frames"]
    assert fr.column_names == want.column_names
    for c in want.column_names:
        same_column(fr.column(c), want.column(c), "frames." + c)
    tasks = ds.table("tasks")
    assert dict(zip(tasks.column("task_index").to_pylist(), tasks.column("task").to_pylist())) == ref.tasks


def test_so100_tables_equal_the_reference(so100):
    ref, ds = so100
    assert (ds.robot, ds.fps, ds.cameras) == (ref.robot, ref.fps, ref.cameras)
    check_tables(ref, ds)


def test_libero_tables_equal_the_reference(native):
    ref, ds, secs = _open_both(native, LIBERO)
    try:
        check_tables(ref, ds)
    finally:
        ds.close()


def duck(ref):
    from conftest import oracle_connection
    con = oracle_connection()
    con.register("frames", ref.frames)
    con.register("episodes", ref.episodes)
    return con


QUERIES = [
    "SELECT episode_index, count(*) AS n, max(timestamp) AS last_ts FROM frames GROUP BY episode_index ORDER BY episode_index",
    "SELECT task, count(*) AS n, sum(length) AS frames FROM episodes GROUP BY task ORDER BY task",
    "SELECT e.task, count(*) AS n, min(f.timestamp) AS t0 FROM frames f JOIN episodes e ON f.episode_index = e.episode_index "
    "GROUP BY e.task ORDER BY e.task",
    "SELECT episode_index, length, seconds FROM episodes WHERE seconds > 10 ORDER BY seconds DESC, episode_index LIMIT 7",
    "SELECT f.episode_index, count(*) AS n FROM frames f JOIN episodes e ON f.episode_index = e.episode_index "
    "WHERE e.length > 400 AND f.frame_index % 30 = 0 GROUP BY f.episode_index ORDER BY f.episode_index",
]


@pytest.mark.parametrize("q", QUERIES, ids=range(len(QUERIES)))
def test_so100_sql_equals_duckdb(so100, q):
    ref, ds = so100
    got = ds.sql(q)
    want = duck(ref).execute(q).fetch_arrow_table()
    assert got.num_rows == want.num_rows
    for i in range(want.num_columns):
        g = got.column(i).to_pylist()
        w = want.column(i).to_pylist()
        if pa.types.is_floating(want.schema.field(i).type):
            assert np.allclose(np.array(g, float), np.array(w, float), rtol=1e-12, atol=0), (q, i)
        else:
            assert g == w, (q, i)


def test_so100_nearest_k_over_the_state(so100):
    ref, ds = so100
    st = np.asarray(ref.frames.column("observation.state").combine_chunks().flatten(), np.float32).reshape(-1, 6)
    q = st[1234]
    got = ds.sql('SELECT "index", episode_index, dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 10', [q])
    scores = st @ q
    order = np.lexsort((np.arange(len(st)), -scores))[:10]
    idx = np.asarray(ref.frames.column("index"))
    assert got.column("index").to_pylist() == idx[order].tolist()
    assert np.allclose(got.column("s").to_numpy(), scores[order], rtol=1e-6)
    per = ds.sql('SELECT episode_index, max(dot("action", ?)) AS s FROM frames GROUP BY episode_index ORDER BY s DESC LIMIT 5',
                 [np.ones(6, np.float32)])
    act = np.asarray(ref.frames.column("action").combine_chunks().flatten(), np.float32).reshape(-1, 6)
    ep = np.asarray(ref.frames.column("episode_index"))
    best = {e: (act[ep == e] @ np.ones(6, np.float32)).max() for e in np.unique(ep)}
    want = sorted(best, key=lambda e: (-best[e], e))[:5]
    assert per.column("episode_index").to_pylist() == want


def mad(a, b):
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(axis=(1, 2, 3))


def file_time(ref, e, t, cam):
    r = ref.episode(e)
    t0, t1 = r[f"videos/{cam}/from_timestamp"], r[f"videos/{cam}/to_timestamp"]
    return t0 + min(max(float(t), 0.0), max(t1 - t0 - 1e-3, 0.0))


def just_before_a_frame(ref, tf):
    """LeRobot stores from_timestamp rounded to 6 decimals, so an episode can start up to 0.5 us BEFORE its first frame's
    time (SO-100 episode 21: 269.833333 for frame 8095 at 269.8333333...). The engine reads a time within 1 us of a frame as
    that frame (F-226's `Mp4Video.played_at`), so it returns the episode's own first frame; torchcodec's exact seek returns the
    previous frame, the last one of the episode before (checked against PyAV's frames by pts)."""
    k = np.ceil(tf * ref.fps)
    return 0.0 < k / ref.fps - tf <= 1e-6


def check_rows(ref, rows, got, cam):
    """Each frame within 3/255 of the reference decoder's, except at the documented boundary above, where it must equal the
    reference's frame 1 us later (the next frame) and differ from the previous episode's frame. Returns the boundary rows."""
    want = ref_frames_at(ref, rows, cam).cpu().numpy()
    m = mad(got, want)
    edge = []
    for i, (e, t) in enumerate(rows):
        if m[i] <= 3.0:
            continue
        tf = file_time(ref, e, t, cam)
        assert just_before_a_frame(ref, tf), (cam, e, t, m[i])
        later = ref_frames(ref, e, [t + 1e-6], cam).cpu().numpy()
        assert mad(got[i:i + 1], later)[0] <= 3.0, (cam, e, t)
        edge.append((e, t))
    return edge


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_so100_frames_equal_the_reference_decoder(so100, native):
    if not native.nvdec_available():
        pytest.skip("no NVDEC")
    ref, ds = so100
    times = [0.0, 0.5, 1.7, 3.0, 1e6]
    edges = []
    for cam in ref.cameras:
        for e in (0, 17, 21, 49):
            got = ds.frames(e, times, cam)
            assert got.shape[0] == len(times)
            edges += check_rows(ref, [(e, t) for t in times], got, cam)
    rows = [(e, (e % 7) * 0.31) for e in range(0, 50, 3)] * 2
    got = ds.frames_at(rows, ref.cameras[1])
    edges += check_rows(ref, rows, got, ref.cameras[1])
    assert (21, 0.0) in edges                                  # the known boundary is exercised, nothing else differs
    assert {e for e, _ in edges} == {21}, edges
    with ds.frames_device(rows[:6], ref.cameras[1]) as dev:
        t = torch.as_tensor(dev, device="cuda")
        assert np.array_equal(t.cpu().numpy(), got[:6])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_frames_per_second_through_the_dataset(so100, native):
    if not native.nvdec_available():
        pytest.skip("no NVDEC")
    ref, ds = so100
    rows = [(e, t * 0.5) for e in range(50) for t in range(8)]            # sparse: 1 frame every 0.5 s, 400 frames
    ds.frames_at(rows[:8])                                                # warm the decoders
    best = 1e9
    for _ in range(3):
        t = time.perf_counter()
        out = ds.frames_at(rows)
        best = min(best, time.perf_counter() - t)
    print(f"\nSO-100 640x480, 400 sparse frames over 50 episodes: {len(rows) / best:.0f} frames/s through omx_dataset_frames (host copy)")
    assert out.shape[0] == len(rows)


def test_dataset_errors(native, tmp_path):
    with pytest.raises(FileNotFoundError, match="not a folder"):
        native.Dataset(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="OMX_E_IO: .*has no meta/info.json"):     # a missing file (F-234 review)
        native.Dataset(tmp_path)
