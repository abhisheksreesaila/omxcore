"""M1: a LeRobot v3 dataset opened where it sits equals pyarrow (and SQL) over the same files: the reference reader (the oracle,
tests/reference/robot_ref; F-243). The native reader equals it table for table in tests/test_robot_dataset_native.py."""
import duckdb
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from robot_common import SO100
from robot_ref.dataset import describe, open_lerobot


@pytest.fixture(scope="module")
def ds():
    return open_lerobot(SO100)


def test_frames_equal_the_parquet(ds):
    ref = pq.read_table(ds.data_files())
    f = ds.frames
    assert f.num_rows == ref.num_rows == ds.info["total_frames"]
    for c in ref.column_names:
        assert f[c].equals(ref[c]), c


def test_episodes_and_tasks(ds):
    assert ds.episodes.num_rows == ds.info["total_episodes"]
    assert set(ds.episodes["task"].to_pylist()) <= set(ds.tasks.values())
    d = describe(ds)
    assert d["episodes"] == 50 and d["robot"] == "so100" and d["cameras"] == ["observation.images.top", "observation.images.wrist"]


def test_video_reference_columns(ds):
    f = ds.frames
    for cam in ds.cameras:
        for e in (0, 17, 49):
            r = ds.episode(e)
            rows = ds.episode_frames(e)
            assert rows.num_rows == r["length"]
            want = np.asarray(rows["timestamp"], np.float64) + r[f"videos/{cam}/from_timestamp"]
            assert np.allclose(rows[f"{cam}.ts"].to_numpy(), want)
            assert set(rows[f"{cam}.file"].to_pylist()) == {str(ds.video_path(cam, r[f"videos/{cam}/chunk_index"], r[f"videos/{cam}/file_index"]))}
    assert f.num_rows == pc.sum(ds.episodes["length"]).as_py()


def test_sql_over_the_frames_equals_pyarrow(ds):
    f = ds.frames
    con = duckdb.connect()
    con.register("frames", f)
    got = con.execute("SELECT episode_index, count(*) n, max(timestamp) AS last_ts FROM frames GROUP BY 1 ORDER BY 1").fetch_arrow_table()
    ref = f.group_by("episode_index").aggregate([("episode_index", "count"), ("timestamp", "max")]).sort_by("episode_index")
    assert got.column("n").to_pylist() == ref["episode_index_count"].to_pylist()
    assert np.allclose(np.asarray(got.column("last_ts")), ref["timestamp_max"].to_numpy())
