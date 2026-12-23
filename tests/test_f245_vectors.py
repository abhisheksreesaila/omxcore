"""F-245: vectors in SQL (VEC_GROUP_MEAN, element extraction & aggregates), SQL over any table or file (`omx_sql` /
`robot.sql`), and zero-round-trip GPU device vector handoff (`omx_vec_add_rows_device` / `omx_index_add_device` /
`__cuda_array_interface__`)."""
from __future__ import annotations

import ctypes as C
import doctest
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from capi_common import build_lib
from conftest import oracle_connection
from test_mojo_sql import probe  # noqa: F401  (builds build/sql_probe when needed)

HAS_GPU = shutil.which("nvidia-smi") is not None
DEVICES = ["cpu", "gpu", "attach"] if HAS_GPU else ["cpu"]
N = 300
D = 12


def _run_probe(probe_bin, sql_text: str, path: Path, params=(), device: str = "cpu", expect_error: bool = False):
    cmd = [str(probe_bin), "--mode", "table"]
    for q in params:
        cmd += ["--param", ",".join(repr(float(x)) for x in q)]
    if device == "attach":
        cmd += ["--device", "gpu", "--attach"]
    else:
        cmd += ["--device", device]
    cmd += [sql_text, f"t={path}"]
    p = subprocess.run(cmd, capture_output=True)
    text = p.stdout.decode("utf-8")
    out = json.loads(text) if text.strip() else {"error": "no output: " + p.stderr.decode("utf-8", "replace")[-400:]}
    if "error" in out and not expect_error:
        raise AssertionError(f"sql_probe failed on `{sql_text}` ({device}): {out['error']}")
    if expect_error:
        assert "error" in out, out
    return out


def _decode_rows(out):
    rows = []
    for r in out["rows"]:
        row = []
        for c, v in zip(out["columns"], r):
            if c["kind"] == "FLOAT" and isinstance(v, str) and v.startswith("0x"):
                v = float(np.frombuffer(int(v, 16).to_bytes(8, "little"), dtype=np.float64)[0])
            row.append(v)
        rows.append(row)
    return rows


class _CudaDriver:
    """Minimal libcuda wrapper so GPU device-pointer tests run in the default environment without importing torch."""

    def __init__(self):
        self.lib = C.CDLL("libcuda.so.1")
        assert self.lib.cuInit(0) == 0
        dev = C.c_int(0)
        assert self.lib.cuDeviceGet(C.byref(dev), 0) == 0
        self.ctx = C.c_void_p()
        assert self.lib.cuDevicePrimaryCtxRetain(C.byref(self.ctx), dev) == 0
        assert self.lib.cuCtxSetCurrent(self.ctx) == 0
        self._dev = dev

    def ensure_current(self):
        assert self.lib.cuCtxSetCurrent(self.ctx) == 0

    def alloc_from_host(self, arr: np.ndarray, *, device_id: int = 0, typestr: str | None = None, strides=None) -> "_CudaArray":
        self.ensure_current()
        a = np.ascontiguousarray(arr)
        ptr = C.c_uint64(0)
        nbytes = max(a.nbytes, 4)
        rc = self.lib.cuMemAlloc_v2(C.byref(ptr), C.c_size_t(nbytes))
        assert rc == 0, f"cuMemAlloc_v2 failed: {rc}"
        if a.nbytes > 0:
            rc = self.lib.cuMemcpyHtoD_v2(ptr, C.c_void_p(a.ctypes.data), C.c_size_t(a.nbytes))
            assert rc == 0, f"cuMemcpyHtoD_v2 failed: {rc}"
        return _CudaArray(self, int(ptr.value), a.shape, typestr or a.dtype.str, device_id=device_id, strides=strides)


class _CudaArray:
    def __init__(self, drv: _CudaDriver, ptr: int, shape: tuple[int, ...], typestr: str, *, device_id: int = 0, strides=None):
        self._drv = drv
        self.ptr = ptr
        self.shape = shape
        self.typestr = typestr
        self.device_id = device_id
        self.strides = strides
        self.synced = 0

    @property
    def __cuda_array_interface__(self):
        return {
            "shape": self.shape,
            "typestr": self.typestr,
            "data": (self.ptr, False),
            "version": 3,
            "strides": self.strides,
            "stream": self,
        }

    def synchronize(self):
        self.synced += 1
        self._drv.ensure_current()
        self._drv.lib.cuCtxSynchronize()

    def free(self):
        if self.ptr:
            self._drv.ensure_current()
            self._drv.lib.cuMemFree_v2(C.c_uint64(self.ptr))
            self.ptr = 0

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


@pytest.fixture(scope="module")
def robot_mod():
    build_lib()
    import omxcore.robot as r
    return r


@pytest.fixture(scope="module")
def cuda_drv(robot_mod):
    from omxcore.robot import _lib as native_lib
    if not HAS_GPU or not native_lib.gpu_available():
        pytest.skip("no CUDA GPU available")
    return _CudaDriver()


@pytest.fixture(scope="module")
def vec_pool(tmp_path_factory):
    """300 rows x 12-d small-integer vectors across 12 episodes (episode 11 is all-NULL, episode 10 sums to zero)."""
    rng = np.random.default_rng(245)
    vecs = rng.integers(-3, 4, size=(N, D)).astype(np.float32)
    episode = np.repeat(np.arange(12), N // 12)  # 12 episodes of 25 rows
    robot = np.array(["aloha", "koch", "so100"])[episode % 3]
    null_rows = set(range(5, 250, 37)) | set(range(275, 300))  # episode 11 (rows 275..299) is all NULL
    # Make episode 10 (rows 250..274) have exact zero vector sum while non-null:
    vecs[250:262] = 1.0
    vecs[262:274] = -1.0
    vecs[274] = 0.0
    null_rows.discard(250)
    arr = pa.array([None if i in null_rows else vecs[i].tolist() for i in range(N)], pa.list_(pa.float32()))
    t = pa.table({
        "id": pa.array(np.arange(N), pa.int64()),
        "episode": pa.array(episode, pa.int64()),
        "robot": pa.array(robot),
        "v": arr,
        "w": pa.array(rng.integers(0, 50, N), pa.int64()),
    })
    path = tmp_path_factory.mktemp("f245_pool") / "pool.parquet"
    pq.write_table(t, path, row_group_size=100)
    con = oracle_connection()
    con.execute(f"CREATE TABLE t AS SELECT * FROM read_parquet('{path}')")
    return dict(path=path, table=t, vecs=vecs, null=null_rows, episode=episode, robot=robot, con=con)


@pytest.fixture(scope="module")
def tiny_lerobot(tmp_path_factory):
    """Self-contained 6-episode LeRobot v3 dataset in tmp_path (no network / HF cache needed)."""
    root = tmp_path_factory.mktemp("f245_lerobot") / "demo_ds"
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    n_ep, ep_len, fps = 6, 5, 10
    info = {
        "codebase_version": "v3.0",
        "robot_type": "so100",
        "total_episodes": n_ep,
        "total_frames": n_ep * ep_len,
        "total_tasks": 2,
        "fps": fps,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": None,
        "features": {
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "observation.state": {"dtype": "float32", "shape": [4]},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    tasks_tbl = pa.table({
        "task_index": pa.array([0, 1], pa.int64()),
        "__index_level_0__": pa.array(["pick cube", "place cube"]),
    })
    pq.write_table(tasks_tbl, root / "meta" / "tasks.parquet")
    ep_tbl = pa.table({
        "episode_index": pa.array(range(n_ep), pa.int64()),
        "length": pa.array([ep_len] * n_ep, pa.int64()),
        "tasks": pa.array([["pick cube" if e % 2 == 0 else "place cube"] for e in range(n_ep)], pa.list_(pa.string())),
        "data/chunk_index": pa.array([0] * n_ep, pa.int64()),
        "data/file_index": pa.array([0] * n_ep, pa.int64()),
        "dataset_from_index": pa.array([e * ep_len for e in range(n_ep)], pa.int64()),
        "dataset_to_index": pa.array([(e + 1) * ep_len for e in range(n_ep)], pa.int64()),
        "stats/task_index/min": pa.array([e % 2 for e in range(n_ep)], pa.int64()),
        "stats/task_index/max": pa.array([e % 2 for e in range(n_ep)], pa.int64()),
    })
    pq.write_table(ep_tbl, root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    ep_col, fr_col, ts_col, idx_col, tk_col, st_col = [], [], [], [], [], []
    for e in range(n_ep):
        for f in range(ep_len):
            ep_col.append(e)
            fr_col.append(f)
            ts_col.append(np.float32(f / fps))
            idx_col.append(e * ep_len + f)
            tk_col.append(e % 2)
            st_col.append([float(e), float(f), float(e + f), 1.0])
    data_tbl = pa.table({
        "episode_index": pa.array(ep_col, pa.int64()),
        "frame_index": pa.array(fr_col, pa.int64()),
        "timestamp": pa.array(ts_col, pa.float32()),
        "index": pa.array(idx_col, pa.int64()),
        "task_index": pa.array(tk_col, pa.int64()),
        "observation.state": pa.array(st_col, pa.list_(pa.float32(), 4)),
    })
    pq.write_table(data_tbl, root / "data" / "chunk-000" / "file-000.parquet")
    return root


# ---- 1. VEC_GROUP_MEAN & search-by-example in SQL ------------------------------------------------------------------


def _ref_group_mean(vec_pool, q: np.ndarray, *, where_fn=None):
    """Exact reference matching VectorIndex VEC_GROUP_MEAN: float64 sum of kept non-null rows per group, L2-normalised to
    float32 (zero sum stays zero; empty group excluded), ranked by float32 dot(unit_mean, q), tie-broken by first-seen group."""
    groups_order = []
    buckets: dict = {}
    for r in range(N):
        if r in vec_pool["null"]:
            continue
        if where_fn is not None and not where_fn(r):
            continue
        ep = int(vec_pool["episode"][r])
        if ep not in buckets:
            groups_order.append(ep)
            buckets[ep] = []
        buckets[ep].append(vec_pool["vecs"][r])
    scored = []
    qf = q.astype(np.float32)
    for ord_idx, ep in enumerate(groups_order):
        acc = np.sum(np.asarray(buckets[ep], dtype=np.float64), axis=0)
        norm = float(np.linalg.norm(acc))
        gm = (acc / norm).astype(np.float32) if norm > 0.0 else np.zeros(D, dtype=np.float32)
        score = float(np.dot(gm, qf))
        scored.append((ep, score, ord_idx))
    scored.sort(key=lambda x: (-x[1], x[2]))
    return [(ep, s) for ep, s, _ in scored]


@pytest.mark.parametrize("device", DEVICES)
def test_sql_group_mean_matches_vector_index_and_reference(probe, vec_pool, robot_mod, device):
    q = np.array([1, -2, 3, 0, -1, 2, 1, -1, 0, 2, -3, 1], dtype=np.float32)
    want = _ref_group_mean(vec_pool, q)[:8]

    # Flat mean_by(v, episode) form
    out1 = _run_probe(
        probe,
        "SELECT episode, dot(mean_by(v, episode), ?) AS score FROM t ORDER BY score DESC LIMIT 8",
        vec_pool["path"],
        params=[q],
        device=device,
    )
    got1 = _decode_rows(out1)
    assert "VEC_GROUP_MEAN" in out1["explain"]
    assert [r[0] for r in got1] == [w[0] for w in want]
    np.testing.assert_allclose([r[1] for r in got1], [w[1] for w in want], rtol=0, atol=1e-6)

    # Explicit GROUP BY episode with unit_mean(v)
    out2 = _run_probe(
        probe,
        "SELECT episode, dot(unit_mean(v), ?) AS score FROM t GROUP BY episode ORDER BY score DESC LIMIT 8",
        vec_pool["path"],
        params=[q],
        device=device,
    )
    assert _decode_rows(out2) == got1

    # Compare against VectorIndex(unit="group_mean") over the non-null rows
    vi = robot_mod.VectorIndex(D)
    valid = [r for r in range(N) if r not in vec_pool["null"]]
    vi.add_rows(vec_pool["vecs"][valid], groups=vec_pool["episode"][valid])
    vi.build(gpu=(device != "cpu"))
    v_ids, v_scores = vi.search(q, k=8, unit="group_mean", device=("cpu" if device == "cpu" else "gpu"))
    assert v_ids.tolist() == [w[0] for w in want]
    np.testing.assert_allclose(v_scores, [w[1] for w in want], rtol=0, atol=1e-6)
    vi.close()

    # Filtered WHERE + OFFSET
    want_filt = _ref_group_mean(vec_pool, q, where_fn=lambda r: vec_pool["w"][r] if "w" in vec_pool else True)
    out3 = _run_probe(
        probe,
        "SELECT episode, dot(unit_mean(v), ?) AS s FROM t WHERE robot <> 'so100' GROUP BY episode ORDER BY s DESC LIMIT 4 OFFSET 1",
        vec_pool["path"],
        params=[q],
        device=device,
    )
    want3 = _ref_group_mean(vec_pool, q, where_fn=lambda r: vec_pool["robot"][r] != "so100")[1:5]
    got3 = _decode_rows(out3)
    assert [r[0] for r in got3] == [w[0] for w in want3]
    np.testing.assert_allclose([r[1] for r in got3], [w[1] for w in want3], rtol=0, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_one_broken_row_leaves_its_groups_other_rows_in_the_index_as_in_sql(probe, vec_pool, robot_mod, tmp_path, device, bad):
    """F-274: a broken value took every row of its group out of a row search; SQL over the same table kept them."""
    vecs = vec_pool["vecs"].copy()
    group = np.asarray(vec_pool["episode"], dtype=np.int64)
    q = np.array([1, -2, 3, 0, -1, 2, 1, -1, 0, 2, -3, 1], dtype=np.float32)
    best = int(np.argmax(vecs @ q))
    broken = next(r for r in range(N) if group[r] == group[best] and r != best)
    vecs[broken, 0] = bad
    path = tmp_path / "broken.parquet"
    pq.write_table(pa.table({"rid": pa.array(range(N), pa.int64()), "episode": group, "v": pa.array(list(vecs), pa.list_(pa.float32(), D))}), path)
    sql = _decode_rows(_run_probe(probe, "SELECT rid, dot(v, ?) AS s FROM t ORDER BY s DESC LIMIT 20", path, params=[q], device=device))
    vi = robot_mod.VectorIndex(D)
    vi.add_rows(vecs, groups=group)
    vi.build(gpu=(device != "cpu"))
    at = "cpu" if device == "cpu" else "gpu"
    ids, scores = vi.search(q, k=20, device=at)
    by = {u: vi.search(q, k=512, unit=u, device=at) for u in ("group_max", "group_mean")}
    vi.close()
    assert ids.tolist() == [r[0] for r in sql]
    np.testing.assert_array_equal(scores, np.array([r[1] for r in sql], dtype=np.float32))
    assert best in ids.tolist()[:2]
    for unit, expr in (("group_max", "max(dot(v, ?))"), ("group_mean", "dot(mean_by(v, episode), ?)")):
        tail = "GROUP BY episode " if unit == "group_max" else ""
        want = _decode_rows(_run_probe(probe, f"SELECT episode, {expr} AS s FROM t {tail}ORDER BY s DESC LIMIT 512", path, params=[q], device=device))
        got = sorted(zip(by[unit][1].tolist(), by[unit][0].tolist()), reverse=True)              # equal scores: the two number groups differently
        assert got == sorted(((float(np.float32(s)), e) for e, s in want), reverse=True), unit
        assert (group[best] in by[unit][0].tolist()) == (unit == "group_max"), "one broken row takes the group's mean, not its good rows"
        assert len(got) == len(set(group.tolist())) - (unit == "group_mean")


@pytest.mark.parametrize("device", DEVICES)
def test_sql_by_example_scalar_vector_subquery(probe, vec_pool, robot_mod, device):
    """Search-by-example in pure SQL: `(SELECT group_vector(v, episode) FROM t WHERE episode IN (1, 4))` equals
    `VectorIndex.group_vector([1, 4])`."""
    vi = robot_mod.VectorIndex(D)
    valid = [r for r in range(N) if r not in vec_pool["null"]]
    vi.add_rows(vec_pool["vecs"][valid], groups=vec_pool["episode"][valid])
    vi.build(gpu=False)
    gv = vi.group_vector([1, 4])
    want_ids, want_scores = vi.search(gv, k=5, unit="group_mean", exclude=[1, 4], device="cpu")
    vi.close()

    sql_q = (
        "SELECT episode, dot(unit_mean(v), (SELECT group_vector(v, episode) FROM t WHERE episode IN (1, 4))) AS s "
        "FROM t WHERE episode NOT IN (1, 4) GROUP BY episode ORDER BY s DESC LIMIT 5"
    )
    out = _run_probe(probe, sql_q, vec_pool["path"], device=device)
    got = _decode_rows(out)
    assert [r[0] for r in got] == want_ids.tolist()
    np.testing.assert_allclose([r[1] for r in got], want_scores.tolist(), rtol=0, atol=1e-6)


# ---- 2. VECTOR elements & element-wise aggregates in SQL ------------------------------------------------------------


def test_vector_elements_and_row_reductions_match_duckdb(probe, vec_pool, robot_mod):
    sql_engine = (
        "SELECT id, v[1] AS e1, v[12] AS e12, v[-1] AS last_e, v[-12] AS first_neg, "
        "v[0] AS oob0, v[13] AS oob_hi, v[-13] AS oob_lo, array_extract(v, 5) AS e5, "
        "length(v) AS l1, len(v) AS l2, array_length(v) AS l3, vector_dim(v) AS l4, "
        "list_sum(v) AS lsum, list_avg(v) AS lavg, list_min(v) AS lmin, list_max(v) AS lmax "
        "FROM t WHERE id < 20 OR id IN (5, 280) ORDER BY id"
    )
    sql_duck = (
        "SELECT id, v[1]::DOUBLE AS e1, v[12]::DOUBLE AS e12, v[-1]::DOUBLE AS last_e, v[-12]::DOUBLE AS first_neg, "
        "NULL::DOUBLE AS oob0, v[13]::DOUBLE AS oob_hi, NULL::DOUBLE AS oob_lo, array_extract(v, 5)::DOUBLE AS e5, "
        "len(v) AS l1, len(v) AS l2, array_length(v) AS l3, len(v) AS l4, "
        "list_sum(v::DOUBLE[]) AS lsum, list_avg(v::DOUBLE[]) AS lavg, "
        "list_min(v)::DOUBLE AS lmin, list_max(v)::DOUBLE AS lmax "
        "FROM t WHERE id < 20 OR id IN (5, 280) ORDER BY id"
    )
    want = [list(r) for r in vec_pool["con"].execute(sql_duck).fetchall()]
    for dev in ("cpu", "gpu") if HAS_GPU else ("cpu",):
        got = _decode_rows(_run_probe(probe, sql_engine, vec_pool["path"], device=dev))
        assert len(got) == len(want)
        for gr, wr in zip(got, want):
            assert gr[:13] == wr[:13]
            for gx, wx in zip(gr[13:], wr[13:]):
                if wx is None:
                    assert gx is None
                else:
                    assert math.isclose(gx, wx, rel_tol=0, abs_tol=1e-6)

    # Also through robot.sql -> pyarrow Table
    tbl = robot_mod.sql("SELECT id, v[1] AS e1, v[-1] AS elast, vector_dim(v) AS d FROM t WHERE id IN (0, 5, 280) ORDER BY id",
                        tables={"t": vec_pool["table"]})
    assert tbl.to_pylist() == [
        {"id": 0, "e1": float(vec_pool["vecs"][0, 0]), "elast": float(vec_pool["vecs"][0, -1]), "d": D},
        {"id": 5, "e1": None, "elast": None, "d": None},
        {"id": 280, "e1": None, "elast": None, "d": None},
    ]


def test_a_vector_in_the_first_column_answers_the_same(vec_pool, robot_mod):
    """A table's row count is its first column's: with the VECTOR first (LeRobot's `action`), v[i] returned no rows and no error."""
    t = vec_pool["table"]
    queries = (
        "SELECT id, v[1] AS a, v[-1] AS b FROM t ORDER BY id",
        "SELECT id, length(v) AS l, list_sum(v) AS s FROM t WHERE v[2] > 0 ORDER BY id",
        "SELECT id, v[1 + id % 3] AS a FROM t ORDER BY id",
        "SELECT episode, avg(v[1]) AS a, max(v[2]) AS b FROM t GROUP BY episode ORDER BY episode",
        "SELECT episode, avg(v)[1] AS a, count(*) AS n FROM t WHERE v[1] > 0 GROUP BY episode ORDER BY episode",
        "SELECT a.id, a.v[1] AS x, b.v[2] AS y FROM t a JOIN t b ON a.id = b.id ORDER BY a.id",
        "SELECT count(*) AS n, min(v[3]) AS m FROM t",
    )
    first = t.select(["v"] + [c for c in t.column_names if c != "v"])
    last = t.select([c for c in t.column_names if c != "v"] + ["v"])
    for q in queries:
        want = robot_mod.sql(q, tables={"t": last}).to_pylist()
        assert len(want) > 0, q
        assert robot_mod.sql(q, tables={"t": first}).to_pylist() == want, q
    only = robot_mod.sql("SELECT v[1] AS a FROM t", tables={"t": t.select(["v"])}).to_pylist()
    assert only == [{"a": None if r in vec_pool["null"] else float(vec_pool["vecs"][r, 0])} for r in range(N)]


def test_a_vector_aggregate_beside_vector_elements(vec_pool, robot_mod):
    """`avg(v)` in one query with `v[i]` in WHERE, GROUP BY or another aggregate: it read the elements from a copy without vectors and crashed."""
    ids = [r for r in range(N) if r not in vec_pool["null"]]
    vecs, ep = vec_pool["vecs"], vec_pool["episode"]
    sql = lambda q: robot_mod.sql(q, tables={"t": vec_pool["table"]}).to_pylist()  # noqa: E731
    kept = [r for r in ids if vecs[r, 0] > 0]
    np.testing.assert_allclose(sql("SELECT avg(v) AS a FROM t WHERE v[1] > 0")[0]["a"], vecs[kept].astype(np.float64).mean(axis=0), rtol=0, atol=1e-6)
    got = sql("SELECT avg(v) AS a, avg(v[1]) AS b, max(length(v)) AS l FROM t")[0]
    np.testing.assert_allclose(got["a"][0], got["b"], rtol=0, atol=1e-6)
    assert got["l"] == D
    rows = sql("SELECT episode, avg(v)[1] AS a, count(*) AS n FROM t WHERE v[1] > 0 GROUP BY episode ORDER BY episode")
    want = {int(e): [r for r in kept if ep[r] == e] for e in ep[kept]}
    assert [(r["episode"], r["n"]) for r in rows] == [(e, len(want[e])) for e in sorted(want)]
    np.testing.assert_allclose([r["a"] for r in rows], [vecs[want[e], 0].astype(np.float64).mean() for e in sorted(want)], rtol=0, atol=1e-6)
    each = sql("SELECT v[1] AS x, avg(v)[1] AS a FROM t WHERE v[1] IS NOT NULL GROUP BY v[1] ORDER BY x")
    assert len(each) == len({float(x) for x in vecs[ids, 0]}) and all(abs(r["x"] - r["a"]) < 1e-6 for r in each)


def test_vector_aggregates_grouped_and_ungrouped(probe, vec_pool, robot_mod):
    # Ungrouped element-wise avg, min, max, sum, unit_mean, plus agg(v)[i]
    out = _run_probe(
        probe,
        "SELECT count(id) AS n, avg(v) AS av, mean(v) AS mv, min(v) AS mn, max(v) AS mx, sum(v) AS sm, "
        "unit_mean(v) AS um, avg(v)[1] AS av1, min(v)[-1] AS mn_last FROM t",
        vec_pool["path"],
    )
    row = _decode_rows(out)[0]
    valid = [r for r in range(N) if r not in vec_pool["null"]]
    mat = vec_pool["vecs"][valid].astype(np.float64)
    want_avg = mat.mean(axis=0).astype(np.float32)
    want_min = mat.min(axis=0).astype(np.float32)
    want_max = mat.max(axis=0).astype(np.float32)
    want_sum = mat.sum(axis=0).astype(np.float32)
    s64 = mat.sum(axis=0)
    want_um = (s64 / np.linalg.norm(s64)).astype(np.float32)

    assert row[0] == N
    np.testing.assert_allclose(row[1], want_avg, rtol=0, atol=1e-6)
    np.testing.assert_allclose(row[2], want_avg, rtol=0, atol=1e-6)
    np.testing.assert_allclose(row[3], want_min, rtol=0, atol=0)
    np.testing.assert_allclose(row[4], want_max, rtol=0, atol=0)
    np.testing.assert_allclose(row[5], want_sum, rtol=0, atol=0)
    np.testing.assert_allclose(row[6], want_um, rtol=0, atol=1e-6)
    assert math.isclose(row[7], float(want_avg[0]), rel_tol=0, abs_tol=1e-6)
    assert row[8] == float(want_min[-1])

    # Grouped by episode (episode 10 sums to 0 -> unit_mean is all 0s; episode 11 is all NULL -> NULL vectors)
    g_tbl = robot_mod.sql(
        "SELECT episode, count(*) AS n, avg(v) AS av, min(v) AS mn, max(v) AS mx, unit_mean(v) AS um, avg(v)[2] AS av2 "
        "FROM t GROUP BY episode HAVING count(*) >= 25 ORDER BY episode",
        tables={"t": vec_pool["table"]},
    )
    assert g_tbl.num_rows == 12
    assert pa.types.is_fixed_size_list(g_tbl.schema.field("av").type)
    assert g_tbl.schema.field("av").type.list_size == D
    rows = g_tbl.to_pylist()
    for ep in range(12):
        r = rows[ep]
        assert r["episode"] == ep and r["n"] == 25
        ep_rows = [i for i in range(ep * 25, (ep + 1) * 25) if i not in vec_pool["null"]]
        if not ep_rows:
            assert ep == 11
            assert r["av"] is None and r["mn"] is None and r["mx"] is None and r["um"] is None and r["av2"] is None
            continue
        m = vec_pool["vecs"][ep_rows].astype(np.float64)
        np.testing.assert_allclose(r["av"], m.mean(axis=0).astype(np.float32), rtol=0, atol=1e-6)
        np.testing.assert_allclose(r["mn"], m.min(axis=0).astype(np.float32), rtol=0, atol=0)
        np.testing.assert_allclose(r["mx"], m.max(axis=0).astype(np.float32), rtol=0, atol=0)
        assert math.isclose(r["av2"], float(m.mean(axis=0).astype(np.float32)[1]), rel_tol=0, abs_tol=1e-6)
        if ep == 10:
            assert r["um"] == [0.0] * D

    # Bare SELECT v FROM t still gives the clear vector_refusal message
    err = _run_probe(probe, "SELECT v FROM t LIMIT 1", vec_pool["path"], expect_error=True)["error"]
    assert "column `v` is a VECTOR" in err


# ---- 3. SQL over any table or Parquet/CSV/TSV file (`omx_sql` / `robot.sql`) ----------------------------------------


def test_omx_sql_tables_files_joins_and_errors(robot_mod, vec_pool, tmp_path):
    from omxcore.robot import _lib as native_lib

    # Doctest on robot.sql runs as written
    runner = doctest.DocTestRunner()
    for dt in doctest.DocTestFinder().find(robot_mod.sql, globs={"robot": robot_mod}):
        res = runner.run(dt)
        assert res.failed == 0 and res.attempted > 0

    # CSV and TSV files alongside Parquet and in-memory Arrow tables
    csv_path = tmp_path / "robots.csv"
    csv_path.write_text("robot,dof\naloha,14\nkoch,6\nso100,6\n")
    tsv_path = tmp_path / "weights.tsv"
    tsv_path.write_text("episode\tscale\n0\t2.0\n1\t0.5\n")

    mem_tbl = pa.table({"episode": pa.array([0, 1], pa.int64()), "tag": pa.array(["first", "second"])})
    joined = robot_mod.sql(
        f"SELECT m.episode, m.tag, c.dof, w.scale, count(*) AS n "
        f"FROM '{vec_pool['path']}' p "
        f"JOIN m ON p.episode = m.episode "
        f"JOIN '{csv_path}' c ON p.robot = c.robot "
        f"JOIN '{tsv_path}' w ON p.episode = w.episode "
        f"GROUP BY m.episode, m.tag, c.dof, w.scale ORDER BY m.episode",
        tables={"m": mem_tbl},
    )
    assert joined.to_pylist() == [
        {"episode": 0, "tag": "first", "dof": 14, "scale": 2.0, "n": 25},
        {"episode": 1, "tag": "second", "dof": 6, "scale": 0.5, "n": 25},
    ]
    assert pa.types.is_string(joined.schema.field("tag").type)
    joined_dict = robot_mod.sql("SELECT tag FROM m", tables={"m": mem_tbl}, dictionary=True)
    assert pa.types.is_dictionary(joined_dict.schema.field("tag").type)

    # Vector `?` parameter through robot.sql over a Parquet file path
    q = np.ones(D, dtype=np.float32)
    top = robot_mod.sql(
        f"SELECT id, dot(v, ?) AS s FROM '{vec_pool['path']}' WHERE episode = 0 ORDER BY s DESC LIMIT 3",
        q,
    )
    assert top.num_rows == 3
    assert top.column("s").to_pylist()[0] >= top.column("s").to_pylist()[1] >= top.column("s").to_pylist()[2]

    # RecordBatchReader and native.Result inputs
    with native_lib.sql_result("SELECT episode, count(*) AS n FROM m GROUP BY episode", tables={"m": mem_tbl.to_reader()}) as r_h:
        chained = robot_mod.sql("SELECT episode, n * 2 AS nn FROM r", tables={"r": r_h})
    assert sorted(chained.to_pylist(), key=lambda x: x["episode"]) == [{"episode": 0, "nn": 2}, {"episode": 1, "nn": 2}]

    # Error contract: OMX_E_IO, OMX_E_FORMAT, OMX_E_ARG, OMX_E_HANDLE
    with pytest.raises(robot_mod.FileError):
        robot_mod.sql(f"SELECT * FROM '{tmp_path / 'missing.parquet'}'")

    bad_pq = tmp_path / "corrupt.parquet"
    bad_pq.write_bytes(b"not a parquet file")
    with pytest.raises(robot_mod.FormatError):
        robot_mod.sql(f"SELECT * FROM '{bad_pq}'")

    bad_ext = tmp_path / "data.xyz"
    bad_ext.write_text("123")
    with pytest.raises(robot_mod.FormatError):
        robot_mod.sql(f"SELECT * FROM '{bad_ext}'")

    with pytest.raises(robot_mod.ArgError):
        robot_mod.sql("SELECT FROM broken syntax", tables={"m": mem_tbl})

    with pytest.raises(robot_mod.ArgError):
        robot_mod.sql("SELECT * FROM m", tables={"": mem_tbl})

    # Direct C ABI checks on omx_sql: duplicate table name -> OMX_E_ARG; NULL handle -> OMX_E_HANDLE
    L = native_lib.lib()
    with native_lib.result_from_arrow(mem_tbl) as rh:
        c_names = (C.c_char_p * 2)(b"dup", b"dup")
        c_tbls = (C.c_void_p * 2)(rh._h, rh._h)
        out = C.c_void_p()
        rc = L.omx_sql(b"SELECT * FROM dup", C.cast(c_names, C.c_void_p), C.cast(c_tbls, C.c_void_p), 2, None, None, 0, C.byref(out))
        assert rc == -1  # OMX_E_ARG

        c_names_null = (C.c_char_p * 1)(b"t")
        c_tbls_null = (C.c_void_p * 1)(C.c_void_p(0))
        rc_h = L.omx_sql(b"SELECT * FROM t", C.cast(c_names_null, C.c_void_p), C.cast(c_tbls_null, C.c_void_p), 1, None, None, 0, C.byref(out))
        assert rc_h == -2  # OMX_E_HANDLE


# ---- 4. GPU device vector handoff (`omx_vec_add_rows_device`, `omx_index_add_device`) -------------------------------


def test_gpu_vector_index_device_handoff_and_refusals(robot_mod, cuda_drv):
    rng = np.random.default_rng(77)
    raw = rng.normal(size=(48, 16)).astype(np.float32)
    unit_vecs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    groups = np.repeat(np.arange(6, dtype=np.int64), 8)

    # Host reference index
    ref = robot_mod.VectorIndex(16, model_id="test/unit@1", normalized=True)
    ref.add_rows(unit_vecs, groups=groups)
    ref.build(gpu=True)

    # Device-staged index in 3 batches (exercises _VecStaging initial alloc + regrow + rebuild after build!)
    dev = robot_mod.VectorIndex(16, model_id="test/unit@1", normalized=True)
    b0 = cuda_drv.alloc_from_host(unit_vecs[:10])
    b1 = cuda_drv.alloc_from_host(unit_vecs[10:35])
    b2 = cuda_drv.alloc_from_host(unit_vecs[35:])
    try:
        dev.add_rows(b0, groups=groups[:10])
        assert b0.synced >= 1
        dev.add_rows(b1, groups=groups[10:35])
        dev.build(gpu=True)
        assert dev.on_gpu
        # Adding another device batch AFTER a GPU build exercises _VecDevice -> _VecStaging transition
        dev.add_rows(b2, groups=groups[35:])
        dev.build(gpu=True)
        assert dev.on_gpu and len(dev) == 48 and dev.groups == 6

        q = unit_vecs[3]
        for unit in ("rows", "group_max", "group_mean"):
            assert [x.tolist() for x in dev.search(q, k=6, unit=unit, device="gpu")] == [
                x.tolist() for x in ref.search(q, k=6, unit=unit, device="gpu")
            ]
        np.testing.assert_allclose(dev.group_vector([0, 3]), ref.group_vector([0, 3]), rtol=0, atol=1e-6)

        # CPU search on a device-built index materializes host vectors on demand and matches bit for bit
        assert [x.tolist() for x in dev.search(q, k=6, unit="rows", device="cpu")] == [
            x.tolist() for x in ref.search(q, k=6, unit="rows", device="cpu")
        ]

        # Refusals on GPU leave len(dev) == 48 untouched:
        non_unit = cuda_drv.alloc_from_host(np.ones((2, 16), dtype=np.float32))
        nan_buf = unit_vecs[:2].copy()
        nan_buf[1, 5] = np.nan
        nan_dev = cuda_drv.alloc_from_host(nan_buf)
        wrong_dev_id = cuda_drv.alloc_from_host(unit_vecs[:2], device_id=1)
        wrong_dtype = cuda_drv.alloc_from_host(unit_vecs[:2].astype(np.float64))
        bad_strides = cuda_drv.alloc_from_host(unit_vecs[:2], strides=(128, 4))
        try:
            with pytest.raises(robot_mod.ArgError, match="not unit length"):
                dev.add_rows(non_unit, groups=[0, 1])
            with pytest.raises(robot_mod.ArgError, match="NaN or an infinity"):
                dev.add_rows(nan_dev, groups=[0, 1])
            with pytest.raises(robot_mod.ArgError, match="device_id must be 0"):
                dev.add_rows(wrong_dev_id, groups=[0, 1])
            with pytest.raises(robot_mod.ArgError, match="float32"):
                dev.add_rows(wrong_dtype, groups=[0, 1])
            with pytest.raises(robot_mod.ArgError, match="contiguous"):
                dev.add_rows(bad_strides, groups=[0, 1])
            assert len(dev) == 48
        finally:
            non_unit.free()
            nan_dev.free()
            wrong_dev_id.free()
            wrong_dtype.free()
            bad_strides.free()
    finally:
        b0.free()
        b1.free()
        b2.free()
        dev.close()
        ref.close()


def test_gpu_moment_index_add_device_search_and_save_roundtrip(robot_mod, cuda_drv, tiny_lerobot, tmp_path):
    rng = np.random.default_rng(99)
    raw = rng.normal(size=(18, 8)).astype(np.float32)
    vecs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    episodes = np.repeat(np.arange(6, dtype=np.int64), 3)
    ts = np.tile(np.array([0.0, 0.2, 0.4], dtype=np.float64), 6)
    emb = {"model_id": "test/moment-gpu@1", "dim": 8, "normalized": True}

    ds = robot_mod.open(tiny_lerobot)
    c0 = cuda_drv.alloc_from_host(vecs[:9])
    c1 = cuda_drv.alloc_from_host(vecs[9:])
    bad_width = cuda_drv.alloc_from_host(np.ones((18, 9), dtype=np.float32))
    bad_norm = cuda_drv.alloc_from_host(np.ones((2, 8), dtype=np.float32))
    try:
        idx_host = robot_mod.MomentIndex(embedder=emb).add(ds, episodes, ts, vecs)
        idx_dev = robot_mod.MomentIndex(embedder=emb)
        idx_dev.add(ds, episodes[:9], ts[:9], c0)
        idx_dev.add(ds, episodes[9:], ts[9:], c1)
        assert len(idx_dev) == 18 and idx_dev.episode_count == 6

        # Width mismatch raises EmbedderMismatch; bad GPU norm raises ArgError without mutating table or _vi!
        with pytest.raises(robot_mod.EmbedderMismatch):
            idx_dev.add(ds, episodes, ts, bad_width)
        with pytest.raises(robot_mod.ArgError, match="not unit length"):
            idx_dev.add(ds, [0, 1], [0.1, 0.1], bad_norm)
        assert len(idx_dev) == 18

        # Search before .table / .save (vectors live ONLY on GPU inside _vi!)
        q = vecs[4]
        for unit in ("moment", "episode"):
            assert idx_dev.search(vector=q, k=4, unit=unit).to_pylist() == idx_host.search(vector=q, k=4, unit=unit).to_pylist()
        assert idx_dev.search(like=(ds.repo, 2), k=4).to_pylist() == idx_host.search(like=(ds.repo, 2), k=4).to_pylist()

        # Dataset.use_index + filtered ds.search(like=..., where=...) (VEC_GROUP_MEAN)
        ds.use_index(idx_dev)
        got_ds = ds.search(like=2, where="task = 'pick cube'", k=3, unit="episode").to_pylist()
        ds.use_index(idx_host)
        want_ds = ds.search(like=2, where="task = 'pick cube'", k=3, unit="episode").to_pylist()
        assert got_ds == want_ds

        # Materializing .table and saving to Parquet round-trips vectors bit-for-bit
        assert idx_dev.table.to_pylist() == idx_host.table.to_pylist()
        saved = idx_dev.save(tmp_path / "dev_pool.parquet")
        reopened = robot_mod.MomentIndex.open(saved)
        try:
            assert reopened.table.to_pylist() == idx_host.table.to_pylist()
        finally:
            reopened.close()
        idx_dev.close()
        idx_host.close()
    finally:
        c0.free()
        c1.free()
        bad_width.free()
        bad_norm.free()
        ds.close()
