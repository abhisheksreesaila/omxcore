"""F-237: the native moments index (`omx_index_*`, robot/index.py `MomentIndex`, `robot.load_index`, `ds.use_index` / `ds.search`)
equals the torch reference (robot/_ref/search.py `Index`) on the real pool, build/robotics/index.parquet (29,124 moments, 1,851
episodes of four datasets, saved before F-230: no embedder recorded):
- by one example, several examples, a vector and a phrase (a stub embedder), with and without `where` (SQL over the moments'
  columns, `t` included, and pyarrow Expressions), in both units, on the CPU and the GPU;
- the engine's `where` keeps the same moments DuckDB's does (the reference's filter);
- save / load: the `omxcore.embedder` metadata is read and written natively, byte for byte, and the files are byte-stable;
  a native save loads in the reference with the same answers; another model or width is EmbedderMismatch;
- an index built natively from two datasets (`omx_index_add` twice) searches as the reference's concatenated pool;
- an attached index is SQL table `moments`: `max(dot(vector, ?)) ... GROUP BY episode` equals `search(vector=..., unit="episode")`;
- refusals (missing / malformed files, k, unit, bad SQL, unknown examples).
Runs in the robotics env (torch for the reference); the GPU cases skip without one.
"""
import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from capi_common import build_lib, so100_root
from robot_common import INDEX, SO100, torch

pytestmark = pytest.mark.skipif(not INDEX.exists(), reason="no build/robotics/index.parquet (scripts/robotics/build_index.sh)")
STACK = "lerobot/svla_so100_stacking"


@pytest.fixture(scope="module")
def robot():
    build_lib()
    import omxcore.robot as r
    return r


@pytest.fixture(scope="module")
def ref():
    from omxcore.robot._ref.search import Index
    return Index.load(INDEX, device="cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def idx(robot):
    i = robot.load_index(INDEX)
    yield i
    i.close()


def devices(robot):
    from omxcore.robot import _lib
    return ["cpu", "cuda"] if _lib.gpu_available() else ["cpu"]


def same(got: pa.Table, want: list, unit: str, label=""):
    """Same rows and scores as the reference (its scores are rounded to 4 places; float32 sums in another order differ by ~1e-6,
    so ids must be equal wherever the neighbours' scores are clear of that)."""
    assert got.num_rows == len(want), (label, got.num_rows, len(want))
    gs, ws = np.array(got.column("score").to_pylist()), np.array([w["score"] for w in want])
    assert np.allclose(gs, ws, atol=2e-4), (label, gs[:5], ws[:5])
    rows = got.to_pylist()
    for i, w in enumerate(want):
        if any(abs(ws[i] - ws[j]) < 2e-4 for j in (i - 1, i + 1) if 0 <= j < len(ws)):
            continue
        g = rows[i]
        assert (g["dataset"], g["episode"], g["task"], g["robot"], g["row"]) == \
            (w["dataset"], w["episode"], w["task"], w["robot"], w["row"]), (label, i, g, w)
        if unit == "moment":
            assert g["t"] == w["t"], (label, i)


def query_vector(ref):
    q = ref.np[1234] * 0.6 + ref.np[20000] * 0.4
    return (q / np.linalg.norm(q)).astype(np.float32)


class Stub:
    """An embedder plugin with a fixed answer: the phrase path without a model."""
    name, version = "stub", "1.0"

    def __init__(self, vec, model_id="stub/model-1", normalized=True):
        self.vec, self.model_id, self.dim, self.normalized = vec, model_id, int(vec.size), normalized

    def embed_text(self, texts):
        return np.stack([self.vec] * len(texts))


# ---- equality with the reference --------------------------------------------------------------------------------------

WHERES = [None, "robot = 'panda'", "seconds > 12 AND task LIKE '%put%'", "dataset <> 'lerobot/libero' OR episode < 40"]


def test_open_reads_the_pool(robot, idx, ref):
    assert len(idx) == len(ref) == 29124 and idx.episode_count == len(ref.ep_keys) == 1851 and idx.dim == 768
    assert idx.embedder is None and idx.embedder_json == ""          # saved before F-230
    t = idx.table
    assert t.column_names == ["dataset", "robot", "episode", "t", "task", "seconds", "vector"]
    for c in ("episode", "t", "seconds"):
        assert t.column(c).to_pylist() == ref.table.column(c).to_pylist()
    assert t.column("dataset").cast(pa.string()).to_pylist() == ref.table.column("dataset").to_pylist()
    v = t.column("vector").combine_chunks()
    assert np.array_equal(v.values.to_numpy().reshape(len(t), 768), ref.np)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_by_example_equals_the_reference(robot, idx, ref, dev):
    if dev not in devices(robot):
        pytest.skip("no GPU")
    e0, e1, e2 = ref.ep_keys[7], ref.ep_keys[1700], ref.ep_keys[1802]          # LIBERO, LIBERO, SO-100
    for w in WHERES:
        same(idx.search(like=e0, k=24, where=w, device=dev), ref.search(e0, k=24, where=w), "episode", (dev, "one", w))
        same(idx.search(like=[e1, e2], k=30, where=w, device=dev), ref.search([e1, e2], k=30, where=w), "episode",
             (dev, "two", w))
        same(idx.search(like=e1, k=40, unit="moment", where=w, device=dev),
             ref.search(e1, k=40, unit="moment", where=w), "moment", (dev, "moment", w))
    for w in ("t < 3", "t >= 2.5 AND robot = 'so100'", "t > 1 AND seconds < 20"):           # `t`: moments
        same(idx.search(like=e0, k=50, unit="moment", where=w, device=dev), ref.search(e0, k=50, unit="moment", where=w),
             "moment", (dev, w))
    hits = idx.search(like=e0, k=512, device=dev)
    assert e0 not in list(zip(hits["dataset"].to_pylist(), hits["episode"].to_pylist()))
    kept = idx.search(like=e0, k=512, exclude_examples=False, device=dev)
    assert kept.to_pylist()[0]["episode"] == e0[1]                         # an episode is most like itself


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_by_vector_and_phrase_equal_the_reference(robot, idx, ref, dev):
    if dev not in devices(robot):
        pytest.skip("no GPU")
    q = query_vector(ref)
    for w in WHERES:
        same(idx.search(vector=q, k=10, where=w, device=dev), ref.search(q, k=10, where=w), "episode", (dev, w))
        same(idx.search(vector=q, k=60, unit="moment", where=w, device=dev), ref.search(q, k=60, unit="moment", where=w),
             "moment", (dev, w))
    for w in ("t < 2", "t BETWEEN 1.5 AND 4 AND task LIKE '%bowl%'"):
        same(idx.search(vector=q, k=60, unit="moment", where=w, device=dev), ref.search(q, k=60, unit="moment", where=w),
             "moment", (dev, w))
    for e in (pc.field("robot") == "panda", (pc.field("seconds") > 14) & (pc.field("t") < 3)):
        same(idx.search(vector=q, k=30, unit="moment", where=e, device=dev), ref.search(q, k=30, unit="moment", where=e),
             "moment", (dev, str(e)))
    same(idx.search(vector=q, k=10, where=pc.field("robot") == "panda", device=dev),
         ref.search(q, k=10, where=pc.field("robot") == "panda"), "episode", dev)
    from omxcore.robot._ref.search import Index
    stub = Stub(q)
    r2 = Index(ref.table, device=ref.device, embedder=stub)
    same(idx.search(phrase="put the bowl on the plate", embedder=stub, k=12, device=dev),
         r2.search("put the bowl on the plate", k=12), "episode", (dev, "phrase"))
    same(idx.search(phrase="x", embedder=stub, k=12, unit="moment", where="t < 4", device=dev),
         r2.search("x", k=12, unit="moment", where="t < 4"), "moment", (dev, "phrase moment"))


def test_t_in_an_episode_search(robot, idx, ref):
    """Beyond the reference (its episodes table has no `t`): unit episode with `t` in where ranks each episode by its best
    moment that passes, the same as a NumPy computation of that rule."""
    q = query_vector(ref)
    got = idx.search(vector=q, k=20, where="t < 2")
    t = ref.table.column("t").to_numpy()
    s = ref.np @ q
    s[t >= 2] = -np.inf
    best = np.full(len(ref.ep_keys), -np.inf)
    np.maximum.at(best, ref.ep_of, s)
    order = np.argsort(-best, kind="stable")[:20]
    assert got.column("row").to_pylist()[:5] == order[:5].tolist()
    assert np.allclose(got.column("score").to_numpy(), best[order], atol=1e-4)


def test_where_masks_equal_duckdb(robot, ref):
    """The engine's filter keeps the moments DuckDB keeps for the same SQL (the reference's `where`): read back through an
    attached dataset's `moments` table, which is the same filter path."""
    if so100_root() is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    duckdb = pytest.importorskip("duckdb")
    mine = ref.table.drop_columns(["vector"]).filter(pc.field("dataset") == SO100)
    with robot.open(SO100) as ds:
        ds.use_index(INDEX)
        for w in ("t < 3", "t > 1.5 AND seconds < 20", "task LIKE '%cube%' OR episode IN (3, 9, 11)", "NOT (t BETWEEN 2 AND 5)",
                  "episode % 7 = 1 AND t <> 0"):
            got = ds.sql(f"SELECT episode, t FROM moments WHERE {w} ORDER BY episode, t")
            con = duckdb.connect()
            con.register("m", mine)
            want = con.execute(f"SELECT episode, t FROM m WHERE {w} ORDER BY episode, t").to_arrow_table()
            assert got.column("episode").to_pylist() == want.column("episode").to_pylist(), w
            assert got.column("t").to_pylist() == want.column("t").to_pylist(), w


# ---- the dataset facade -------------------------------------------------------------------------------------------------

def test_dataset_search_is_the_index_limited_to_it(robot, ref):
    if so100_root() is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    mine = f"dataset = '{SO100}'"
    with robot.open(SO100) as ds:
        assert ds.index is None
        with pytest.raises(robot.NoIndexError):
            ds.table("moments")
        ds.use_index(INDEX)
        assert isinstance(ds.index, robot.MomentIndex) and len(ds.index) == 29124
        same(ds.search(like=3, k=10, where="seconds > 12"), ref.search((SO100, 3), k=10, where=mine + " AND seconds > 12"),
             "episode")
        same(ds.search(like=3, k=20, unit="moment", where="t > 2"), ref.search((SO100, 3), k=20, unit="moment",
                                                                              where=mine + " AND t > 2"), "moment")
        v = ref.np[ref.table["dataset"].to_pylist().index(SO100) + 40]
        same(ds.search(vector=v, k=30, unit="moment", where="t < 1"), ref.search(v, k=30, unit="moment", where=mine + " AND t < 1"),
             "moment")
        eps = ds.index.table.filter(pc.field("dataset") == SO100)
        n_ep = len(set(eps.column("episode").to_pylist()))
        m = np.zeros(n_ep, bool)
        m[::2] = True
        got = ds.search(vector=v, k=50, where=m)
        assert got.num_rows == m.sum()
        mom = ds.table("moments")
        assert mom.num_rows == eps.num_rows and mom.column_names == ["dataset", "robot", "episode", "t", "task", "seconds", "vector"]
        with pytest.raises(robot.ArgError, match="takes episodes of"):
            ds.search(like=("lerobot/libero", 3))
        with pytest.raises(robot.ArgError, match="no moments"):
            ds.search(like=4000)


def test_attached_index_is_sql_table_moments(robot, ref):
    if so100_root() is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    with robot.open(SO100) as ds:
        ds.use_index(INDEX)
        v = ref.np[ref.table["dataset"].to_pylist().index(SO100) + 40]
        for w in ("", " WHERE t < 3"):
            sql = ds.sql(f"SELECT episode, max(dot(vector, ?)) AS s FROM moments{w} GROUP BY episode ORDER BY s DESC LIMIT 12", v)
            hits = ds.search(vector=v, k=12, where=w[7:] or None)
            assert sql.column("episode").to_pylist() == hits.column("episode").to_pylist(), w
            assert np.allclose(sql.column("s").to_numpy(), hits.column("score").to_numpy(), atol=1e-6), w


# ---- save / load ------------------------------------------------------------------------------------------------------------

def test_save_load_is_byte_stable_and_the_reference_reads_it(robot, idx, ref, tmp_path):
    from omxcore.robot._ref.search import Index
    q = query_vector(ref)
    # a pool saved by the reference with an embedder recorded: the native side reads the key-value metadata
    info = {"model_id": "google/embeddinggemma-300m", "dim": 768, "normalized": True}
    r1 = Index(ref.table, device="cpu")
    r1.embedder_info = dict(info)
    r1.save(tmp_path / "ref.parquet")
    raw = pq.read_schema(tmp_path / "ref.parquet").metadata[b"omxcore.embedder"]
    a = robot.load_index(tmp_path / "ref.parquet")
    assert a.embedder == info and a.embedder_json.encode() == raw
    a.save(tmp_path / "a.parquet")
    b = robot.load_index(tmp_path / "a.parquet")
    b.save(tmp_path / "b.parquet")
    assert pq.read_schema(tmp_path / "a.parquet").metadata[b"omxcore.embedder"] == raw     # the bytes as read
    assert (tmp_path / "a.parquet").read_bytes() == (tmp_path / "b.parquet").read_bytes()  # load + save is stable
    # the native file is the reference's format: pyarrow reads the same table, the reference searches it the same
    back = pq.read_table(tmp_path / "a.parquet")
    assert back.schema.field("vector").type == pa.list_(pa.float32(), 768)
    for c in ("dataset", "robot", "episode", "t", "task", "seconds"):          # (the engine marks columns without NULLs required)
        assert back.column(c).to_pylist() == ref.table.column(c).to_pylist(), c
    assert np.array_equal(back.column("vector").combine_chunks().values.to_numpy().reshape(len(back), 768), ref.np)
    r2 = Index.load(tmp_path / "a.parquet", device="cpu")
    assert r2.embedder_info == info
    same(b.search(vector=q, k=15), r2.search(q, k=15), "episode")
    # one saved before F-230 (no embedder) stays without one
    idx.save(tmp_path / "none.parquet")
    assert b"omxcore.embedder" not in (pq.read_schema(tmp_path / "none.parquet").metadata or {})
    # an index made here records the plugin too, and the reference reads it
    c = robot.MomentIndex(embedder=Stub(q))
    assert c.embedder == {"model_id": "stub/model-1", "dim": 768, "normalized": True, "plugin": "stub", "plugin_version": "1.0"}
    assert len(c) == 0 and c.search(vector=q, k=3).num_rows == 0


def test_embedder_mismatch(robot, ref, tmp_path):
    from omxcore.robot._ref.search import Index
    q = query_vector(ref)
    r1 = Index(ref.table, device="cpu")
    r1.embedder_info = {"model_id": "google/embeddinggemma-300m", "dim": 768, "normalized": True}
    r1.save(tmp_path / "rec.parquet")
    a = robot.load_index(tmp_path / "rec.parquet")
    with pytest.raises(robot.EmbedderMismatch, match="embedded by google/embeddinggemma-300m"):
        a.search(phrase="a cube", embedder=Stub(q))                       # another model
    with pytest.raises(robot.EmbedderMismatch):
        a.check_embedder({"model_id": "google/embeddinggemma-300m", "dim": 768, "normalized": False})
    a.check_embedder({"model_id": "google/embeddinggemma-300m", "dim": 768, "normalized": True})
    with pytest.raises(robot.EmbedderMismatch, match="768-wide"):
        a.search(vector=np.ones(5, np.float32))
    with pytest.raises(robot.EmbedderMismatch):
        robot.load_index(INDEX).check_embedder(Stub(np.ones(512, np.float32)))      # none recorded: the width still counts
    # a record of another width than the vectors is a malformed file
    t = ref.table.replace_schema_metadata({b"omxcore.embedder": json.dumps({"model_id": "m", "dim": 512, "normalized": True}).encode()})
    pq.write_table(t, tmp_path / "bad.parquet")
    with pytest.raises(robot.FormatError, match="512-d"):
        robot.load_index(tmp_path / "bad.parquet")
    pq.write_table(ref.table.replace_schema_metadata({b"omxcore.embedder": b"{not json"}), tmp_path / "bad2.parquet")
    with pytest.raises(robot.FormatError, match="omxcore.embedder"):
        robot.load_index(tmp_path / "bad2.parquet")


# ---- built natively from datasets ------------------------------------------------------------------------------------------

def test_two_datasets_added_search_as_the_concatenated_pool(robot, ref):
    from omxcore.robot._ref.search import Index
    from capi_common import HUB
    if so100_root() is None or not (HUB / "datasets--lerobot--svla_so100_stacking").exists():
        pytest.skip("SO-100 pick-place / stacking are not in the Hugging Face cache")
    pool = ref.table.filter(pc.is_in(pc.field("dataset"), pa.array([SO100, STACK])))
    built = robot.MomentIndex(dim=768)
    for name in (SO100, STACK):
        part = pool.filter(pc.field("dataset") == name)
        v = part.column("vector").combine_chunks().values.to_numpy().reshape(len(part), 768)
        with robot.open(name) as ds:
            built.add(ds, part.column("episode").to_numpy(), part.column("t").to_numpy(), v)
    assert len(built) == len(pool) and built.episode_count == len(set(zip(pool["dataset"].to_pylist(), pool["episode"].to_pylist())))
    mine = built.table
    for c in ("dataset", "robot", "episode", "t", "task"):
        got = mine.column(c)
        got = got.cast(pa.string()) if pa.types.is_dictionary(got.type) else got
        assert got.to_pylist() == pool.column(c).to_pylist(), c
    assert np.allclose(mine.column("seconds").to_numpy(), pool.column("seconds").to_numpy())
    r = Index(pool, device="cpu")
    q = query_vector(ref)
    same(built.search(vector=q, k=20), r.search(q, k=20), "episode")
    same(built.search(like=[(SO100, 3), (STACK, 5)], k=20), r.search([(SO100, 3), (STACK, 5)], k=20), "episode")
    same(built.search(like=(STACK, 5), k=40, unit="moment", where="t < 3"), r.search((STACK, 5), k=40, unit="moment", where="t < 3"),
         "moment")
    with robot.open(SO100) as ds:
        with pytest.raises(robot.ArgError, match="no episode 99999"):
            built.add(ds, [99999], [0.0], np.zeros((1, 768), np.float32))
        with pytest.raises(robot.ArgError, match="not finite"):
            built.add(ds, [3], [float("nan")], np.zeros((1, 768), np.float32))
        with pytest.raises(robot.EmbedderMismatch):
            built.add(ds, [3], [0.0], np.zeros((1, 4), np.float32))
        n = robot.MomentIndex(embedder=Stub(np.ones(768, np.float32) / np.sqrt(768)))
        with pytest.raises(robot.ArgError, match="normalised"):
            n.add(ds, [3], [0.0], np.ones((1, 768), np.float32))
        assert len(n) == 0 and len(built) == len(pool)                     # nothing added on a refusal


# ---- refusals ---------------------------------------------------------------------------------------------------------------

def test_refusals(robot, idx, ref, tmp_path):
    q = query_vector(ref)
    with pytest.raises(robot.FileError):
        robot.load_index(tmp_path / "missing.parquet")
    pq.write_table(pa.table({"a": [1, 2]}), tmp_path / "other.parquet")
    with pytest.raises(robot.FormatError, match="`dataset` is missing"):
        robot.load_index(tmp_path / "other.parquet")
    (tmp_path / "junk.parquet").write_bytes(b"not parquet at all")
    with pytest.raises(robot.FormatError):
        robot.load_index(tmp_path / "junk.parquet")
    with pytest.raises(robot.ArgError, match="exactly one"):
        idx.search(like=ref.ep_keys[0], vector=q)
    with pytest.raises(robot.ArgError, match="k 0"):
        idx.search(vector=q, k=0)
    with pytest.raises(robot.ArgError, match="unit"):
        idx.search(vector=q, unit="frame")
    with pytest.raises(robot.ArgError, match="SQL error"):
        idx.search(vector=q, where="robot = = 'x'")
    with pytest.raises(robot.ArgError):
        idx.search(vector=q, where="no_such_column > 1")
    with pytest.raises(robot.ArgError, match="one boolean"):
        idx.search(vector=q, where="1 = 1 ORDER BY t")
    with pytest.raises(robot.ArgError):
        idx.search(vector=q, where="episode IN (SELECT episode FROM moments)")
    with pytest.raises(robot.ArgError, match="no moments"):
        idx.search(like=("lerobot/libero", 10 ** 6))
    with pytest.raises(robot.ArgError, match="4 datasets"):
        idx.search(like=3)
    with pytest.raises(robot.ArgError):
        idx.search(vector=np.full(768, np.nan, np.float32))
    assert idx.search(vector=q, where="seconds > 1e9").num_rows == 0
    assert idx.search(vector=q, where=np.zeros(len(idx), bool)).num_rows == 0
    closed = robot.load_index(INDEX)
    closed.close()
    with pytest.raises(robot.ClosedError):
        closed.search(vector=q)


def test_search_timings(robot, idx, ref):
    """Warm search on the 29,124-moment pool, printed for the record (the asserts are loose: the speed claim is F-232's)."""
    q = query_vector(ref)
    e = ref.ep_keys[1700]
    out = {}
    for dev in devices(robot):
        for label, f in (("vector", lambda: idx.search(vector=q, k=10, device=dev)),
                         ("vector_moment", lambda: idx.search(vector=q, k=50, unit="moment", device=dev)),
                         ("example", lambda: idx.search(like=e, k=24, device=dev)),
                         ("example_where", lambda: idx.search(like=e, k=24, where="robot = 'panda'", device=dev)),
                         ("vector_where_t", lambda: idx.search(vector=q, k=50, unit="moment", where="t < 3", device=dev))):
            f()
            ts = []
            for _ in range(15):
                a = time.perf_counter()
                f()
                ts.append(time.perf_counter() - a)
            out[f"{dev}/{label}"] = round(min(ts) * 1e3, 3)
    print("F-237 native search ms (best of 15):", out)
    assert all(v < 200 for v in out.values()), out


def test_threads_searching_one_index(robot, ref):
    """F-237 review: 8 threads searching one index on the GPU aborted the process (ctypes releases the GIL; the handle is one thread
    at a time). The facade serialises calls on an index: every thread gets the single-thread answer, on a fresh index too."""
    import threading
    q = query_vector(ref)
    for dev in devices(robot):
        fresh = robot.load_index(INDEX)                  # fresh: the first searches also race to build the device copy
        got, errors = [], []

        def run():
            try:
                for _ in range(10):
                    got.append(fresh.search(vector=q, k=20, device=dev).to_pylist())
            except Exception as e:                       # noqa: BLE001
                errors.append(e)
        ts = [threading.Thread(target=run) for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert not errors, errors
        want = fresh.search(vector=q, k=20, device=dev).to_pylist()
        assert len(got) == 80 and all(g == want for g in got), dev
        fresh.close()
