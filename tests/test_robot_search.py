"""M3: search on the GPU equals a NumPy brute force (ties by row id, filters applied), and answers the pool in < 1 s warm.
The brute-force checks run on the reference Index (the oracle, tests/reference/robot_ref) and on the deprecated
`omxcore.robot.search.Index`, the engine's index underneath (F-243); the pool checks use the oracle's episode table."""
import time
import warnings

import numpy as np
import pyarrow.dataset as pads
import pytest

from robot_common import INDEX, torch
from robot_ref.search import Index, moments_table

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from omxcore.robot.search import Index as NativeIndex

IMPLS = {"reference": Index, "native": NativeIndex}


def _random_index(n_eps=60, per=7, dim=768, seed=0, device="cuda", impl="reference"):
    rng = np.random.default_rng(seed)
    n = n_eps * per
    v = rng.standard_normal((n, dim)).astype(np.float32)
    v[5] = v[3]                      # exact ties
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ds = ["a" if e % 3 else "b" for e in range(n_eps) for _ in range(per)]
    t = moments_table(ds, ["so100" if d == "a" else "panda" for d in ds], [e for e in range(n_eps) for _ in range(per)],
                      [float(i) for _ in range(n_eps) for i in range(per)], [f"task{e % 5}" for e in range(n_eps) for _ in range(per)],
                      [float(per)] * n, v)
    return IMPLS[impl](t, device=device), v


def _ref_top(scores, k):
    ids = np.arange(len(scores))
    keep = np.isfinite(scores)
    o = np.lexsort((ids[keep], -scores[keep]))
    return ids[keep][o][:k]


@pytest.mark.parametrize("impl", list(IMPLS))
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_moment_vector_search_equals_numpy(device, impl):
    idx, v = _random_index(device=device, impl=impl)
    q = v[3]
    got = [r["row"] for r in idx.search(q, k=12, unit="moment")]
    assert got == list(_ref_top(v @ q, 12))
    assert got[:2] == [3, 5]          # the tie goes to the lower row id


@pytest.mark.parametrize("impl", list(IMPLS))
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_filters_sql_and_expression(device, impl):
    idx, v = _random_index(device=device, impl=impl)
    q = v[40]
    s = (v @ q).astype(np.float64)
    keep = np.array([d == "b" and t >= 2 for d, t in zip(idx.table["dataset"].to_pylist(), idx.table["t"].to_pylist())])
    want = list(_ref_top(np.where(keep, s, -np.inf), 10))
    assert [r["row"] for r in idx.search(q, k=10, unit="moment", where="dataset = 'b' AND t >= 2")] == want
    expr = (pads.field("dataset") == "b") & (pads.field("t") >= 2)
    assert [r["row"] for r in idx.search(q, k=10, unit="moment", where=expr)] == want


@pytest.mark.parametrize("impl", list(IMPLS))
def test_episode_by_example_equals_numpy(impl):
    idx, v = _random_index(impl=impl)
    eps = np.array(idx.table["episode"].to_pylist())
    mean = np.stack([v[eps == e].mean(0) for e in range(60)])
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    q = mean[[4, 10]].mean(0)
    q /= np.linalg.norm(q)
    s = mean @ q
    s[[4, 10]] = -np.inf
    s[np.array([e % 3 == 0 for e in range(60)])] = -np.inf     # dataset 'b' only is e % 3 == 0: keep 'a'
    got = [r["episode"] for r in idx.search([("a", 4), ("a", 10)], k=8, where="dataset = 'a'")]
    assert got == list(_ref_top(s, 8))
    best = np.full(60, -np.inf)
    np.maximum.at(best, eps, v @ q)
    assert [r["episode"] for r in idx.search(q, k=8)] == list(_ref_top(best, 8))


@pytest.mark.skipif(not INDEX.exists(), reason="no build/robotics/index.parquet (scripts/robotics/build_index.sh)")
def test_the_pool_answers_under_a_second_and_by_example_finds_its_task():
    idx = Index.load(INDEX)
    idx.search(idx.ep_keys[0], k=10)
    idx.search("a robot arm opens a drawer", k=10)            # warm: model loaded, vectors on the GPU
    a = time.perf_counter()
    r = idx.search("a robot arm opens a drawer", k=10, where="robot = 'panda'")
    phrase_s = time.perf_counter() - a
    a = time.perf_counter()
    r = idx.search(idx.ep_keys[0], k=10)
    example_s = time.perf_counter() - a
    print(f"pool {len(idx)} moments / {len(idx.ep_keys)} episodes: phrase {phrase_s * 1e3:.0f} ms, example {example_s * 1e3:.0f} ms")
    assert phrase_s < 1.0 and example_s < 1.0
    # by example over the pool: R-precision (M0 measured 0.75 on 150 episodes)
    task = dict(zip(idx.ep_keys, idx.episodes["task"].to_pylist()))
    rp = []
    for key in idx.ep_keys:
        rel = sum(task[k] == task[key] and k[0] == key[0] for k in idx.ep_keys) - 1
        if rel:
            got = idx.search(key, k=rel)
            rp.append(sum(task[(x["dataset"], x["episode"])] == task[key] for x in got) / rel)
    print(f"by example R-precision {np.mean(rp):.3f} over {len(rp)} episodes")
    assert np.mean(rp) >= 0.6
