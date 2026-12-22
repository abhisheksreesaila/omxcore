"""F-232 area 2: exact top-k vector search: the engine (native VectorIndex, SQL nearest-k) vs FAISS, LanceDB and torch.

    pixi run -e robotics python scripts/bench/robotics/search.py [--quick] [--tools ...] [--sizes pool30k,rand1m_768,...]

Pools (vectors generated deterministically, stored under ~/.cache/f232-bench/vectors, never in the repo):
  pool30k      build/robotics/index.parquet: 29,124 EmbeddingGemma moments (768-d), groups = episodes (1,851)
  rand1m_768   1,000,000 random unit vectors, 768-d (3.1 GB float32), groups of 100 rows
  rand1m_64    1,000,000 x 64
  rand10m_64   10,000,000 x 64 (2.6 GB)
  (10M x 768 is 30.7 GB of float32: past the 3090's 24 GB, so no exact GPU index can hold it; not run)
  --quick: pool30k, rand100k_64, rand50k_768.
Every row has a `tag` 0..9 (seeded, uniform): the filters are tag = 0 (~10% of rows) and tag < 5 (~50%).

Cases per pool: k 10 and 100, each with no filter / 10% / 50%; and "by example" (rank groups by their normalised mean
vector against an example group's, the example left out; k 10). The query vectors are the same float32 values for
every tool (random unit vectors; for by-example the example group's normalised mean, computed once in float64).

Tools (each in its own process, the pool loaded and indexed before timing; build time reported separately):
  engine_gpu / engine_cpu   omxcore.robot.native.VectorIndex: build(gpu), search(q, k, unit, bitmap=, exclude=); the
                            filter is given as the packed row bitmap (prepared once, as the FAISS selector is)
  engine_sql_gpu / engine_sql_cpu  SQL nearest-k through mojo/tools/sql_probe (`SELECT id FROM t WHERE tag = 0 ORDER BY
                            dot(v, ?) DESC LIMIT k`, the DeviceTable attached on the GPU, as an app keeps one): the time is
                            the engine's own per-statement ms over --repeat runs in one process (the file read before);
                            rows only (no group-mean unit in SQL), fewer queries (a process a query)
  faiss_gpu                 GpuIndexFlatIP (exact), StandardGpuResources; filtered: a GpuIndexFlatIP per filter over the rows
                            that pass, built ahead (the GPU index ignores SearchParameters(sel=...) silently: measured);
                            by example: a second GpuIndexFlatIP over the normalised group means, k+1 then the example dropped
  faiss_cpu                 IndexFlatIP, all cores (OpenMP), the same selector
  torch_gpu                 V @ q, torch.where(mask, s, -inf), topk (float32, TF32 off); group means held on the GPU
  lancedb_flat              LanceDB, exact (bypass_vector_index), distance "dot", where(..., prefilter=True)
  lancedb_ivf               LanceDB IVF_FLAT index (approximate: recall@k reported, not counted as equal), pools >= 1M
Answer check (in the parent, float64): a tool's ids must be k distinct rows (groups) that pass the filter, the example
not among them, whose exact scores sorted equal the exact top-k scores within 2e-5 (ties within float rounding allowed).
Times: per-query latency, median (min-max) over repeats x queries, one query at a time (batch 1).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402

SCORE_TOL = 2e-5
QUERIES = 8
SQL_QUERIES = 2
GROUP = 100
FILTERS = {"none": None, "f10": ("tag = 0", lambda t: t == 0), "f50": ("tag < 5", lambda t: t < 5)}
VEC = C.CACHE / "vectors"


# --- the pools --------------------------------------------------------------------------------------------------

def _rand_spec(name):
    n, d = name[len("rand"):].split("_")
    n = int(n.replace("k", "000").replace("m", "000000"))
    return n, int(d)


def ensure_pool(name: str) -> Path:
    """vectors.npy (float32 n x d), groups.npy (int64), tags.npy (int64), table.parquet (id, grp, tag, v) under the cache."""
    d = VEC / name
    if (d / "table.parquet").exists():
        return d
    import pyarrow as pa
    import pyarrow.parquet as pq
    d.mkdir(parents=True, exist_ok=True)
    if name == "pool30k":
        t = pq.read_table(C.index_parquet())
        v = t["vector"].combine_chunks()
        vec = v.values.to_numpy(zero_copy_only=False).reshape(len(t), v.type.list_size).astype(np.float32)
        keys = list(zip(t["dataset"].to_pylist(), t["episode"].to_pylist()))
        first = {}
        groups = np.array([first.setdefault(k, len(first)) for k in keys], np.int64)
    else:
        n, dim = _rand_spec(name)
        rng = np.random.default_rng(232_000 + dim)
        vec = np.lib.format.open_memmap(d / "vectors.tmp.npy", mode="w+", dtype=np.float32, shape=(n, dim))
        for a in range(0, n, 1_000_000):
            b = min(a + 1_000_000, n)
            x = rng.standard_normal((b - a, dim), dtype=np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            vec[a:b] = x
        vec.flush()
        groups = np.arange(n, dtype=np.int64) // GROUP
    n = len(vec)
    tags = np.random.default_rng(7).integers(0, 10, n).astype(np.int64)
    if name == "pool30k":
        np.save(d / "vectors.npy", vec)
    else:
        del vec
        (d / "vectors.tmp.npy").rename(d / "vectors.npy")
        vec = np.load(d / "vectors.npy", mmap_mode="r")
    np.save(d / "groups.npy", groups)
    np.save(d / "tags.npy", tags)
    w = None
    for a in range(0, n, 1_000_000):
        b = min(a + 1_000_000, n)
        chunk = np.ascontiguousarray(vec[a:b])
        tb = pa.table({"id": pa.array(np.arange(a, b), pa.int64()), "grp": pa.array(groups[a:b]),
                       "tag": pa.array(tags[a:b]),
                       "v": pa.FixedSizeListArray.from_arrays(pa.array(chunk.reshape(-1)), chunk.shape[1])})
        if w is None:
            w = pq.ParquetWriter(d / "table.tmp.parquet", tb.schema, compression="none")
        w.write_table(tb, row_group_size=256 * 1024)
    w.close()
    (d / "table.tmp.parquet").rename(d / "table.parquet")
    return d


def load_pool(d: Path, mmap=False):
    return (np.load(d / "vectors.npy", mmap_mode="r" if mmap else None), np.load(d / "groups.npy"), np.load(d / "tags.npy"))


def group_means(vec, groups):
    """Normalised mean of each group's rows (float64 sums), groups 0..G-1."""
    G = int(groups.max()) + 1
    s = np.zeros((G, vec.shape[1]), np.float64)
    for a in range(0, len(vec), 1_000_000):
        np.add.at(s, groups[a:a + 1_000_000], np.asarray(vec[a:a + 1_000_000], np.float64)) if len(vec) < 2_000_000 \
            else _add_sorted(s, groups[a:a + 1_000_000], np.asarray(vec[a:a + 1_000_000], np.float64))
    s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-30)
    return s


def _add_sorted(s, g, x):
    """np.add.at for row-ordered group ids (the random pools), with reduceat: much faster on millions of rows."""
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    s[g[starts]] += np.add.reduceat(x, starts, axis=0)


def make_queries(name, vec, groups):
    rng = np.random.default_rng(99)
    q = rng.standard_normal((QUERIES, vec.shape[1]))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    G = int(groups.max()) + 1
    examples = [int(x) for x in rng.choice(G, 4, replace=False)]
    gm = group_means(vec, groups)
    ex_q = np.stack([gm[e] / np.linalg.norm(gm[e]) for e in examples])
    return q.astype(np.float32), examples, ex_q.astype(np.float32)


def cases(k_list=(10, 100)):
    out = [{"case": f"k{k}_{f}", "unit": "rows", "k": k, "filter": f} for k in k_list for f in FILTERS]
    out.append({"case": "by_example_k10", "unit": "group_mean", "k": 10, "filter": "none"})
    return out


# --- the reference check -----------------------------------------------------------------------------------------

def exact_scores(vec, q64, rows=None):
    if rows is not None:
        return np.asarray(vec[rows], np.float64) @ q64
    out = np.empty(len(vec), np.float64)
    for a in range(0, len(vec), 1_000_000):
        out[a:a + 1_000_000] = np.asarray(vec[a:a + 1_000_000], np.float64) @ q64
    return out


def check(ids, case, qi, ctx) -> tuple[bool, str]:
    k = case["k"]
    ids = np.asarray(ids, np.int64)
    if len(ids) != k or len(set(ids.tolist())) != k:
        return False, f"query {qi}: {len(ids)} ids, {len(set(ids.tolist()))} distinct, {k} wanted"
    if case["unit"] == "group_mean":
        ex = ctx["examples"][qi]
        all_s = ctx["gm"] @ ctx["ex_q"][qi].astype(np.float64)
        all_s[ex] = -np.inf
        if ex in ids:
            return False, f"query {qi}: the example group {ex} answered"
    else:
        all_s = ctx["scores"][qi].copy()
        f = FILTERS[case["filter"]]
        if f is not None:
            keep = f[1](ctx["tags"])
            if not keep[ids].all():
                return False, f"query {qi}: {int((~keep[ids]).sum())} ids fail the filter"
            all_s[~keep] = -np.inf
    want = np.sort(np.partition(all_s, -k)[-k:])[::-1]
    got = np.sort(all_s[ids])[::-1]
    err = float(np.max(np.abs(got - want)))
    return err <= SCORE_TOL, f"query {qi}: max score gap {err:.2e}"


def recall(ids, case, qi, ctx) -> float:
    k = case["k"]
    all_s = ctx["scores"][qi].copy()
    f = FILTERS[case["filter"]]
    if f is not None:
        all_s[~f[1](ctx["tags"])] = -np.inf
    kth = np.sort(np.partition(all_s, -k)[-k:])[0]
    ids = np.asarray(ids, np.int64)
    return float((all_s[ids] >= kth - SCORE_TOL).sum() / k) if len(ids) else 0.0


# --- tools ----------------------------------------------------------------------------------------------------------

def _time_queries(search, qs, repeats):
    """Each query once (warm-up, answers kept), then `repeats` rounds over all queries, each query timed alone."""
    import common
    answers = [search(q, i) for i, q in enumerate(qs)]
    common.sync_cuda()
    ts = []
    for _ in range(repeats):
        for i, q in enumerate(qs):
            t0 = time.perf_counter()
            search(q, i)
            common.sync_cuda()
            ts.append((time.perf_counter() - t0) * 1e3)
    return answers, C.summarize(ts)


def _setup(cfg):
    d = Path(cfg["pool_dir"])
    vec, groups, tags = load_pool(d)
    qs = np.asarray(cfg["queries"], np.float32)
    exq = np.asarray(cfg["ex_queries"], np.float32)
    return d, vec, groups, tags, qs, exq


def tool_engine(cfg, gpu: bool):
    native = C.import_native()
    d, vec, groups, tags, qs, exq = _setup(cfg)
    t0 = time.perf_counter()
    idx = native.VectorIndex(vec.shape[1])
    idx.add_rows(vec, groups)
    idx.build(gpu=gpu)
    build = (time.perf_counter() - t0) * 1e3
    dev = "gpu" if gpu else "cpu"
    bitmaps = {f: (None if spec is None else native.bitmap(spec[1](tags))) for f, spec in FILTERS.items()}
    out = {}
    for c in cfg["cases"]:
        if c["unit"] == "group_mean":
            ex = cfg["examples"]
            fn = lambda q, i, c=c: idx.search(q, k=c["k"], unit="group_mean", exclude=[ex[i]], device=dev)[0]
            ans, t = _time_queries(fn, exq, cfg["repeats"])
        else:
            bm = bitmaps[c["filter"]]
            fn = lambda q, i, c=c, bm=bm: idx.search(q, k=c["k"], bitmap=bm, device=dev)[0]
            ans, t = _time_queries(fn, qs, cfg["repeats"])
        out[c["case"]] = {"ids": [a.tolist() for a in ans], "time": t}
    return {"build_ms": round(build, 1), "cases": out,
            "setup": f"VectorIndex(dim).add_rows(vectors, groups).build(gpu={gpu}); search(device='{dev}', bitmap=packed filter)"}


def tool_engine_sql(cfg, gpu: bool):
    probe = C.ROOT / "build" / "sql_probe"
    if not probe.exists():
        raise FileNotFoundError(f"{probe}: build it with `pixi run bash scripts/mojo_build.sh mojo/tools/sql_probe.mojo build/sql_probe`")
    path = Path(cfg["pool_dir"]) / "table.parquet"
    qs = np.asarray(cfg["queries"], np.float32)[:SQL_QUERIES]
    out = {}
    for c in cfg["cases"]:
        if c["unit"] != "rows":
            continue
        where = "" if FILTERS[c["filter"]] is None else f" WHERE {FILTERS[c['filter']][0]}"
        sql = f"SELECT id FROM t{where} ORDER BY dot(v, ?) DESC LIMIT {c['k']}"
        ids, times, notes = [], [], []
        for q in qs:
            cmd = [str(probe), "--mode", "table", "--repeat", str(cfg["repeats"] + 1), "--param",
                   ",".join(repr(float(x)) for x in q)]
            cmd += ["--device", "gpu", "--attach"] if gpu else ["--device", "cpu"]
            p = subprocess.run(cmd + [sql, f"t={path}"], capture_output=True, text=True)
            r = json.loads(p.stdout) if p.stdout.strip() else {"error": p.stderr[-500:]}
            if "error" in r:
                raise RuntimeError(f"sql_probe: {r['error']}")
            ids.append([row[0] for row in r["rows"]])
            times += r["times"][1:]                    # the first run is the warm-up
            notes = [n for n in r.get("notes", []) if "vector" in n]
        out[c["case"]] = {"ids": ids, "time": C.summarize(times), "notes": notes[:2], "sql": sql}
    return {"cases": out, "queries": SQL_QUERIES,
            "setup": "mojo/tools/sql_probe --mode table " + ("--device gpu --attach (DeviceTable kept)" if gpu else "--device cpu")
                     + "; time = the engine's own per-statement ms (sql_params), parse and plan included"}


def tool_faiss(cfg, gpu: bool):
    import faiss
    d, vec, groups, tags, qs, exq = _setup(cfg)
    dim = vec.shape[1]
    t0 = time.perf_counter()
    if gpu:
        res = faiss.StandardGpuResources()
        idx = faiss.GpuIndexFlatIP(res, dim)
    else:
        idx = faiss.IndexFlatIP(dim)
    idx.add(vec)
    G = int(groups.max()) + 1
    s = np.zeros((G, dim), np.float32)
    np.add.at(s, groups, vec) if len(vec) < 2_000_000 else _add_sorted(s, groups, vec)
    faiss.normalize_L2(s)
    gidx = faiss.GpuIndexFlatIP(res, dim) if gpu else faiss.IndexFlatIP(dim)
    gidx.add(s)
    keep_alive, params, parts = [], {}, {}
    for f, spec in FILTERS.items():
        if spec is None:
            params[f] = None
            continue
        if gpu:
            # FAISS's GPU flat index ignores SearchParameters(sel=...) without an error (measured 2026-11-14: unfiltered
            # rows come back), so its exact filtered search is a separate index over the rows that pass, built ahead
            # (the partition-by-attribute pattern; favourable to FAISS: the engine takes any bitmap per query)
            rows = np.flatnonzero(spec[1](tags))
            sub = faiss.GpuIndexFlatIP(res, dim)
            sub.add(np.ascontiguousarray(vec[rows]))
            parts[f] = (sub, rows)
            continue
        bm = np.packbits(spec[1](tags), bitorder="little")
        keep_alive.append(bm)
        sel = faiss.IDSelectorBitmap(len(tags), faiss.swig_ptr(bm))
        keep_alive.append(sel)
        params[f] = faiss.SearchParameters(sel=sel)
    build = (time.perf_counter() - t0) * 1e3
    out = {}
    for c in cfg["cases"]:
        k = c["k"]
        if c["unit"] == "group_mean":
            ex = cfg["examples"]

            def fn(q, i, k=k):
                _, I = gidx.search(q.reshape(1, -1), k + 1)
                return [x for x in I[0].tolist() if x != ex[i]][:k]
            ans, t = _time_queries(fn, exq, cfg["repeats"])
        else:
            p = params.get(c["filter"])
            if c["filter"] in parts:
                sub, rows = parts[c["filter"]]
                fn = lambda q, i, k=k, sub=sub, rows=rows: rows[sub.search(q.reshape(1, -1), k)[1][0]]
            elif p is None:
                fn = lambda q, i, k=k: idx.search(q.reshape(1, -1), k)[1][0]
            else:
                fn = lambda q, i, k=k, p=p: idx.search(q.reshape(1, -1), k, params=p)[1][0]
            ans, t = _time_queries(fn, qs, cfg["repeats"])
        out[c["case"]] = {"ids": [list(map(int, a)) for a in ans], "time": t}
    return {"build_ms": round(build, 1), "cases": out, "threads": faiss.omp_get_max_threads(),
            "setup": ("GpuIndexFlatIP(StandardGpuResources)" if gpu else f"IndexFlatIP, {faiss.omp_get_max_threads()} OpenMP threads")
                     + ("; filter: one GpuIndexFlatIP per filter over its rows, built ahead (GPU ignores IDSelector)" if gpu else
                        "; filter SearchParameters(sel=IDSelectorBitmap)") + "; groups: a second flat index over normalised means"}


def tool_torch(cfg):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    d, vec, groups, tags, qs, exq = _setup(cfg)
    t0 = time.perf_counter()
    V = torch.from_numpy(vec).cuda()
    g = torch.from_numpy(groups).cuda()
    G = int(groups.max()) + 1
    gm = torch.nn.functional.normalize(torch.zeros(G, vec.shape[1], device="cuda").index_add_(0, g, V), dim=-1)
    masks = {f: (None if spec is None else torch.from_numpy(spec[1](tags)).cuda()) for f, spec in FILTERS.items()}
    torch.cuda.synchronize()
    build = (time.perf_counter() - t0) * 1e3
    neg = torch.tensor(float("-inf"), device="cuda")
    out = {}
    for c in cfg["cases"]:
        k = c["k"]
        if c["unit"] == "group_mean":
            ex = cfg["examples"]

            def fn(q, i, k=k):
                s = gm @ torch.from_numpy(q).cuda()
                s[ex[i]] = neg
                return torch.topk(s, k).indices.cpu().numpy()
            ans, t = _time_queries(fn, exq, cfg["repeats"])
        else:
            m = masks[c["filter"]]

            def fn(q, i, k=k, m=m):
                s = V @ torch.from_numpy(q).cuda()
                if m is not None:
                    s = torch.where(m, s, neg)
                return torch.topk(s, k).indices.cpu().numpy()
            ans, t = _time_queries(fn, qs, cfg["repeats"])
        out[c["case"]] = {"ids": [a.tolist() for a in ans], "time": t}
    return {"build_ms": round(build, 1), "cases": out,
            "setup": "torch float32 on the GPU (TF32 off): V @ q, torch.where(mask, s, -inf), topk; ids copied to the host"}


def _lance_table(d: Path, name: str, vec, groups, tags, means=None):
    import lancedb
    import pyarrow as pa
    db = lancedb.connect(str(d / "lance"))
    if name in db.table_names():
        return db.open_table(name)
    if means is not None:
        tb = pa.table({"id": pa.array(np.arange(len(means)), pa.int64()),
                       "v": pa.FixedSizeListArray.from_arrays(pa.array(means.reshape(-1)), means.shape[1])})
        return db.create_table(name, tb)

    def batches():
        for a in range(0, len(vec), 500_000):
            b = min(a + 500_000, len(vec))
            chunk = np.ascontiguousarray(vec[a:b])
            yield pa.record_batch({"id": pa.array(np.arange(a, b), pa.int64()), "tag": pa.array(tags[a:b]),
                                   "v": pa.FixedSizeListArray.from_arrays(pa.array(chunk.reshape(-1)), chunk.shape[1])})
    schema = pa.schema([("id", pa.int64()), ("tag", pa.int64()), ("v", pa.list_(pa.float32(), vec.shape[1]))])
    return db.create_table(name, pa.RecordBatchReader.from_batches(schema, batches()))


def tool_lancedb(cfg, ivf: bool):
    d, vec, groups, tags, qs, exq = _setup(cfg)
    t0 = time.perf_counter()
    tbl = _lance_table(d, "rows", vec, groups, tags)
    build = (time.perf_counter() - t0) * 1e3
    nprobes = 32
    if ivf:
        parts = int(np.sqrt(len(vec)))
        t0 = time.perf_counter()
        name = f"rows_ivf{parts}"
        if not (d / f"{name}.done").exists():
            tbl.create_index(metric="dot", vector_column_name="v", index_type="IVF_FLAT", num_partitions=parts, replace=True)
            (d / f"{name}.done").write_text("1")
        build = (time.perf_counter() - t0) * 1e3
    else:
        G = int(groups.max()) + 1
        s = np.zeros((G, vec.shape[1]), np.float32)
        np.add.at(s, groups, vec) if len(vec) < 2_000_000 else _add_sorted(s, groups, vec)
        s /= np.linalg.norm(s, axis=1, keepdims=True)
        gt = _lance_table(d, "group_means", None, None, None, means=s)
    out = {}
    for c in cfg["cases"]:
        k = c["k"]
        if c["unit"] == "group_mean":
            if ivf:
                continue
            ex = cfg["examples"]

            def fn(q, i, k=k):
                r = gt.search(q, vector_column_name="v").distance_type("dot").bypass_vector_index().limit(k + 1) \
                    .select(["id"]).to_arrow()
                return [x for x in r["id"].to_pylist() if x != ex[i]][:k]
            ans, t = _time_queries(fn, exq, cfg["repeats"])
        else:
            f = FILTERS[c["filter"]]

            def fn(q, i, k=k, f=f):
                s = tbl.search(q, vector_column_name="v").distance_type("dot").limit(k).select(["id"])
                s = s.nprobes(nprobes) if ivf else s.bypass_vector_index()
                if f is not None:
                    s = s.where(f[0], prefilter=True)
                return s.to_arrow()["id"].to_pylist()
            ans, t = _time_queries(fn, qs, cfg["repeats"])
        out[c["case"]] = {"ids": [list(map(int, a)) for a in ans], "time": t}
    import lancedb
    return {"build_ms": round(build, 1), "cases": out, "approximate": ivf,
            "setup": f"lancedb {lancedb.__version__} on local disk (page cache warm), distance 'dot', "
                     + (f"IVF_FLAT {int(np.sqrt(len(vec)))} partitions, nprobes {nprobes} (approximate)" if ivf
                        else "bypass_vector_index (exact flat scan), where(..., prefilter=True)")}


TOOLS = {
    "engine_gpu": lambda c: tool_engine(c, True),
    "engine_cpu": lambda c: tool_engine(c, False),
    "engine_sql_gpu": lambda c: tool_engine_sql(c, True),
    "engine_sql_cpu": lambda c: tool_engine_sql(c, False),
    "faiss_gpu": lambda c: tool_faiss(c, True),
    "faiss_cpu": lambda c: tool_faiss(c, False),
    "torch_gpu": tool_torch,
    "lancedb_flat": lambda c: tool_lancedb(c, False),
    "lancedb_ivf": lambda c: tool_lancedb(c, True),
}


NOTES = ["time = per-query latency (batch 1), median (min-max) over repeats x queries; build = load + index + "
         "upload, outside the query times", f"equal = k distinct ids passing the filter whose exact float64 "
         f"scores equal the exact top-k within {SCORE_TOL}",
         "10M x 768 (30.7 GB float32) is not run: no exact index of it fits the 3090's 24 GB",
         "engine_sql_* runs rows only: SQL has no group-mean unit (VEC_GROUP_MAX only); its time includes parse and plan"]


def main():
    a = C.parse_args([x for x in sys.argv[1:] if not x.startswith("--sizes")])
    sizes_arg = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--sizes=")), "")
    sizes = sizes_arg.split(",") if sizes_arg else (["pool30k", "rand100k_64", "rand50k_768"] if a.quick else
                                                     ["pool30k", "rand1m_64", "rand1m_768", "rand10m_64"])
    tools = a.tools.split(",") if a.tools else list(TOOLS)
    payload = C.start_payload("search", a.quick, a.require_quiet)
    payload["pools"], rows = [], []
    for name in sizes:
        d = ensure_pool(name)
        vec, groups, tags = load_pool(d, mmap=True)
        qs, examples, exq = make_queries(name, vec, groups)
        ctx = {"tags": tags, "examples": examples, "ex_q": exq, "gm": group_means(vec, groups),
               "scores": [exact_scores(vec, q.astype(np.float64)) for q in qs]}
        cfg = {"pool_dir": str(d), "queries": qs.tolist(), "examples": examples, "ex_queries": exq.tolist(),
               "cases": cases(), "repeats": a.repeats}
        res = {}
        for t in tools:
            if t == "lancedb_ivf" and len(vec) < 1_000_000:
                continue
            res[t] = C.run_worker(Path(__file__), t, cfg)
            print(f"[search] {name} {t}: {res[t].get('error', '')[:300] or 'ok'}", flush=True)
        for c in cases():
            for t, r in res.items():
                cr = r.get("cases", {}).get(c["case"])
                if "error" in r:
                    rows.append([name, c["case"], t, "-", "-", "error: " + r["error"][:150]])
                    continue
                if cr is None:
                    continue
                if r.get("approximate"):
                    rec = np.mean([recall(ids, c, i, ctx) for i, ids in enumerate(cr["ids"])])
                    cr["recall"] = float(rec)
                    rows.append([name, c["case"], t, C.fmt_time(cr["time"]), r.get("build_ms", "-"),
                                 f"approximate: recall@{c['k']} {rec:.3f}"])
                    continue
                checks = [check(ids, c, i, ctx) for i, ids in enumerate(cr["ids"])]
                ok = all(x[0] for x in checks)
                cr["check"] = {"equal": ok, "detail": [x[1] for x in checks]}
                rows.append([name, c["case"], t, C.fmt_time(cr["time"]) if ok else "-", r.get("build_ms", "-"),
                             "equal" if ok else next(x[1] for x in checks if not x[0])])
        payload["pools"].append({"pool": name, "rows": len(vec), "dim": vec.shape[1], "groups": int(groups.max()) + 1,
                                 "results": res})
        payload["state_after"] = C.machine_state()
        C.write_report("search", payload, rows, ["pool", "case", "tool", "ms/query median (min-max)", "build ms", "check"],
                       NOTES, a.quick)                                       # (after every size: a run cut short keeps the sizes it finished)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        C.worker_main(TOOLS)
    else:
        main()
