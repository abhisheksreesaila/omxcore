"""F-232 area 3: SQL over LeRobot tables: the engine's native dataset SQL vs DuckDB and Polars over the same Parquet.

    pixi run -e robotics python scripts/bench/robotics/sql.py [--quick] [--tools engine,duckdb,polars]

Datasets: lerobot/libero (1,693 episodes, 273,465 frames) and lerobot/svla_so100_pickplace (50 episodes, 19,631 frames).
Each tool first loads the dataset into memory, timed as `open` (the engine: omx_dataset_open, which leaves the frames on
disk, plus the first query on `frames`, which loads them, so all three tables are in memory as the others' are; DuckDB: CREATE TABLE ... AS read_parquet; Polars: read_parquet into DataFrames), with the same three tables:
  episodes  the episode Parquet without `stats/...`, plus task (the text of the episode's lowest task_index), seconds
            (length / fps), robot
  frames    every column of data/**/*.parquet (observation.state and action as fixed-size float lists)
  tasks     task_index, task
then runs each query warm (repeats after a warm-up), one at a time. The engine's time is `Dataset.sql(sql)` (the
answer as an Arrow table), DuckDB's `execute(sql).fetch_arrow_table()`, Polars' `LazyFrame.collect()`
on in-memory frames (its expression API, the fast path, not SQLContext). Answers are compared row for row (floats to
1e-9 relative; nearest-k by score to 1e-5 relative: float32 dot products, ties in any order) before a time counts.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402

DATASETS = [C.SO100, C.LIBERO]


def _meta(root: Path):
    info = json.loads((root / "meta/info.json").read_text())
    return info, sorted(str(p) for p in (root / "data").rglob("*.parquet")), \
        sorted(str(p) for p in (root / "meta/episodes").rglob("*.parquet")), str(root / "meta/tasks.parquet")


def queries(root: Path):
    """(name, engine SQL, DuckDB SQL, polars builder(tables, params) -> LazyFrame/DataFrame, params, kind)."""
    import polars as pl
    import pyarrow.parquet as pq
    info, data, eps, _ = _meta(root)
    ep_len = pq.read_table(eps, columns=["length"])["length"].to_numpy()
    med = int(np.median(ep_len))
    half_ep = int(pq.read_table(eps, columns=["episode_index"])["episode_index"].to_numpy().max() // 2)
    dim = len(pq.read_table(data[0], columns=["action"])["action"][0].as_py())
    q = np.random.default_rng(5).standard_normal(dim).astype(np.float32)
    q /= np.linalg.norm(q)
    qf = [float(x) for x in q]

    def dot_expr():
        return sum(pl.col("action").list.get(i).cast(pl.Float64) * qf[i] for i in range(dim))
    duck_arr = "?::FLOAT[]"
    out = [
        ("episodes_per_task", "SELECT task, count(*) AS n FROM episodes GROUP BY task ORDER BY task",
         None, lambda t, p: t["episodes"].group_by("task").agg(pl.len().alias("n")).sort("task"), [], "rows"),
        ("frames_in_window", "SELECT episode_index, count(*) AS n, min(timestamp) AS t0, max(timestamp) AS t1 FROM frames "
         "WHERE timestamp BETWEEN 2.0 AND 10.0 GROUP BY episode_index ORDER BY episode_index",
         None, lambda t, p: t["frames"].filter(pl.col("timestamp").is_between(2.0, 10.0)).group_by("episode_index")
         .agg(pl.len().alias("n"), pl.col("timestamp").min().alias("t0"), pl.col("timestamp").max().alias("t1"))
         .sort("episode_index"), [], "rows"),
        ("second_half_by_task", "SELECT e.task, count(*) AS n FROM frames f JOIN episodes e ON f.episode_index = "
         "e.episode_index WHERE f.frame_index * 2 >= e.length GROUP BY e.task ORDER BY e.task",
         None, lambda t, p: t["frames"].select("episode_index", "frame_index")
         .join(t["episodes"].select("episode_index", "length", "task"), on="episode_index")
         .filter(pl.col("frame_index") * 2 >= pl.col("length")).group_by("task").agg(pl.len().alias("n")).sort("task"),
         [], "rows"),
        ("per_task_aggregates", "SELECT task_index, avg(timestamp) AS a, max(frame_index) AS m, count(*) AS n FROM frames "
         "GROUP BY task_index ORDER BY task_index",
         None, lambda t, p: t["frames"].group_by("task_index").agg(pl.col("timestamp").cast(pl.Float64).mean().alias("a"),
                                                                   pl.col("frame_index").max().alias("m"),
                                                                   pl.len().alias("n")).sort("task_index"), [], "rows"),
        ("long_episodes", f"SELECT episode_index, length, seconds FROM episodes WHERE length > {med} "
         "ORDER BY length DESC, episode_index LIMIT 20",
         None, lambda t, p: t["episodes"].filter(pl.col("length") > med).select("episode_index", "length", "seconds")
         .sort(["length", "episode_index"], descending=[True, False]).head(20), [], "rows"),
        ("frames_join_tasks", "SELECT t.task, count(*) AS n FROM frames f JOIN tasks t ON f.task_index = t.task_index "
         "GROUP BY t.task ORDER BY t.task",
         None, lambda t, p: t["frames"].select("task_index").join(t["tasks"], on="task_index").group_by("task")
         .agg(pl.len().alias("n")).sort("task"), [], "rows"),
        ("moment_lookup", 'SELECT "index", frame_index FROM frames WHERE episode_index = 7 AND timestamp >= 1.0 AND '
         "timestamp < 1.5 ORDER BY frame_index",
         None, lambda t, p: t["frames"].filter((pl.col("episode_index") == 7) & (pl.col("timestamp") >= 1.0) &
                                               (pl.col("timestamp") < 1.5)).select("index", "frame_index")
         .sort("frame_index"), [], "rows"),
        ("nearest_action_k10", 'SELECT "index", dot(action, ?) AS s FROM frames ORDER BY s DESC LIMIT 10',
         f'SELECT "index", list_dot_product(action, {duck_arr}) AS s FROM frames ORDER BY s DESC LIMIT 10',
         lambda t, p: t["frames"].select("index", dot_expr().alias("s")).top_k(10, by="s"), [qf], "topk"),
        ("nearest_action_filtered", f'SELECT "index", dot(action, ?) AS s FROM frames WHERE episode_index <= {half_ep} '
         "ORDER BY s DESC LIMIT 10",
         f'SELECT "index", list_dot_product(action, {duck_arr}) AS s FROM frames WHERE episode_index <= {half_ep} '
         "ORDER BY s DESC LIMIT 10",
         lambda t, p: t["frames"].filter(pl.col("episode_index") <= half_ep).select("index", dot_expr().alias("s"))
         .top_k(10, by="s"), [qf], "topk"),
        ("best_moment_per_episode", "SELECT episode_index, max(dot(action, ?)) AS s FROM frames GROUP BY episode_index "
         "ORDER BY s DESC LIMIT 5",
         f"SELECT episode_index, max(list_dot_product(action, {duck_arr})) AS s FROM frames GROUP BY episode_index "
         "ORDER BY s DESC LIMIT 5",
         lambda t, p: t["frames"].select("episode_index", dot_expr().alias("s")).group_by("episode_index")
         .agg(pl.col("s").max()).top_k(5, by="s"), [qf], "topk"),
    ]
    return [(n, e, d or e, pb, p, k) for n, e, d, pb, p, k in out]


# engine SQL the harness tried that the engine refuses today (recorded as API gaps, not timed)
GAPS = [
    ("mean_state_element", 'SELECT episode_index, avg("observation.state"[1]) FROM frames GROUP BY episode_index'),
    ("vector_aggregate", 'SELECT episode_index, avg(action) FROM frames GROUP BY episode_index'),
]


# --- tools ----------------------------------------------------------------------------------------------------------

def _rows(tbl) -> list:
    return [tuple(r.values()) for r in tbl.to_pylist()]


def _device(ds, sql, params):
    """The device the engine picked: from the plan, or, for a join (planned as it runs), from the plan with a run."""
    for how in ("EXPLAIN ", "EXPLAIN ANALYZE "):
        for r in _rows(ds.sql(how + sql, params)):
            for ln in "\n".join(str(v) for v in r).splitlines():
                if ln.strip().startswith(("device:", "search:")):
                    return ln.split(":", 1)[1].strip()
    return "not in the plan"


def tool_engine(cfg):
    native = C.import_native()
    root = Path(cfg["root"])
    t0 = time.perf_counter()
    ds = native.Dataset(root)
    lazy = (time.perf_counter() - t0) * 1e3
    ds.sql("SELECT count(*) FROM frames f JOIN episodes e ON f.episode_index = e.episode_index WHERE f.timestamp >= 0")      # the frames load at their first use
    opened = (time.perf_counter() - t0) * 1e3
    out = {}
    for name, eng, _, _, params, kind in queries(root):
        if name not in cfg["queries"]:
            continue
        ans = _rows(ds.sql(eng, params))

        def run(eng=eng, params=params):
            ds.sql(eng, params)
        out[name] = {"device": _device(ds, eng, params), "answer": ans, "time": C.timeit(run, warmup=1, repeats=cfg["repeats"], sync=None)}
    gaps = {}
    for name, sql in GAPS:
        try:
            ds.sql(sql)
            gaps[name] = "works"
        except Exception as e:
            gaps[name] = str(e)[:300]
    return {"open_ms": round(opened, 1), "open_lazy_ms": round(lazy, 1), "queries": out, "gaps": gaps,
            "setup": "omxcore.robot.native.Dataset(path) (C omx_dataset_open) and a first query that loads the frames; time = Dataset.sql(sql), the answer as an Arrow table"}


def tool_duckdb(cfg):
    import duckdb
    root = Path(cfg["root"])
    info, data, eps, tasks = _meta(root)
    t0 = time.perf_counter()
    con = duckdb.connect()
    tcols = duckdb.sql(f"SELECT * FROM read_parquet('{tasks}') LIMIT 0").columns
    tname = "task" if "task" in tcols else "__index_level_0__"
    con.execute(f"CREATE TABLE tasks AS SELECT task_index, \"{tname}\" AS task FROM read_parquet('{tasks}')")
    con.execute(f"CREATE TABLE frames AS SELECT * FROM read_parquet({data!r})")
    con.execute(f"""CREATE TABLE episodes AS
        SELECT e.*, t.task, e.length / {float(info['fps'])} AS seconds, '{info.get('robot_type') or 'unknown'}' AS robot
        FROM (SELECT COLUMNS(c -> NOT starts_with(c, 'stats/')) FROM read_parquet({eps!r})) e
        JOIN (SELECT episode_index, min(task_index) AS ti FROM frames GROUP BY episode_index) m USING (episode_index)
        JOIN tasks t ON t.task_index = m.ti ORDER BY e.episode_index""")
    opened = (time.perf_counter() - t0) * 1e3
    out = {}
    for name, _, duck, _, params, kind in queries(root):
        if name not in cfg["queries"]:
            continue
        ans = [tuple(r) for r in con.execute(duck, params).fetchall()]

        def run(duck=duck, params=params):
            con.execute(duck, params).fetch_arrow_table()
        out[name] = {"answer": ans, "time": C.timeit(run, warmup=1, repeats=cfg["repeats"], sync=None)}
    return {"open_ms": round(opened, 1), "queries": out, "threads": con.execute("SELECT current_setting('threads')").fetchone()[0],
            "setup": f"duckdb {duckdb.__version__}, in-memory tables (CREATE TABLE AS read_parquet), default threads; "
                     "time = execute(sql).fetch_arrow_table()"}


def tool_polars(cfg):
    import polars as pl
    root = Path(cfg["root"])
    info, data, eps, tasks = _meta(root)
    t0 = time.perf_counter()
    tt = pl.read_parquet(tasks)
    tname = "task" if "task" in tt.columns else "__index_level_0__"
    t_tasks = tt.select(pl.col("task_index"), pl.col(tname).alias("task"))
    frames = pl.read_parquet(data).rechunk()             # LIBERO is thousands of small row groups: one chunk each is far slower
    ep = pl.read_parquet(eps).rechunk()
    ep = ep.select([c for c in ep.columns if not c.startswith("stats/")])
    first = frames.group_by("episode_index").agg(pl.col("task_index").min().alias("ti"))
    ep = (ep.join(first, on="episode_index").join(t_tasks.rename({"task_index": "ti"}), on="ti").drop("ti")
          .with_columns((pl.col("length") / float(info["fps"])).alias("seconds"),
                        pl.lit(info.get("robot_type") or "unknown").alias("robot")).sort("episode_index").rechunk())
    tables = {"frames": frames.lazy(), "episodes": ep.lazy(), "tasks": t_tasks.lazy()}
    opened = (time.perf_counter() - t0) * 1e3
    out = {}
    for name, _, _, build, params, kind in queries(root):
        if name not in cfg["queries"]:
            continue
        lf = build(tables, params)
        ans = [tuple(r) for r in lf.collect().iter_rows()]
        out[name] = {"answer": ans, "time": C.timeit(lambda lf=lf: lf.collect(), warmup=1, repeats=cfg["repeats"], sync=None)}
    return {"open_ms": round(opened, 1), "queries": out, "threads": pl.thread_pool_size(),
            "setup": f"polars {pl.__version__}, eager read_parquet into DataFrames, rechunked (in `open`), queries as LazyFrame expressions, collect()"}


TOOLS = {"engine": tool_engine, "duckdb": tool_duckdb, "polars": tool_polars}


def _close(a, b, rel=1e-9):
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=1e-12)
    return a == b


def compare(ref, got, kind) -> tuple[bool, str]:
    if len(ref) != len(got):
        return False, f"{len(got)} rows vs {len(ref)}"
    if kind == "topk":
        rs, gs = [r[1] for r in ref], sorted((g[1] for g in got), reverse=True)
        bad = [i for i, (x, y) in enumerate(zip(rs, gs)) if abs(x - y) > 1e-5 * max(1.0, abs(x))]
        if bad:
            return False, f"score {bad[0]}: {gs[bad[0]]} vs {rs[bad[0]]}"
        ids = {r[0]: r[1] for r in ref}
        if len({g[0] for g in got}) != len(got):
            return False, "an id twice"
        cut = rs[-1] + 1e-5 * max(1.0, abs(rs[-1]))              # an id DuckDB does not have must tie with the last score
        for i, x in got:
            if i in ids and abs(x - ids[i]) > 1e-5 * max(1.0, abs(x)):
                return False, f"id {i}: score {x} vs {ids[i]}"
            if i not in ids and x > cut:
                return False, f"id {i} (score {x}) is not in the reference and does not tie with its last"
        same = sum(1 for g in got if g[0] in ids)
        return True, f"scores equal; {same}/{len(ref)} same ids (rest tie within 1e-5)" if same < len(ref) else "equal"
    for i, (r, g) in enumerate(zip(ref, got)):
        if len(r) != len(g) or not all(_close(x, y) for x, y in zip(r, g)):
            return False, f"row {i}: {g} vs {r}"
    return True, "equal"


def main():
    a = C.parse_args()
    tools = a.tools.split(",") if a.tools else list(TOOLS)
    payload = C.start_payload("sql", a.quick, a.require_quiet)
    payload["datasets"], rows = [], []
    for ds in DATASETS:
        root = C.dataset_root(ds)
        qs = queries(root)
        cfg = {"root": str(root), "queries": [q[0] for q in qs], "repeats": a.repeats * (3 if not a.quick else 1)}
        res = {t: C.run_worker(Path(__file__), t, cfg) for t in tools}
        for t, r in res.items():
            print(f"[sql] {ds} {t}: {r.get('error', 'ok')[:300]}", flush=True)
        ref = res.get("duckdb", {}).get("queries", {})
        for t in tools:
            r = res[t]
            rows.append([ds, "(open: load into memory)", t, f"{r['open_ms']:.1f}" if "open_ms" in r else "-", "-"])
        for name, eng, duck, _, _, kind in qs:
            for t in tools:
                r = res[t]
                if "error" in r:
                    rows.append([ds, name, t, "-", "error: " + r["error"][:150]])
                    continue
                qr = r["queries"][name]
                if t == "duckdb":
                    ok, why = True, "reference"
                elif name not in ref:
                    ok, why = False, "no DuckDB answer"
                else:
                    ok, why = compare(ref[name]["answer"], qr["answer"], kind)
                qr["check"] = {"equal": ok, "why": why}
                rows.append([ds, name, t, C.fmt_time(qr["time"]) if ok else "-", why])
        for r in res.values():
            for q in r.get("queries", {}).values():
                q["answer"] = q["answer"][:25]                # keep the JSON small: the check ran on every row
        payload["datasets"].append({"dataset": ds, "queries": {q[0]: {"engine": q[1], "duckdb": q[2]} for q in qs},
                                    "results": res})
    payload["state_after"] = C.machine_state()
    gaps = next((r.get("gaps") for d in payload["datasets"] for t, r in d["results"].items() if t == "engine" and r.get("gaps")), {})
    notes = ["DuckDB's answer is the reference; ms = warm median (min-max); open = loading the three tables into memory",
             "Polars' mean of the float32 `timestamp` is cast to float64 first (its float32 mean differs at the 7th digit; "
             "DuckDB and the engine accumulate in float64)",
             "Polars' dot product is written as a sum of list.get(i) * q[i] in float64 (it has no array dot)"]
    for d in payload["datasets"]:
        r = d["results"].get("engine", {})
        if "queries" in r:
            devs = {}
            for n, q in r["queries"].items():
                devs.setdefault(q["device"], []).append(n)
            notes.append(f"{d['dataset']}: the engine's open alone, frames left on disk, {r['open_lazy_ms']} ms; its device (AUTO) by query: " +
                         "; ".join(f"{', '.join(v)}: {k}" for k, v in devs.items()))
    notes += [f"engine refuses `{dict(GAPS)[g]}`: {why}" for g, why in gaps.items() if why != "works"]
    C.write_report("sql", payload, rows, ["dataset", "query", "tool", "ms median (min-max)", "check"], notes, a.quick)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        C.worker_main(TOOLS)
    else:
        main()
