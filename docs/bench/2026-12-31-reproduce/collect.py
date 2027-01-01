"""The chart's files from the raw runs in runs/: the median of the runs, per query. `python collect.py 1.0.4` writes them."""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOW = {"m4": "one_engine.py: one engine per process (16 GB of memory), without the six columns no TPC-H query reads", "l4": "reproduce.py as published"}


def summary(kind: str, version: str) -> dict:
    load = lambda pattern: [json.loads(f.read_text()) for f in sorted((HERE / "runs").glob(pattern))]
    if kind == "m4":
        duck, omx = [d["duck"] for d in load("m4-duckdb-?.json")], load("m4-omxcore-?.json")
        assert duck and omx and not any(o["fails"] for o in omx)
        rows = {q: {"duck": [d[q] for d in duck], "cpu": [o["cpu"][q] for o in omx], "gpu": [o["gpu"][q] for o in omx]} for q in duck[0]}
        meta = {"gpu": "Apple M4", "cpus": 10}
    else:
        runs = load("l4-?.json")
        assert runs and not any(r["total_fails"] for r in runs)
        names = {"duck": "duckdb_ms", "cpu": "omx_cpu_ms", "gpu": "omx_pinned_ms"}
        rows = {str(int(q["query"][1:])): {m: [r["queries"][i][n] for r in runs] for m, n in names.items()} for i, q in enumerate(runs[0]["queries"])}
        meta = {"gpu": "NVIDIA L4", "cpus": runs[0]["meta"]["cpu_count"]}
    q = {f"Q{k}": {m: round(st.median(v), 2) for m, v in r.items()} for k, r in rows.items()}
    return {"sf": 10, **meta, "how": HOW[kind], "duckdb_version": "2.0.1", "omxcore_version": version, "measured": "December 31, 2026", "runs": len(rows["1"]["cpu"]),
            **{f"sum_{m}_ms": round(sum(r[m] for r in q.values()), 1) for m in ("duck", "cpu", "gpu")},
            **{f"{m}_wins": sum(r[m] < r["duck"] for r in q.values()) for m in ("cpu", "gpu")}, "queries": q}


if __name__ == "__main__":
    for kind in HOW:
        d = summary(kind, sys.argv[1])
        (HERE / f"{kind}-sf10.json").write_text(json.dumps(d, indent=1) + "\n")
        print({k: v for k, v in d.items() if k != "queries"}, "lost", {m: [k for k, r in d["queries"].items() if r[m] >= r["duck"]] for m in ("cpu", "gpu")})
