"""The chart's files from the raw runs: VERSION=1.0.4 collect.py l4 FILE.json ... | collect.py m4 DUCK.js ... -- OMX.js ...   (the median of the runs, per query)"""
import json, os, statistics as st, sys
from pathlib import Path

kind, args = sys.argv[1], sys.argv[2:]
load = lambda f: json.loads(Path(f).read_text())
if kind == "m4":
    k = args.index("--")
    duck, omx = [load(f)["duck"] for f in args[:k]], [load(f) for f in args[k + 1:]]
    assert not any(o["fails"] for o in omx)
    rows = {q: {"duck": [d[q] for d in duck], "cpu": [o["cpu"][q] for o in omx], "gpu": [o["gpu"][q] for o in omx]} for q in duck[0]}
    meta = {"gpu": "Apple M4", "cpus": 10, "how": "one engine per process (16 GB of memory), without the six columns no TPC-H query reads"}
else:
    runs = [load(f) for f in args]
    assert not any(r["total_fails"] for r in runs)
    rows = {str(int(q["query"][1:])): {"duck": [r["queries"][i]["duckdb_ms"] for r in runs], "cpu": [r["queries"][i]["omx_cpu_ms"] for r in runs],
            "gpu": [r["queries"][i]["omx_pinned_ms"] for r in runs]} for i, q in enumerate(runs[0]["queries"])}
    meta = {"gpu": "NVIDIA L4", "cpus": runs[0]["meta"]["cpu_count"], "how": "reproduce.py as published"}
q = {f"Q{k}": {m: round(st.median(v), 2) for m, v in r.items()} for k, r in rows.items()}
tot = {f"sum_{m}_ms": round(sum(r[m] for r in q.values()), 1) for m in ("duck", "cpu", "gpu")}
wins = {f"{m}_wins": sum(r[m] < r["duck"] for r in q.values()) for m in ("cpu", "gpu")}
out = {"sf": 10, **meta, "duckdb_version": "2.0.1", "omxcore_version": os.environ["VERSION"], "runs": len(next(iter(rows.values()))["cpu"]), **tot, **wins, "queries": q}
Path(__file__).with_name(f"{kind}-sf10.json").write_text(json.dumps(out, indent=1) + "\n")
print({k: v for k, v in out.items() if k != "queries"})
print("lost", {m: [k for k, r in q.items() if r[m] >= r["duck"]] for m in ("cpu", "gpu")})
