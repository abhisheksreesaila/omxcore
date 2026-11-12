"""F-223 profile: each query's best-of-3 time split by the engine's own timed notes (kernel, finish, join sides / keys / build, gather, star dimensions,
join steps, subquery steps, text tables, order and output), against DuckDB's night-run median. Usage: profile.py MX QUERIES.json NIGHT_DIR OUT.json"""
import json, os, re, subprocess, sys, statistics as st
mx, qfile, night_dir, out = sys.argv[1:5]
G = {1: os.path.expanduser("~/.cache/omxcore-gate/tpch_sf1"), 10: os.path.expanduser("~/.cache/omxcore-gate/tpch_sf10")}
night = {}
for f in ("sf1-all", "sf10-tpch", "sf10-random-cpu"):
    p = os.path.join(night_dir, f + ".json")
    if os.path.exists(p):
        night.update(json.load(open(p)))
NUM = r"([\d.]+) ms"

def buckets(notes):
    b = {}
    def add(k, v):
        b[k] = b.get(k, 0.0) + v
    for n in notes:
        if n.startswith("file "):
            continue
        m = re.match(r"time: kernel ([\d.]+) ms, holistic states ([\d.]+) ms, finish ([\d.]+) ms", n)
        if m:
            add("kernel", float(m[1])); add("holistic", float(m[2])); add("finish", float(m[3])); continue
        m = re.match(r"time: kernel and merge ([\d.]+) ms, output ([\d.]+) ms", n)
        if m:
            add("kernel", float(m[1])); add("output", float(m[2])); continue
        m = re.match(r"time: kernel ([\d.]+) ms, order and output ([\d.]+) ms", n)
        if m:
            add("kernel", float(m[1])); add("output", float(m[2])); continue
        m = re.match(r"join time: sides ([\d.]+) ms, keys ([\d.]+) ms, build ([\d.]+) ms", n)
        if m:
            add("join sides", float(m[1])); add("join keys", float(m[2])); add("join build", float(m[3])); continue
        m = re.match(r"join time: gather ([\d.]+) ms", n)
        if m:
            add("join gather", float(m[1])); continue
        if n.startswith("star dimension group") or n.startswith("join step") or n.startswith("star dimension "):
            nums = re.findall(NUM, n)
            if nums:
                add("dimension build" if n.startswith("star dimension ") and "built in" in n else "join steps", float(nums[-1]))
            continue
        if n.startswith("step: "):
            nums = re.findall(NUM, n)
            if nums:
                add("subquery steps", float(nums[-1]))
            continue
        if n.startswith("text: "):
            nums = re.findall(NUM, n)
            if nums:
                add("text tables", float(nums[-1]))
            continue
        if n.startswith("count(DISTINCT)"):
            nums = re.findall(NUM, n)
            if nums:
                add("distinct fold", float(nums[-1]))
    return b

qs = json.load(open(qfile))
res = {}
for key, v in qs.items():
    sf = 10 if key.startswith("SF10/") else 1
    best = None
    for _ in range(3):
        cmd = [mx, "sql", "--max-rows", "0", "--stream", "never", "--device", "cpu", v["sql"]]
        for t in v["tables"]:
            cmd += ["-t", f"{t}={G[sf]}/{t}.parquet"]
        r = json.loads(subprocess.run(cmd, capture_output=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1")).stdout)
        if best is None or float(r["ms"]) < float(best["ms"]):
            best = r
    b = buckets(best["notes"])
    dk = st.median(night[key]["duckdb"]["ms"]) if key in night else None
    timed = sum(v2 for k2, v2 in b.items() if k2 != "subquery steps") + b.get("subquery steps", 0.0)
    res[key] = {"ms": float(best["ms"]), "duckdb": dk, "buckets": b, "untimed": max(0.0, float(best["ms"]) - timed)}
    top = sorted(b.items(), key=lambda kv: -kv[1])[:4]
    print(f"{key:10s} {float(best['ms']):8.1f} ms  duckdb {dk if dk is None else round(dk, 1)}  " + ", ".join(f"{k} {v2:.0f}" for k, v2 in top) +
          f", untimed {res[key]['untimed']:.0f}", flush=True)
json.dump(res, open(out, "w"), indent=1)
