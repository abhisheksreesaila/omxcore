"""Two builds of libomxcore on the TPC-H and random-suite SQL: is any query slower, and is every answer the same?

    pixi run python scripts/bench_ab_libs.py old.so new.so [--core 20] [--reps 5] [--only r25,q6]

Build both with scripts/build_capi.sh (a wheel is compiled differently). Each library gets a process on the same core and the two take turns. The process that
starts second is 8 to 16% slower on some queries whatever it runs (its memory lies elsewhere; F-304 took that for a regression), so everything runs twice with the
order swapped, and the ratio printed is the geometric mean of the two. Give one library twice to see what is noise today. The data is SF1, read by gate_common.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def worker(folder):
    import pyarrow.parquet as pq
    sys.path.insert(0, str(ROOT / "python"))
    import omxcore
    con = omxcore.connect()
    for f in sorted(Path(folder).glob("*.parquet")):
        con.register(f.stem, pq.read_table(f))
    print("ready", flush=True)
    for line in sys.stdin:
        try:
            t = time.perf_counter()
            got = con.sql(json.loads(line), device="cpu").to_arrow()
            ms = (time.perf_counter() - t) * 1e3
            rows = sorted(repr([round(v, 6) if isinstance(v, float) else v for v in r.values()]) for r in got.to_pylist())
            print(json.dumps([ms, hashlib.md5("".join(rows).encode()).hexdigest()]), flush=True)
        except Exception as e:
            print(json.dumps([None, str(e)[:80]]), flush=True)


def race(libs, queries, folder, core, reps):
    """{query: (fastest ms of libs[0], of libs[1])}, libs[0]'s process started first; and the queries whose answers differ."""
    procs = []
    for lib in libs:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMXCORE_LIB=os.path.abspath(lib), LD_LIBRARY_PATH=str(Path(sys.prefix) / "lib"))     # (a copy finds its companions there)
        p = subprocess.Popen(["taskset", "-c", core, sys.executable, __file__, "--worker", folder], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        assert p.stdout.readline() == "ready\n", lib
        procs.append(p)
    times, differ = {}, []
    for name, sql in queries.items():
        best, answer = [math.inf, math.inf], [None, None]
        for i in range(reps + 1):
            for w in ((0, 1) if i % 2 else (1, 0)):
                procs[w].stdin.write(json.dumps(sql) + "\n")
                procs[w].stdin.flush()
                ms, answer[w] = json.loads(procs[w].stdout.readline())
                if i and ms is not None:                              # (the first run warms up)
                    best[w] = min(best[w], ms)
        if answer[0] != answer[1]:
            differ.append(name)
        if max(best) < math.inf:
            times[name] = tuple(best)
    for p in procs:
        p.stdin.close()
        p.wait()
    return times, differ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--core", default="20")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    import gate_common as g
    folder = str(Path(next(iter(g.table_paths(1).values()))).parent)
    stats = g.random_stats(1)
    queries = {str(k): v for k, v in g.queries().items()} | {f"r{s}": g.random_sql(s, stats) for s in range(100)}
    if a.only:
        queries = {k: v for k, v in queries.items() if k in a.only.split(",")}
    first, d1 = race([a.old, a.new], queries, folder, a.core, a.reps)
    second, d2 = race([a.new, a.old], queries, folder, a.core, a.reps)
    ratio = sorted((math.sqrt(first[k][1] / first[k][0] * second[k][0] / second[k][1]), k) for k in first if k in second)
    print(f"{len(ratio)} of {len(queries)} queries timed; answers differ: {sorted(set(d1 + d2)) or 'none'}")
    print(f"all together: x{math.exp(sum(math.log(r) for r, _ in ratio) / len(ratio)):.3f} (under 1: the new library is faster)")
    for title, part in (("fastest", ratio[:10]), ("slowest", ratio[-10:])):
        print(title + ":", "  ".join(f"{k} x{r:.2f} ({min(first[k][0], second[k][1]):.1f} -> {min(first[k][1], second[k][0]):.1f} ms)" for r, k in part))


if __name__ == "__main__":
    worker(sys.argv[2]) if sys.argv[1:2] == ["--worker"] else main()
