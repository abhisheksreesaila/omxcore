"""Two builds of libomxcore.so against each other: TPC-H (CPU, and GPU with the tables pinned) and robotics (open, SQL, decode, loader). Fresh processes take
turns, so other load on the machine falls on both, and a copy of the old build runs as a third: how far it is from the old one is what the
machine adds. A build's time is its best run over all its processes.

    pixi run python scripts/bench/ab_libs.py <old.so> [new.so] [--rounds 6] [--data ~/.cache/omxcore-gate/tpch_sf1] [--robot <dataset folder>]
"""
import argparse
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts")]


def best(f, runs=3):
    t = []
    for _ in range(runs + 1):                     # the first run warms up
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1000)
    return min(t[1:])


def worker(data, robot_dir):
    import gate_common as gate
    import omxcore as omx
    from omxcore import robot
    out = {}
    with omx.connect() as c:
        for p in sorted(Path(data).glob("*.parquet")):
            c.register(p.stem, p, pin=False)
        for dev in ["cpu"] + (["gpu"] if omx.gpu_available() else []):
            for p in Path(data).glob("*.parquet") if dev == "gpu" else []:
                c.pin(p.stem)
            ran = []
            for q, sql in sorted(gate.queries().items()):
                def run():
                    r = c.sql(sql, device=dev)
                    ran.append(r.device)
                    r.fetchall()
                    r.close()
                try:
                    out[f"tpch-{dev} Q{q:02d}"] = best(run)
                except Exception as e:            # said, never dropped
                    out[f"tpch-{dev} Q{q:02d}"] = f"{type(e).__name__}: {e}"[:90]
            print(f"{dev}: {sum(d == dev for d in ran)} of {len(ran)} runs on the {dev}", file=sys.stderr)
    if robot_dir:
        out["robot open"] = best(lambda: robot.open(robot_dir).close())
        ds = robot.open(robot_dir)
        out["robot sql"] = best(lambda: ds.sql("SELECT episode_index, count(*), min(timestamp) FROM frames GROUP BY episode_index"))
        rows = [(e, 0.5 * k) for e in range(8) for k in range(8)]
        out["robot decode 64"] = best(lambda: ds.decode(rows))

        def epoch():
            for i, b in enumerate(ds.loader(batch_size=16, shuffle=True, seed=1)):
                if i == 7:
                    break
        out["robot loader 8x16"] = best(epoch)
    print("RESULT " + json.dumps(out))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("old")
    a.add_argument("new", nargs="?", default=str(ROOT / "build/libomxcore.so"))
    a.add_argument("--rounds", type=int, default=9)
    a.add_argument("--data", default=str(Path.home() / ".cache/omxcore-gate/tpch_sf1"))
    a.add_argument("--robot", default="")
    a = a.parse_args()
    twin = Path(a.old).with_name("ab-twin.so")               # the control: the old build again, so what the machine adds is seen
    twin.write_bytes(Path(a.old).read_bytes())
    libs = {"old": a.old, "new": a.new, "twin": str(twin)}
    got = {k: [] for k in libs}
    for r in range(a.rounds):
        order = list(libs)[r % 3:] + list(libs)[:r % 3]
        for side in order if r % 2 == 0 else order[::-1]:
            env = {**os.environ, "OMXCORE_LIB": libs[side], "OMXCORE_ROBOT_LIB": libs[side], "AB_WORKER": "1"}
            p = subprocess.run([sys.executable, __file__, a.data, a.robot], env=env, capture_output=True, text=True)
            line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
            if not line:
                sys.exit(f"{side}: {p.stdout[-800:]}{p.stderr[-1500:]}")
            if r == 0:
                print(side, "|", p.stderr.strip().replace("\n", " | ")[-300:])
            got[side].append(json.loads(line[0][7:]))
    twin.unlink()
    groups = {}
    print(f"{'case':20} {'old ms':>9} {'new ms':>9} {'new/old':>8} {'twin/old':>9}   (each its best run)")
    for k in got["old"][0]:
        v = {side: [g[k] for g in got[side]] for side in libs}
        if any(isinstance(x, str) for x in sum(v.values(), [])):
            print(f"{k:20} {v['old'][0]} | {v['new'][0]}")
            continue
        o, n, t = (min(v[side]) for side in ("old", "new", "twin"))
        groups.setdefault(k.split(" ")[0], []).append((o, n, t))
        print(f"{k:20} {o:9.2f} {n:9.2f} {n / o:8.3f} {t / o:9.3f}")
    for g, v in groups.items():
        print(f"TOTAL {g:14} old {sum(x[0] for x in v):7.1f} ms, new {sum(x[1] for x in v):7.1f} ms; geometric mean new/old "
              f"{st.geometric_mean([x[1] / x[0] for x in v]):.3f}, twin/old {st.geometric_mean([x[2] / x[0] for x in v]):.3f}")


if __name__ == "__main__":
    worker(sys.argv[1], sys.argv[2]) if os.environ.get("AB_WORKER") else main()
