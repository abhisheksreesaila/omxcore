"""How many instructions and cycles builds of libomxcore.so spend on the 22 TPC-H queries, on one CPU core each. Instructions do not change with what
else the machine runs, so this tells a real slowdown from noise where ab_libs.py cannot. Linux; reads the process's own counters (perf_event_open).

    pixi run python scripts/bench/instr_libs.py <old.so> <new.so> [rounds=3]
"""
import ctypes
import json
import os
import statistics as st
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts")]
DATA = Path.home() / ".cache/omxcore-gate/tpch_sf1"


def counter(what):
    """A counter of this process and the threads it starts, user code only. what: 0 cycles, 1 instructions."""
    attr = bytearray(128)
    struct.pack_into("IIQ", attr, 0, 0, 128, what)
    struct.pack_into("Q", attr, 40, 1 << 1 | 1 << 5 | 1 << 6)          # inherit, exclude_kernel, exclude_hv
    fd = ctypes.CDLL(None, use_errno=True).syscall(298, (ctypes.c_char * 128).from_buffer(attr), 0, -1, -1, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "perf_event_open")
    return lambda: struct.unpack("q", os.read(fd, 8))[0]


def worker():
    ins, cyc = counter(1), counter(0)                                   # before the engine starts its threads
    import gate_common as gate
    import omxcore as omx
    out = {}
    with omx.connect() as c:
        for p in sorted(DATA.glob("*.parquet")):
            c.register(p.stem, p, pin=False)
        for q, sql in sorted(gate.queries().items()):
            runs = []
            for _ in range(4):
                i, y = ins(), cyc()
                r = c.sql(sql, device="cpu")
                r.fetchall()
                r.close()
                runs.append((ins() - i, cyc() - y))
            out[q] = [min(x) for x in zip(*runs[1:])]
    print("RESULT " + json.dumps(out))


def main():
    libs, rounds = sys.argv[1:3], int(sys.argv[3]) if len(sys.argv) > 3 else 3
    cores = sorted(os.sched_getaffinity(0))[-4:]
    got = [[], []]
    for r in range(rounds):
        ps = [subprocess.Popen([sys.executable, __file__], text=True, stdout=subprocess.PIPE, preexec_fn=lambda c=cores[(2 * k + 2 * r) % 4]: os.sched_setaffinity(0, {c}),
                               env={**os.environ, "OMXCORE_LIB": lib, "OMXCORE_ROBOT_LIB": lib, "CUDA_VISIBLE_DEVICES": "", "INSTR_WORKER": "1"}) for k, lib in enumerate(libs)]
        for k, p in enumerate(ps):
            got[k].append(json.loads(p.communicate()[0].split("RESULT ")[1]))
    best = [{q: [min(g[q][j] for g in side) for j in (0, 1)] for q in side[0]} for side in got]
    print("query  instructions(M)  new/old   cycles(M)  new/old")
    for q in best[0]:
        (i0, c0), (i1, c1) = best[0][q], best[1][q]
        print(f"Q{int(q):02d} {i0 / 1e6:18.1f} {i1 / i0:9.4f} {c0 / 1e6:11.1f} {c1 / c0:8.3f}")
    print("geometric mean new/old: instructions %.4f, cycles %.4f" % tuple(st.geometric_mean([best[1][q][j] / best[0][q][j] for q in best[0]]) for j in (0, 1)))


if __name__ == "__main__":
    worker() if os.environ.get("INSTR_WORKER") else main()
