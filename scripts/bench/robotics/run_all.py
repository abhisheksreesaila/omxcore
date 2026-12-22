"""F-232: run the whole head-to-head suite, one command.

    pixi run -e robotics python scripts/bench/robotics/run_all.py [--quick] [--require-quiet] [--areas=decode,loader,search,sql,fused]

--quick      small sizes; every answer still checked; writes docs/bench/robotics/<area>-quick.{json,md}
(no --quick) the full sizes (1M / 10M vectors, 200 LIBERO episodes, ...); for publication, run it with --require-quiet on
             an idle machine (it refuses to start an area while another process uses the GPU or the load average is up,
             waits up to 15 minutes for the load of the area before to fade, and records the load before and after each area). Writes docs/bench/robotics/<area>.{json,md} and summary.md (the areas of this run only).
Environment: F232_GPU (physical GPU index, default 0), F232_CACHE (default ~/.cache/f232-bench), OMXCORE_ROBOT_LIB.
Needs build/libomxcore_robot.so (scripts/build_robot_capi.sh) and, for SQL nearest-k search, build/sql_probe;
for the decoder's ceiling, build/nvdec_ceiling (both with scripts/mojo_build.sh).
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

AREAS = ["decode", "loader", "search", "sql", "fused"]


def main():
    args = sys.argv[1:]
    areas = AREAS
    for a in list(args):
        if a.startswith("--areas="):
            areas = a.split("=", 1)[1].split(",")
            args.remove(a)
    quick = "--quick" in args
    st = C.machine_state()
    quiet, why = C.is_quiet(st)
    print(f"F-232 suite ({'quick' if quick else 'full'}), GPU {C.gpu_index()}: machine {why}", flush=True)
    if not quick and not quiet and "--require-quiet" not in args:
        print("  warning: not quiet; numbers from this run are not for publication (use --require-quiet)", flush=True)
    status = {}
    for area in areas:
        if "--require-quiet" in args:
            print(f"-- before {area}: {C.wait_quiet()[1]}", flush=True)
        t0 = time.time()
        p = subprocess.run([sys.executable, str(Path(__file__).parent / f"{area}.py")] + args)
        status[area] = (p.returncode, round(time.time() - t0, 1))
        print(f"== {area}: exit {p.returncode} in {status[area][1]} s", flush=True)
    stem = "-quick" if quick else ""
    lines = [f"# F-232 head to head{' (quick)' if quick else ''}", "", f"Run {time.strftime('%Y-%m-%d %H:%M')}; "
             f"machine at the start: {why}.", ""]
    for area in areas:
        md = C.OUT / f"{area}{stem}.md"
        lines.append(f"- {area}: exit {status[area][0]}, {status[area][1]} s, [{md.name}]({md.name})")
    (C.OUT / f"summary{stem}.md").write_text("\n".join(lines) + "\n")
    sys.exit(max(s[0] for s in status.values()))


if __name__ == "__main__":
    main()
