"""F-232: the card's decoder ceiling for the video of each decode case: raw NVDEC, no colour conversion, no copy.

    pixi run -e robotics python scripts/bench/robotics/ceiling.py [--quick]

`build/nvdec_ceiling` (mojo/tools/nvdec_ceiling.mojo) decodes the first 2,000 pictures of one file again and again. Each session is a process of its own; all start at
the same moment, and the rate is every picture decoded over the time from the start to the last session's end. The session count goes up until
the rate stops rising, so all the card's decoder engines are busy at the best one. decode.py divides each tool's frames/s by it. A sparse case
returns fewer frames than must be decoded to reach them, so its share understates how busy the decoder is."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TOOL = C.ROOT / "build" / "nvdec_ceiling"
SESSIONS = (1, 2, 3, 4, 6, 8)


def rate(path: str, sessions: int, seconds: float, warmup: float = 6.0) -> float:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(C.gpu_index()))
    start = time.time() + warmup + 0.5 * sessions                 # every session has opened the file and decoded the stretch once by then
    ps = [subprocess.Popen([str(TOOL), path, f"{start:.3f}", str(seconds)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                           env=env) for _ in range(sessions)]
    got = [(p.communicate(), p.returncode) for p in ps]
    bad = [err.strip()[-300:] for (_, err), code in got if code != 0]
    if bad:
        raise RuntimeError(f"nvdec_ceiling, {sessions} sessions: {bad[0]}")
    rows = [[float(x) for x in out.split()] for (out, _), _ in got]
    return sum(r[0] for r in rows) / (max(r[2] for r in rows) - min(r[1] for r in rows))


def ceiling(path: str, seconds: float = 4.0) -> dict:
    """{"frames_s", "sessions", "one_session", "by_sessions"} for one file."""
    by = {}
    for n in SESSIONS:
        by[n] = round(rate(path, n, seconds))
        if len(by) > 2 and by[n] < 1.02 * max(v for k, v in by.items() if k != n):
            break                                                 # more sessions no longer help
    best = max(by, key=by.get)
    return {"frames_s": by[best], "sessions": best, "one_session": by[1], "by_sessions": by}


if __name__ == "__main__":
    import decode
    seen = {}
    for w in decode.workloads("--quick" in sys.argv):
        f = w["file_rows"][0][0]
        if w["dataset"] not in seen:
            seen[w["dataset"]] = ceiling(f, 2.0 if "--quick" in sys.argv else 4.0)
            print(w["dataset"], f.rsplit("/", 1)[-1], seen[w["dataset"]], flush=True)
