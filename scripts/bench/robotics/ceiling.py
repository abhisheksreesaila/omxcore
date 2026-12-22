"""F-232: the card's decoder ceiling for the video of each decode case: raw NVDEC, no colour conversion, no copy.

    pixi run -e robotics python scripts/bench/robotics/ceiling.py [--quick]

`build/nvdec_ceiling` (mojo/tools/nvdec_ceiling.mojo) decodes the first 5,000 pictures of one file in a circle. Each session is a process of
its own. When all of them are decoding, they are told one time window; each counts the pictures shown inside it and keeps decoding past its end, so
no session ever runs beside an idle engine. Every session count in SESSIONS is measured and the best one is the ceiling: with several decoder engines
an uneven count can be slower than the next even one. decode.py divides each tool's frames/s by it. A sparse case returns fewer frames than must be
decoded to reach them, so its share understates how busy the decoder is."""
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


def rate(path: str, sessions: int, seconds: float) -> float:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(C.gpu_index()))
    ps = [subprocess.Popen([str(TOOL), path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
          for _ in range(sessions)]
    try:
        for p in ps:
            if p.stdout.readline().strip() != "ready":
                raise RuntimeError(f"nvdec_ceiling, {sessions} sessions: {p.communicate()[1].strip()[-300:]}")
        start = time.time() + 0.5
        for p in ps:
            p.stdin.write(f"{start:.6f} {start + seconds:.6f}\n")
            p.stdin.flush()
        total = 0.0
        for p in ps:
            out, err = p.communicate(timeout=60)
            if p.returncode != 0:
                raise RuntimeError(f"nvdec_ceiling, {sessions} sessions: {err.strip()[-300:]}")
            count, t0, t1 = (float(x) for x in out.split())
            if count <= 0 or not 0.9 * seconds < t1 - t0 < 1.1 * seconds:
                raise RuntimeError(f"nvdec_ceiling, {sessions} sessions: {count:.0f} pictures in {t1 - t0:.2f} s of a {seconds} s window")
            total += count / (t1 - t0)
        return total
    finally:
        for p in ps:
            if p.poll() is None:
                p.kill()
                p.wait()


def ceiling(path: str, seconds: float = 4.0) -> dict:
    """{"frames_s", "sessions", "one_session", "by_sessions", "failed"} for one file. A session count that fails (no memory, say) is left out
    and named; with none left it raises."""
    by, failed = {}, {}
    for n in SESSIONS:
        try:
            by[n] = round(rate(path, n, seconds))
        except Exception as e:
            failed[n] = str(e)
    if 1 not in by:
        raise RuntimeError(failed[1])
    best = max(by, key=by.get)
    return {"frames_s": by[best], "sessions": best, "one_session": by[1], "by_sessions": by, "failed": failed}


if __name__ == "__main__":
    import decode
    seen = {}
    for w in decode.workloads("--quick" in sys.argv):
        f = w["file_rows"][0][0]
        if w["dataset"] not in seen:
            seen[w["dataset"]] = ceiling(f, 1.0 if "--quick" in sys.argv else 4.0)
            print(w["dataset"], f.rsplit("/", 1)[-1], seen[w["dataset"]], flush=True)
