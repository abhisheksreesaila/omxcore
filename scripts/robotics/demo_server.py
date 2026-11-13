"""The robotics demo (D-R08): show one clip, get every clip like it; then export the selection as a LeRobot dataset.

A local page over the engine's verbs (omxcore.robot) on the GPU: search by example (one clip or several), by phrase (a rough
first cut), filtered by robot; clips are decoded on the GPU and cached as small H.264 previews; Export writes LeRobot v3
and loads it back with lerobot to prove it. Standard library server, no framework (D-R12): it is a film set, not a product.

Run: pixi run -e robotics python scripts/robotics/demo_server.py [--port 8765]   then open http://localhost:8765
"""
import argparse
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import omx  # noqa: F401  (omxcore from this checkout)
import av
import numpy as np
import torch
import torch.nn.functional as F

from omxcore import robot

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "robotics"
CLIPS = BUILD / "demo" / "clips"
EXPORTS = BUILD / "exports"
PAGE = Path(__file__).with_name("demo.html")
GPU = threading.Lock()


class Pool:
    def __init__(self):
        t = time.perf_counter()
        self.idx = robot.Index.load(BUILD / "index.parquet")
        self.sets = {r: robot.open_lerobot(r) for r in sorted(set(self.idx.table["dataset"].to_pylist()))}
        ep = self.idx.episodes
        self.meta = {(d, e): {"dataset": d, "episode": e, "task": t, "robot": r, "seconds": round(s, 1)}
                     for d, e, t, r, s in zip(ep["dataset"].to_pylist(), ep["episode"].to_pylist(), ep["task"].to_pylist(),
                                              ep["robot"].to_pylist(), ep["seconds"].to_pylist())}
        self.load_s = time.perf_counter() - t
        self.model_ready = False
        threading.Thread(target=self._warm, daemon=True).start()

    def _warm(self):
        with GPU:
            self.idx.phrase_vector("warm up")
            self.idx.search(self.idx.ep_keys[0], k=1)
        self.model_ready = True

    def summary(self):
        ep = self.idx.episodes
        robots = {}
        for r, s in zip(ep["robot"].to_pylist(), ep["seconds"].to_pylist()):
            robots[r] = robots.get(r, 0) + s
        return {"episodes": len(self.idx.ep_keys), "moments": len(self.idx), "hours": round(sum(robots.values()) / 3600, 1),
                "datasets": {d: {"episodes": s.episodes.num_rows, "robot": s.robot, "fps": s.fps} for d, s in self.sets.items()},
                "robots": {r: round(v / 3600, 2) for r, v in robots.items()}, "tasks": len(set(ep["task"].to_pylist())),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "model_ready": self.model_ready}

    def sample(self, n, seed):
        rng = random.Random(seed)
        by_task = {}
        for k, m in self.meta.items():
            by_task.setdefault((k[0], m["task"]), []).append(k)
        keys = [rng.choice(v) for v in by_task.values()]
        rng.shuffle(keys)
        return [self.meta[k] for k in keys[:n]]

    def search(self, body):
        k = int(body.get("k", 24))
        robot_f = body.get("robot")
        where = f"robot = '{robot_f}'" if robot_f in {m['robot'] for m in self.meta.values()} else None
        if body.get("phrase"):
            q = body["phrase"].strip()[:300]
        else:
            q = [(d, int(e)) for d, e in body["like"]]
            q = q[0] if len(q) == 1 else q
        with GPU:
            torch.cuda.synchronize()
            t = time.perf_counter()
            hits = self.idx.search(q, k=k, where=where)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t) * 1e3
        for h in hits:
            h["seconds"] = self.meta[(h["dataset"], h["episode"])]["seconds"]
        return {"hits": hits, "ms": round(ms, 1), "searched": len(self.idx.ep_keys) if where is None else
                sum(m["robot"] == robot_f for m in self.meta.values()), "moments": len(self.idx)}

    def clip(self, d, e):
        """A small H.264 preview of an episode (GPU decode at 8 fps, longest side 256), cached on disk."""
        out = CLIPS / d.replace("/", "__") / f"{e}.mp4"
        if out.exists():
            return out
        ds = self.sets[d]
        secs = ds.episode(e)["seconds"]
        fps = 8
        ts = [i / fps for i in range(int(secs * fps))]
        with GPU:
            x = robot.frames(ds, e, ts)
            h, w = x.shape[-2:]
            s = min(1.0, 256 / max(h, w))
            if s < 1:
                x = F.interpolate(x.float(), size=(int(h * s) // 2 * 2, int(w * s) // 2 * 2), mode="bilinear", antialias=True)
            x = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.mp4")
        with av.open(str(tmp), "w") as c:
            st = c.add_stream("libx264", rate=fps)
            st.height, st.width, st.pix_fmt = x.shape[1], x.shape[2], "yuv420p"
            st.options = {"crf": "23", "preset": "veryfast", "movflags": "+faststart"}
            for f in x:
                for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                    c.mux(p)
            for p in st.encode():
                c.mux(p)
        tmp.rename(out)
        return out

    def export(self, body):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        picks = {}
        for d, e in body["episodes"]:
            picks.setdefault(d, []).append(int(e))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        made = []
        for d, eps in picks.items():
            out = EXPORTS / f"{stamp}-{d.split('/')[-1]}-{len(eps)}"
            t = time.perf_counter()
            robot.export(self.sets[d], eps, out)
            ms = (time.perf_counter() - t) * 1e3
            ld = LeRobotDataset(f"local/{out.name}", root=out)
            item = ld[0]
            made.append({"dataset": d, "episodes": len(eps), "frames": len(ld), "path": str(out.relative_to(ROOT)),
                         "ms": round(ms), "lerobot_loads": True, "keys": sorted(k for k in item if not k.startswith("_"))[:8]})
        return {"exports": made}


class Handler(BaseHTTPRequestHandler):
    pool: Pool = None

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store" if ctype != "video/mp4" else "max-age=86400")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        p = self.path.split("?")[0]
        try:
            if p == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if p == "/api/pool":
                return self._send(200, self.pool.summary())
            if p == "/api/sample":
                q = dict(x.split("=") for x in self.path.split("?")[1].split("&")) if "?" in self.path else {}
                return self._send(200, self.pool.sample(int(q.get("n", 24)), int(q.get("seed", 1))))
            if p.startswith("/clip/"):
                d, e = p[len("/clip/"):].rsplit("/", 1)
                d = d.replace("__", "/")
                if (d, int(e.split(".")[0])) not in self.pool.meta:
                    return self._send(404, {"error": "no such episode"})
                return self._send(200, self.pool.clip(d, int(e.split(".")[0])).read_bytes(), "video/mp4")
            self._send(404, {"error": "not found"})
        except Exception as ex:   # a film set: show the error on the page
            self._send(500, {"error": f"{type(ex).__name__}: {ex}"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            if self.path == "/api/search":
                return self._send(200, self.pool.search(body))
            if self.path == "/api/export":
                return self._send(200, self.pool.export(body))
            self._send(404, {"error": "not found"})
        except Exception as ex:
            self._send(500, {"error": f"{type(ex).__name__}: {ex}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--pregen", action="store_true", help="make every clip preview in the background")
    a = ap.parse_args()
    Handler.pool = Pool()
    if a.pregen:   # make every preview behind the server, so the film never waits on a clip
        def pregen():
            for i, (d, e) in enumerate(list(Handler.pool.meta)):
                Handler.pool.clip(d, e)
                if i % 200 == 0:
                    print(f"previews {i}/{len(Handler.pool.meta)}", flush=True)
            print("previews done", flush=True)
        threading.Thread(target=pregen, daemon=True).start()
    print(f"pool loaded in {Handler.pool.load_s:.1f} s; http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
