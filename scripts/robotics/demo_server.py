"""The robotics demo (D-R08): show one clip, get every clip like it; then export the selection as a LeRobot dataset.

A local page over the engine's public verbs only (F-243): `robot.load_index` (the moments index: search by example, one clip
or several, or by phrase, filtered by robot), `robot.open` + `ds.use_index` / `ds.sql` (each episode's task, robot and length),
`ds.decode` (clips decoded on the GPU, cached as small H.264 previews) and `ds.export` (LeRobot v3, loaded back with lerobot to
prove it); torch only inside lerobot. Standard library server, no framework (D-R12): it is a film set, not a product.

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

from omxcore import robot

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "robotics"
CLIPS = BUILD / "demo" / "clips"
EXPORTS = BUILD / "exports"
PAGE = Path(__file__).with_name("demo.html")
GPU = threading.Lock()
SIDE = 256          # a preview's longest side
EPISODES = "SELECT episode, min(task) AS task, min(robot) AS robot, max(seconds) AS seconds FROM moments GROUP BY episode"


class Pool:
    def __init__(self, index=BUILD / "index.parquet"):
        t = time.perf_counter()
        self.idx = robot.load_index(index)
        names = sorted(set(self.idx.table.column("dataset").to_pylist()))
        self.sets = {r: robot.open(r).use_index(self.idx) for r in names}
        self.meta = {}
        for d, ds in self.sets.items():                       # each episode's facts, by the engine's SQL over its moments
            for row in ds.sql(EPISODES).to_pylist():
                self.meta[(d, row["episode"])] = {"dataset": d, "episode": row["episode"], "task": row["task"],
                                                  "robot": row["robot"], "seconds": round(row["seconds"], 1)}
        self.load_s = time.perf_counter() - t
        self.model_ready = False
        threading.Thread(target=self._warm, daemon=True).start()

    def _warm(self):
        with GPU:
            try:
                self.idx.search(phrase="warm up", k=1)          # loads the embedder plugin (the model)
            except robot.OmxError as e:                         # no model here: search by example still works
                print(f"phrase search unavailable: {e}", flush=True)
            self.idx.search(like=next(iter(self.meta)), k=1)
        self.model_ready = True

    def summary(self):
        robots = {}
        for m in self.meta.values():
            robots[m["robot"]] = robots.get(m["robot"], 0) + m["seconds"]
        devices = {ds.device for ds in self.sets.values()}
        return {"episodes": self.idx.episode_count, "moments": len(self.idx), "hours": round(sum(robots.values()) / 3600, 1),
                "datasets": {d: {"episodes": s.episodes.num_rows, "robot": s.robot, "fps": s.fps} for d, s in self.sets.items()},
                "robots": {r: round(v / 3600, 2) for r, v in robots.items()}, "tasks": len({m["task"] for m in self.meta.values()}),
                "gpu": "cuda" if any(x.startswith("cuda") for x in devices) else "cpu", "model_ready": self.model_ready}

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
            q = {"phrase": body["phrase"].strip()[:300]}
        else:
            like = [(d, int(e)) for d, e in body["like"]]
            q = {"like": like[0] if len(like) == 1 else like}
        with GPU:
            t = time.perf_counter()
            hits = self.idx.search(k=k, where=where, **q).to_pylist()     # the answer is on the host when this returns
            ms = (time.perf_counter() - t) * 1e3
        for h in hits:
            h["score"] = round(h["score"], 4)
            h["seconds"] = self.meta[(h["dataset"], h["episode"])]["seconds"]
        return {"hits": hits, "ms": round(ms, 1), "searched": self.idx.episode_count if where is None else
                sum(m["robot"] == robot_f for m in self.meta.values()), "moments": len(self.idx)}

    def clip(self, d, e):
        """A small H.264 preview of an episode (GPU decode at 8 fps, longest side 256), cached on disk."""
        out = CLIPS / d.replace("/", "__") / f"{e}.mp4"
        if out.exists():
            return out
        fps = 8
        with GPU, self.sets[d].decode(e, fps=fps) as px:
            x = px.numpy()                                      # (n, 3, H, W) uint8 on the host
        h, w = x.shape[-2:]
        s = min(1.0, SIDE / max(h, w))
        oh, ow = int(h * s) // 2 * 2, int(w * s) // 2 * 2
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.mp4")
        with av.open(str(tmp), "w") as c:
            st = c.add_stream("libx264", rate=fps)
            st.height, st.width, st.pix_fmt = oh, ow, "yuv420p"
            st.options = {"crf": "23", "preset": "veryfast", "movflags": "+faststart"}
            for f in x:
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(f.transpose(1, 2, 0)), format="rgb24")
                for p in st.encode(frame.reformat(width=ow, height=oh, format="yuv420p")):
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
            self.sets[d].export(out, episodes=eps)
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
