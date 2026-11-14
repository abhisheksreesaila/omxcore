"""Robotics M0 (docs/goals/robotics/GOAL.md): do EmbeddingGemma 2 embeddings find the moments a phrase describes?

150 episodes (3 per LIBERO task, 10 per SO-100 set), main camera only, frames decoded on the CPU (PyAV) at 2 fps.
- frame mode: one image embedding a second.
- clip mode: one video embedding per 4 s window (8 frames), every 2 s.
- episode mode: one video embedding per episode (its 1 fps frames, at most 32), the moment being the whole episode.
Attempt 1 (2026-11-13): 280 vision tokens a frame (the default), frame and clip modes. Attempt 2: 70 tokens (the model's
smallest budget; the sources are 256-640 px), frames embedded on the GPU (gemma_embed.py), and the episode mode.
The 10 phrases (scripts/robotics/m0_phrases.json) were written before anything here ran. A top-10 moment is a hit when its
episode's task is the phrase's task. Writes build/robotics/m0/result.json and the embeddings (m0/vectors.npz, reused by M3).

Run: pixi run -e robotics python scripts/robotics/m0_spike.py
"""
import importlib
import json
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download

import omx  # noqa: F401  (omxcore from this checkout)
from omxcore.robot.plugins import import_plugin
gemma_embed = importlib.import_module(import_plugin("embeddinggemma").__name__ + ".gemma")   # the model is a plugin (F-230)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "robotics" / "m0"
SETS = {  # dataset: (camera, episodes per task)
    "lerobot/libero": ("observation.images.image", 3),
    "lerobot/svla_so100_pickplace": ("observation.images.top", 10),
    "lerobot/svla_so100_sorting": ("observation.images.top", 10),
    "lerobot/svla_so100_stacking": ("observation.images.top", 10),
}
FPS = 2.0          # decode rate
CLIP_S, STRIDE_S = 4.0, 2.0
TOKENS = 70        # vision tokens a frame (attempt 1: 280)
SIDE = 256         # frames are resized to at most this side before embedding (LIBERO is 256 already)


def episodes(repo, per_task):
    root = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=["meta/**", "data/**"]))
    info = json.loads((root / "meta/info.json").read_text())
    tasks = pq.read_table(root / "meta/tasks.parquet").to_pylist()
    task_name = {t["task_index"]: t["__index_level_0__"] for t in tasks}
    meta = pq.read_table(sorted((root / "meta/episodes").rglob("*.parquet")))
    data = pq.read_table(sorted((root / "data").rglob("*.parquet")), columns=["episode_index", "task_index"])
    first = data.group_by("episode_index").aggregate([("task_index", "min")])
    ep_task = dict(zip(first["episode_index"].to_pylist(), first["task_index_min"].to_pylist()))
    chosen, seen = [], {}
    for e in sorted(ep_task):
        t = ep_task[e]
        if seen.get(t, 0) < per_task:
            seen[t] = seen.get(t, 0) + 1
            chosen.append(e)
    return root, info, meta, [(e, task_name[ep_task[e]]) for e in chosen]


def decode(path, t0, t1, fps):
    """Frames of [t0, t1) at `fps`, nearest decoded frame at or after each sample time (HWC uint8)."""
    want = list(np.arange(t0, t1, 1.0 / fps))
    out = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        c.seek(int(max(t0 - 1.0, 0) / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t < want[0] - 1e-6:
                continue
            if t >= t1:
                break
            while want and t >= want[0] - 1e-6:
                img = f.to_image()
                if max(img.size) > SIDE:
                    img.thumbnail((SIDE, SIDE))
                out.append((want.pop(0), np.asarray(img)))
            if not want:
                break
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    phrases = json.loads((ROOT / "scripts/robotics/m0_phrases.json").read_text())["phrases"]
    rows = []      # (dataset, episode, task, t, frame)
    t_dec = time.perf_counter()
    licences = {}
    for repo, (cam, per_task) in SETS.items():
        root, info, meta, chosen = episodes(repo, per_task)
        licences[repo] = info.get("license") or "see dataset card"
        snapshot_download(repo, repo_type="dataset", allow_patterns=[f"videos/{cam}/**"])
        by_ep = {r["episode_index"]: r for r in meta.to_pylist()}
        for e, task in chosen:
            r = by_ep[e]
            path = root / info["video_path"].format(video_key=cam, chunk_index=r[f"videos/{cam}/chunk_index"],
                                                    file_index=r[f"videos/{cam}/file_index"])
            t0, t1 = r[f"videos/{cam}/from_timestamp"], r[f"videos/{cam}/to_timestamp"]
            for t, f in decode(path, t0, t1, FPS):
                rows.append((repo, e, task, round(t - t0, 3), f))
    t_dec = time.perf_counter() - t_dec
    n_eps = len({(r[0], r[1]) for r in rows})
    print(f"decoded {len(rows)} frames of {n_eps} episodes in {t_dec:.1f} s")

    model = gemma_embed.load(tokens=TOKENS)
    q = gemma_embed.embed_text(model, [p["phrase"] for p in phrases])

    # frame mode: 1 frame a second
    fr = [r for r in rows if abs((r[3] * 1.0) - round(r[3])) < 1e-6]
    torch.cuda.synchronize(); t = time.perf_counter()
    fv = []
    for shape in sorted({r[4].shape for r in fr}):    # one frame size per call (each dataset has one)
        idx = [i for i, r in enumerate(fr) if r[4].shape == shape]
        x = torch.from_numpy(np.stack([fr[i][4] for i in idx])).permute(0, 3, 1, 2).contiguous().cuda()
        fv.append((idx, gemma_embed.embed_images(model, x)))
    order = np.concatenate([np.array(i) for i, _ in fv])
    fv = np.concatenate([v for _, v in fv])[np.argsort(order, kind="stable")]
    torch.cuda.synchronize(); t_frame = time.perf_counter() - t

    # clip mode: 4 s windows every 2 s, 8 frames each
    per = int(CLIP_S * FPS)
    clips, cl = [], []
    by_ep = {}
    for r in rows:
        by_ep.setdefault((r[0], r[1]), []).append(r)
    for (repo, e), rs in by_ep.items():
        for s in range(0, max(len(rs) - per, 0) + 1, int(STRIDE_S * FPS)):
            w = rs[s:s + per]
            if len(w) == per:
                clips.append(np.stack([x[4] for x in w]))
                cl.append(w[0])
    torch.cuda.synchronize(); t = time.perf_counter()
    cv = model.encode([{"video": c} for c in clips], batch_size=8, normalize_embeddings=True)
    torch.cuda.synchronize(); t_clip = time.perf_counter() - t

    # episode mode: the whole episode at 1 fps (at most 32 frames, spread evenly)
    eps, el = [], []
    for (repo, e), rs in by_ep.items():
        one = [x for x in rs if abs(x[3] - round(x[3])) < 1e-6]
        pick = np.linspace(0, len(one) - 1, min(len(one), 32)).round().astype(int)
        eps.append(np.stack([one[i][4] for i in pick]))
        el.append(rs[0])
    torch.cuda.synchronize(); t = time.perf_counter()
    ev = model.encode([{"video": c} for c in eps], batch_size=4, normalize_embeddings=True)
    torch.cuda.synchronize(); t_ep = time.perf_counter() - t

    result = {"datasets": licences, "episodes": n_eps, "distinct_tasks": len({(r[0], r[2]) for r in rows}),
              "decode": {"frames": len(rows), "seconds": round(t_dec, 1), "fps_cpu": round(len(rows) / t_dec, 1)},
              "vision_tokens": TOKENS, "phrases": phrases, "modes": {}}
    for mode, vecs, meta_rows, nframes, secs in (("frame", fv, fr, len(fr), t_frame), ("clip", cv, cl, len(clips) * per, t_clip),
                                                       ("episode", ev, el, sum(len(x) for x in eps), t_ep)):
        sims = q @ vecs.T
        per_phrase = []
        for i, p in enumerate(phrases):
            top = np.argsort(-sims[i], kind="stable")[:10]
            hits = [(meta_rows[j][0] == p["dataset"] and meta_rows[j][2] == p["task"]) for j in top]
            per_phrase.append({"phrase": p["phrase"], "p_at_10": sum(hits) / 10,
                               "top": [{"dataset": meta_rows[j][0], "episode": meta_rows[j][1], "t": meta_rows[j][3],
                                        "task": meta_rows[j][2], "score": round(float(sims[i, j]), 4), "hit": h}
                                       for j, h in zip(top, hits)]})
        result["modes"][mode] = {"vectors": len(vecs), "frames_embedded": nframes, "seconds": round(secs, 2),
                                 "frames_per_s": round(nframes / secs, 1),
                                 "mean_p_at_10": round(float(np.mean([x["p_at_10"] for x in per_phrase])), 3),
                                 "per_phrase": per_phrase}
        print(mode, result["modes"][mode]["mean_p_at_10"], [x["p_at_10"] for x in per_phrase], f"{nframes / secs:.0f} frames/s")
    result["chosen"] = max(result["modes"], key=lambda m: result["modes"][m]["mean_p_at_10"])
    (OUT / "result.json").write_text(json.dumps(result, indent=1))
    np.savez(OUT / "vectors.npz", frame=fv, clip=cv, episode=ev, query=q,
             frame_rows=np.array([(r[0], r[1], r[3]) for r in fr], dtype=object),
             clip_rows=np.array([(r[0], r[1], r[3]) for r in cl], dtype=object))


if __name__ == "__main__":
    main()
