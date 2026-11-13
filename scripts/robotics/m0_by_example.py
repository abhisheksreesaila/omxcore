"""Robotics M0, after the FAIL: the same vectors (build/robotics/m0/vectors.npz), queried by example instead of by phrase.

- episode R-precision by phrase: each mode's moments pooled per episode (max), the top R episodes (R = the task's episodes).
- one example: each of the 150 episodes as the query, the rest ranked; R-precision against its own task.
- one labelled clip per task: nearest-centroid over all 43 tasks, 20 random draws.
Episode vectors: the episode-mode video embedding, and the mean of its 1 fps frame embeddings.

Run: pixi run -e robotics python scripts/robotics/m0_by_example.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from m0_spike import OUT, SETS, episodes  # noqa: E402


def main():
    v = np.load(OUT / "vectors.npz", allow_pickle=True)
    r = json.loads((OUT / "result.json").read_text())
    tasks = {}
    for repo, (_, k) in SETS.items():
        for e, t in episodes(repo, k)[3]:
            tasks[(repo, e)] = (repo, t)
    keys = sorted(set((a, b) for a, b, _ in v["frame_rows"]))
    fk = [(a, b) for a, b, _ in v["frame_rows"]]
    mean = np.stack([v["frame"][[i for i, k in enumerate(fk) if k == key]].mean(0) for key in keys])
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    res = {"by_phrase_episode_r_precision": {}, "one_example_r_precision": {}, "one_shot_43_way_accuracy": {}}

    q = v["query"]
    for mode, rows in (("frame", "frame_rows"), ("clip", "clip_rows"), ("episode", None)):
        if rows:
            s = q @ v[mode].T
            best = np.full((len(q), len(keys)), -9.0)
            ix = {k: i for i, k in enumerate(keys)}
            for j, (a, b, _) in enumerate(v[rows]):
                best[:, ix[(a, b)]] = np.maximum(best[:, ix[(a, b)]], s[:, j])
        else:
            best = q @ v["episode"].T
        rp = []
        for i, p in enumerate(r["phrases"]):
            want = (p["dataset"], p["task"])
            rel = sum(tasks[k] == want for k in keys)
            top = np.argsort(-best[i], kind="stable")[:rel]
            rp.append(round(sum(tasks[keys[j]] == want for j in top) / rel, 2))
        res["by_phrase_episode_r_precision"][mode] = {"mean": round(float(np.mean(rp)), 3), "per_phrase": rp}

    for name, E in (("episode_video", v["episode"]), ("mean_of_frames", mean)):
        S = E @ E.T
        np.fill_diagonal(S, -9)
        per = {}
        for i, k in enumerate(keys):
            rel = sum(tasks[kk] == tasks[k] for kk in keys) - 1
            top = np.argsort(-S[i], kind="stable")[:rel]
            per.setdefault(k[0], []).append(sum(tasks[keys[j]] == tasks[k] for j in top) / rel)
        allv = [x for xs in per.values() for x in xs]
        res["one_example_r_precision"][name] = {"mean": round(float(np.mean(allv)), 3),
                                                **{d: round(float(np.mean(x)), 2) for d, x in per.items()}}
        by = {}
        for i, k in enumerate(keys):
            by.setdefault(tasks[k], []).append(i)
        rng, acc = np.random.default_rng(0), []
        for _ in range(20):
            shots = {t: rng.choice(ix) for t, ix in by.items()}
            C, T = np.stack([E[i] for i in shots.values()]), list(shots)
            test = [i for i in range(len(keys)) if i not in set(shots.values())]
            pred = np.argmax(E[test] @ C.T, 1)
            acc.append(np.mean([T[p] == tasks[keys[i]] for p, i in zip(pred, test)]))
        res["one_shot_43_way_accuracy"][name] = round(float(np.mean(acc)), 3)
    (OUT / "by_example.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
