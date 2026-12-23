"""F-232 area 4: the whole flow, the engine end to end vs the best assembled stack (LeRobot + Polars + torchcodec + FAISS).

    pixi run -e robotics python scripts/bench/robotics/fused.py [--quick]

The flow, timed stage by stage, from nothing open to an exported dataset (every run opens the dataset afresh; the page
cache is warm after the warm-up run):
  open      engine: omxcore.robot._lib.Dataset(path)          stack: lerobot LeRobotDatasetMetadata(repo, root)
  select    engine: SQL over its episodes table                stack: Polars over the metadata's episodes table
            (episodes longer than the median, a slice of the dataset by episode_index)
  decode    1 frame every 0.5 s (mid-frame) of every selected episode, uint8 (N,3,H,W) left on the GPU
            engine: Dataset.frames_device (torch reads it zero copy)   stack: torchcodec VideoDecoder(cuda), per file,
            opened in its faster "approximate" mode; both sides open their decoders in every run
            stack_pynv: the same stack with PyNvVideoCodec's MultiVideoDecoder (8 files at once; frame index =
            floor(time * fps)); its decoder object is kept for the process, in its favour: making one takes ~2 s
  embed     the plugin's, the same code in both (timed separately, not in `total`): a stand-in embedder on the GPU,
            8x8 average pool of each frame -> 192-d, L2-normalised (a real model's time belongs to its plugin)
  search    nearest-k by example: rank the selected episodes by their normalised mean vector against the first one's, k 5
            engine: VectorIndex(add_rows, build on the GPU, group_vector, search group_mean, exclude the example)
            stack: torch index_add group means on the GPU + faiss GpuIndexFlatIP over torch tensors (torch_utils);
            its StandardGpuResources made once a process (the engine's GPU context is also kept)
  export    the k episodes + the example as a LeRobot v3 dataset
            engine: Dataset.export (F-229, the engine's native export)
            stack: tests/reference/robot_ref/exporter.py (pyarrow + Python, with its own open of the dataset; LeRobot
            has no exporter of a subset, so this is the assembled stack's best)
Answers checked equal before any time counts: the same selected episodes; frames within 3/255 MAD; the same k episodes
(from each stack's own frames and vectors); the exported data rows (types and values: each side writes its own Parquet bytes).
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402

K = 5


def _robot_ref():
    """The reference (tests/reference/robot_ref, the tests' oracle since F-243): its dataset and exporter modules."""
    sys.path.insert(0, str(C.ROOT / "tests" / "reference"))
    C.import_native()                         # the `omxcore` link the reference's error imports resolve through
    from robot_ref import dataset, exporter
    return dataset, exporter


def plan(dataset: str, quick: bool) -> dict:
    import pyarrow.parquet as pq
    root = C.dataset_root(dataset)
    lengths = pq.read_table(sorted(str(p) for p in (root / "meta/episodes").rglob("*.parquet")),
                            columns=["length"])["length"].to_numpy()
    med = int(np.median(lengths))
    upto = (10 if quick else 50) if dataset == C.SO100 else (60 if quick else 400)
    return {"dataset": dataset, "root": str(root), "min_length": med, "max_episode": upto, "k": K}


def embed(frames):
    """The stand-in embedder plugin: (N,3,H,W) uint8 on the GPU -> (N,192) float32 unit rows."""
    import torch
    x = torch.nn.functional.adaptive_avg_pool2d(frames.float(), (8, 8)).reshape(frames.shape[0], -1)
    return torch.nn.functional.normalize(x, dim=-1)


def sample_rows(episodes, fps):
    rows, groups = [], []
    half = 0.5 / fps
    for e, length in episodes:
        n = length / fps - 1.0 / fps
        ts = [k * 0.5 + half for k in range(int(n / 0.5) + 1) if k * 0.5 + half < n]
        rows += [(int(e), float(t)) for t in ts]
        groups += [int(e)] * len(ts)
    return rows, groups


def _export(cfg, episodes, out: Path):
    dsmod, exp = _robot_ref()
    if out.exists():
        shutil.rmtree(out)                    # the harness's own scratch output under ~/.cache/f232-bench/fused
    ref = dsmod.open_lerobot(cfg["root"])
    exp.export(ref, episodes, out)
    return out


def _data_sha1(out: Path) -> str:
    """The exported data rows (types and values, the file metadata aside), as the export tests compare them: the engine and
    the reference write their own Parquet bytes, so the table is what must be equal."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pq.read_table(sorted(str(p) for p in (out / "data").rglob("*.parquet"))).replace_schema_metadata(None).combine_chunks()
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, t.schema) as w:
        w.write_table(t)
    return hashlib.sha1(sink.getvalue().to_pybytes()).hexdigest()


def _stage(times, name, t0):
    import torch
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    times.setdefault(name, []).append((t1 - t0) * 1e3)
    return t1


def flow_engine(cfg, out: Path, times: dict, keep: dict | None):
    import torch
    native = C.import_native()
    t = time.perf_counter()
    ds = native.Dataset(cfg["root"])
    t = _stage(times, "open", t)
    r = ds.sql(f"SELECT episode_index, length FROM episodes WHERE length > {cfg['min_length']} AND episode_index < "
               f"{cfg['max_episode']} ORDER BY episode_index")
    eps = list(zip(r["episode_index"].to_pylist(), r["length"].to_pylist()))
    t = _stage(times, "select", t)
    rows, groups = sample_rows(eps, ds.fps)
    f = ds.frames_device(rows)
    frames = torch.as_tensor(f, device="cuda")
    t = _stage(times, "decode", t)
    vec = embed(frames)
    t = _stage(times, "embed (plugin)", t)
    if keep is not None:
        keep["frames"] = frames.cpu().numpy()
    del frames
    f.release()
    idx = native.VectorIndex(vec.shape[1])
    idx.add_rows(vec, np.asarray(groups, np.int64))          # the CUDA tensor itself: the vectors stay on the GPU (F-245)
    idx.build(gpu=True)
    ex = eps[0][0]
    ids, _ = idx.search(idx.group_vector([ex]), k=cfg["k"], unit="group_mean", exclude=[ex], device="gpu")
    t = _stage(times, "search", t)
    if out.exists():
        shutil.rmtree(out)                    # the harness's own scratch output under ~/.cache/f232-bench/fused
    ds.export(out, episodes=[ex] + ids.tolist())
    t = _stage(times, "export", t)
    ds.close()
    idx.close()
    return {"episodes": [e for e, _ in eps], "frames": len(rows), "topk": ids.tolist(), "example": ex}


_FAISS_RES = None
_PYNV = None


def _decode_torchcodec(by_file, n):
    import torch
    from torchcodec.decoders import VideoDecoder, set_cuda_backend
    frames = None
    with set_cuda_backend("nvdec"):
        for path, items in by_file.items():
            got = VideoDecoder(path, device="cuda", seek_mode="approximate").get_frames_played_at([s for _, s in items]).data
            if frames is None:
                frames = torch.empty((n,) + tuple(got.shape[1:]), dtype=torch.uint8, device="cuda")
            frames[torch.tensor([i for i, _ in items], device="cuda")] = got
    return frames


def _decode_pynv(by_file, n, fps):
    global _PYNV
    if _PYNV is None:
        _PYNV = C.PyNvFrames()
    want = [None] * n
    for path, items in by_file.items():
        for i, s in items:
            want[i] = (path, int(np.floor(s * fps + 1e-6)))
    return _PYNV.get(want)


def flow_stack_pynv(cfg, out: Path, times: dict, keep: dict | None):
    return flow_stack(cfg, out, times, keep, pynv=True)


def flow_stack(cfg, out: Path, times: dict, keep: dict | None, pynv: bool = False):
    import torch
    import polars as pl
    import faiss
    import faiss.contrib.torch_utils  # noqa: F401  (GPU indexes take torch CUDA tensors)
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    t = time.perf_counter()
    meta = LeRobotDatasetMetadata(cfg["dataset"], root=cfg["root"])
    t = _stage(times, "open", t)
    cam = meta.video_keys[0]
    cols = ["episode_index", "length", f"videos/{cam}/chunk_index", f"videos/{cam}/file_index",
            f"videos/{cam}/from_timestamp", f"videos/{cam}/to_timestamp"]
    epdf = pl.from_arrow(meta.episodes.data.table.select(cols)) \
        .filter((pl.col("length") > cfg["min_length"]) & (pl.col("episode_index") < cfg["max_episode"])) \
        .sort("episode_index")
    eps = list(zip(epdf["episode_index"].to_list(), epdf["length"].to_list()))
    t = _stage(times, "select", t)
    rows, groups = sample_rows(eps, meta.fps)
    by = {r[0]: r for r in epdf.iter_rows()}
    by_file = {}
    for i, (e, s) in enumerate(rows):
        _, _, ch, fi, t0, _ = by[e]
        path = str(Path(cfg["root"]) / meta.video_path.format(video_key=cam, chunk_index=ch, file_index=fi))
        by_file.setdefault(path, []).append((i, t0 + s))
    frames = _decode_pynv(by_file, len(rows), meta.fps) if pynv else _decode_torchcodec(by_file, len(rows))
    t = _stage(times, "decode", t)
    vec = embed(frames)
    t = _stage(times, "embed (plugin)", t)
    if keep is not None:
        keep["frames"] = frames.cpu().numpy()
    del frames
    ep_ids = torch.tensor([e for e, _ in eps], device="cuda")
    g = torch.searchsorted(ep_ids, torch.tensor(groups, device="cuda"))
    gm = torch.nn.functional.normalize(torch.zeros(len(eps), vec.shape[1], device="cuda").index_add_(0, g, vec), dim=-1)
    global _FAISS_RES
    if _FAISS_RES is None:                     # kept for the process, as the engine keeps its GPU context
        _FAISS_RES = faiss.StandardGpuResources()
    gi = faiss.GpuIndexFlatIP(_FAISS_RES, vec.shape[1])
    gi.add(gm)
    _, I = gi.search(gm[0:1], cfg["k"] + 1)
    topk = [eps[i][0] for i in I[0].tolist() if i != 0][:cfg["k"]]
    t = _stage(times, "search", t)
    _export(cfg, [eps[0][0]] + topk, out)
    t = _stage(times, "export", t)
    return {"episodes": [e for e, _ in eps], "frames": len(rows), "topk": topk, "example": eps[0][0]}


def _worker(flow, name):
    def run(cfg):
        out = C.CACHE / "fused" / name / cfg["dataset"].replace("/", "_")
        keep = {}
        ans = flow(cfg, out, {}, keep)                       # the answer run (also the first, cold-ish run)
        d = C.CACHE / "answers" / "fused" / cfg["dataset"].replace("/", "_")
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{name}.npy", keep["frames"])
        ans["export_sha1"] = _data_sha1(out)
        ans["frames_path"] = str(d / f"{name}.npy")
        times = {}
        flow(cfg, out, times, None)                          # warm-up
        times = {}
        for _ in range(cfg["repeats"]):
            flow(cfg, out, times, None)
        stages = {k: C.summarize(v) for k, v in times.items()}
        total = [sum(v[i] for k, v in times.items() if not k.startswith("embed")) for i in range(cfg["repeats"])]
        return {"answer": ans, "stages": stages, "total_ms": C.summarize(total)}
    return run


TOOLS = {"engine": _worker(flow_engine, "engine"), "stack": _worker(flow_stack, "stack"),
         "stack_pynv": _worker(flow_stack_pynv, "stack_pynv")}


def differences(e: dict, s: dict) -> tuple:
    """What a stack's answers `s` do not share with the engine's `e` (none: []), and the largest frame difference."""
    why = []
    if e["episodes"] != s["episodes"]:
        why.append("selected episodes differ")
    fa, fb = np.load(e["frames_path"]), np.load(s["frames_path"])
    mad = np.abs(fa.astype(np.int16) - fb.astype(np.int16)).reshape(len(fa), -1).mean(1) if fa.shape == fb.shape else None
    if mad is None or (mad > 3).any():
        why.append("frames differ" if mad is None else f"{int((mad > 3).sum())} frames past 3/255")
    if e["topk"] != s["topk"]:
        why.append(f"top-k {e['topk']} vs {s['topk']}")
    if e["export_sha1"] != s["export_sha1"]:
        why.append("exported data differ")
    return why, None if mad is None else float(mad.max())


def main():
    a = C.parse_args()
    payload = C.start_payload("fused", a.quick, a.require_quiet)
    payload["datasets"], rows, notes = [], [], []
    for ds in (C.SO100, C.LIBERO):
        cfg = dict(plan(ds, a.quick), repeats=a.repeats)
        res = {t: C.run_worker(Path(__file__), t, cfg) for t in TOOLS}
        for t, r in res.items():
            print(f"[fused] {ds} {t}: {r.get('error', 'ok')[:400]}", flush=True)
        checks = {}
        for t, r in res.items():                             # each stack against the engine; the engine's own time stands when one agrees
            if "error" in r or "error" in res["engine"]:
                checks[t] = {"equal": False, "why": "a stack failed"}
                continue
            why, mad = differences(res["engine"]["answer"], r["answer"]) if t != "engine" else ([], 0.0)
            checks[t] = {"equal": not why, "why": "; ".join(why) or "equal", "max_mad": mad}
        if not any(c["equal"] for t, c in checks.items() if t != "engine"):
            checks["engine"] = {"equal": False, "why": "no stack agrees with it"}
        for t, r in res.items():
            if "error" in r:
                rows.append([ds, t, "-", "-", "error: " + r["error"][:200]])
                continue
            ok = checks[t]["equal"]
            for st, v in r["stages"].items():
                rows.append([ds, t, st, C.fmt_time(v) if ok else "-", ""])
            rows.append([ds, t, "**total (without embed)**", C.fmt_time(r["total_ms"]) if ok else "-", checks[t]["why"]])
        payload["datasets"].append({"dataset": ds, "plan": cfg, "checks": checks, "results": res})
    payload["state_after"] = C.machine_state()
    notes += ["every run opens the dataset afresh; ms = median (min-max) over repeats after one warm-up run",
              "every side opens the dataset and its video decoders in every run (stack_pynv: below); torchcodec opens in approximate mode (no scan of the file)",
              "stack_pynv: the stack with PyNvVideoCodec 3's MultiVideoDecoder for the decode; its decoder object is kept for the process (making one takes ~2 s)",
              "export: the engine's Dataset.export (F-229) vs tests/reference/robot_ref/exporter.py for the stack; their data Parquet checked equal",
              "engine search: the index reads the vectors from GPU memory (VectorIndex.add_rows takes the CUDA tensor)"]
    C.write_report("fused", payload, rows, ["dataset", "stack", "stage", "ms median (min-max)", "check"], notes, a.quick)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        C.worker_main(TOOLS)
    else:
        main()
