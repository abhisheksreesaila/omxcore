"""F-232 area 5 (F-260): feed training batches: the engine's loader (F-251) vs DALI, torchcodec and PyNvVideoCodec loaders.

    pixi run -e robotics python scripts/bench/robotics/loader.py [--quick] [--tools engine,dali,...]

Work: one camera, one frame a sample, batches of 32, as float32 (B,3,H,W) in [0,1] on the GPU, no resize (the tools' resize
filters differ, so a resize would compare filters). One epoch over the chosen episodes, in two orders:
  scan      every frame in dataset order
  shuffled  one fixed random order, drawn once by the engine's loader and replayed by every other tool
Each tool runs a whole epoch at a time; a run ends when the last batch is on the GPU. The consumer does nothing else, so
this is the loader's own ceiling, not a training speed.

Tools (each in its own process):
  engine           Dataset.loader(prefetch=3), its background thread and NVDEC
  dali             fn.experimental.readers.video(device="gpu") over a file_list, normalised to float CHW in the pipeline,
                   prefetch_queue_depth 3. scan: a line a run of consecutive frames; shuffled: a line a frame, because
                   the order is given from outside, which its reader is not made for (it seeks for every frame)
  dali_own_shuffle shuffled only: the way DALI shuffles, random_shuffle=True over runs with a 1024-frame buffer. Its order is
                   its own and only mixes frames within the buffer, so it is an easier job than a full shuffle
  torchcodec_gpu   torchcodec VideoDecoder(device="cuda", NVDEC), decoders kept, a batch at a time
  torchcodec_cpu   the usual LeRobot way: a torch DataLoader, worker processes decoding with torchcodec on the CPU, pinned
                   memory, copied to the GPU
  pynvvideocodec   PyNvVideoCodec 3 MultiVideoDecoder kept, a batch at a time
  pynv_simple      the same with SimpleDecoder, one kept a file
The engine and DALI work up to 3 batches ahead; the tools with no prefetch of their own (torchcodec_gpu, pynv*) are timed
both without and with a background thread doing that, and the faster counts. DALI's pipeline runs on across epochs: up to 3 batches of the next epoch are
ready when its timer starts (3 of 15 in --quick, a few in a thousand in a full run), which favours DALI.
Checked before any time counts: every tool's frames against the engine's, in order, mean difference <= 3/255 a frame.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import decode as D  # noqa: E402

import numpy as np  # noqa: E402

BATCH = 32
SEED = 7
AHEAD = 3
CHECK = 256                    # frames kept for the check, evenly spaced over the epoch


def _open(cfg):
    C.import_native()
    from omxcore import robot
    return robot.open(cfg["root"])


def _engine_loader(ds, cfg):
    return ds.loader(batch_size=BATCH, cameras=[cfg["camera"]], state=False, action=False, episodes=cfg["episodes"],
                     shuffle=cfg["order"] == "shuffled", seed=SEED, prefetch=AHEAD, output="torch")


def _order(cfg) -> list:
    """The epoch's (file, frame index in the file), in the order the engine's loader serves it."""
    info, _, eps = D._episodes(Path(cfg["root"]))
    fps, by = float(info["fps"]), {e["episode_index"]: e for e in eps}
    out = []
    ds = _open(cfg)
    with _engine_loader(ds, cfg) as ldr:
        ldr.set_epoch(0)
        for b in ldr:
            for e, f in zip(b["episode_index"].tolist(), b["frame_index"].tolist()):
                out.append((by[e]["file"], int(round(by[e]["from"] * fps)) + f))
    return out


def _ahead(make):
    """`make()`'s batches from a background thread, up to AHEAD of them waiting: what the engine's own prefetch does."""
    import queue
    import threading

    def epoch():
        q, end = queue.Queue(AHEAD), object()

        def work():
            try:
                for b in make():
                    q.put(b)
                q.put(end)
            except BaseException as e:            # the consumer raises it
                q.put(e)
        th = threading.Thread(target=work, daemon=True)
        th.start()
        while (b := q.get()) is not end:
            if isinstance(b, BaseException):
                raise b
            yield b
        th.join()
    return epoch


def _run(cfg, epoch, setup, order_n, tag=""):
    """`epoch()` yields float batches on the GPU, or (batch, each frame's place in the epoch) from a tool with
    its own order. The first epoch is the answer (and the warm-up), then the timed ones."""
    keep = np.unique(np.linspace(0, order_n - 1, min(CHECK, order_n)).astype(int))
    got, pos, wanted = {}, 0, set(keep.tolist())
    places = set()
    t0, first = cfg["t0"], None                              # from the tool's start: opening files and building pipelines count
    for b in epoch():
        b, at = b if isinstance(b, tuple) else (b, range(pos, pos + len(b)))
        C.sync_cuda()
        first = first or (time.perf_counter() - t0) * 1e3
        assert b.is_cuda and b.dtype.is_floating_point and b.ndim == 4, (b.device, b.dtype, b.shape)
        for j, k in enumerate(at):
            places.add(k)
            if k in wanted:
                got[k] = (b[j] * 255).round().clamp(0, 255).byte().cpu().numpy()
        pos += len(b)
    if pos != order_n or len(places) != order_n:
        raise RuntimeError(f"{pos} frames in the epoch ({len(places)} different), {order_n} wanted")

    def once():
        n = 0
        for b in epoch():
            n += len(b[0] if isinstance(b, tuple) else b)
        assert n == order_n
    cfg["timing"] = True
    t = C.timeit(once, warmup=0, repeats=cfg["repeats"])
    d = C.CACHE / "answers" / "loader" / cfg["case"]
    d.mkdir(parents=True, exist_ok=True)
    cfg["timing"] = False
    path = d / f"{cfg['tool']}{'-' + tag if tag else ''}.npy"
    np.save(path, np.stack([got[k] for k in keep.tolist()]))
    return {"time": t, "first_batch_ms": round(first, 2), "answer": str(path), "setup": setup}


def _faster(cfg, epoch, setup, order_n):
    """A tool with no prefetch of its own, timed as it is and with a background thread; the faster one is its result."""
    r = {k: _run(cfg, e, f"{setup}, {k}", order_n, k.split()[-1]) for k, e in (("no thread", epoch), (f"a background thread {AHEAD} batches ahead", _ahead(epoch)))}
    best = min(r.values(), key=lambda x: x["time"]["median_ms"])
    return dict(best, first_batch_ms=r["no thread"]["first_batch_ms"], both_ms={k: x["time"]["median_ms"] for k, x in r.items()})


def tool_engine(cfg):
    ldr = _engine_loader(_open(cfg), cfg)

    def epoch():
        ldr.set_epoch(0)                                  # the same order again; the loader and its decoders are kept, as every tool's
        for b in ldr:
            yield b[cfg["camera"]][:, 0]
    return _run(cfg, epoch, f"Dataset.loader(prefetch={AHEAD}), kept between epochs", len(cfg["want"]))


def tool_dali(cfg, own_shuffle: bool = False):
    import torch
    from nvidia.dali import fn, pipeline_def, types
    from nvidia.dali.plugin.pytorch import DALIGenericIterator, LastBatchPolicy
    lst = C.CACHE / "tmp" / f"dali-loader-{cfg['case']}.txt"
    lst.parent.mkdir(parents=True, exist_ok=True)
    want = sorted(map(tuple, cfg["want"])) if own_shuffle else cfg["want"]
    runs = []                                  # maximal runs of consecutive frames, in the wanted order
    for f, i in want:
        if runs and runs[-1][0] == f and runs[-1][2] == i:
            runs[-1][2] = i + 1
        else:
            runs.append([f, i, i + 1])
    lst.write_text("".join(f"{f} {k} {a} {b}\n" for k, (f, a, b) in enumerate(runs)))
    place = {tuple(w): k for k, w in enumerate(cfg["want"])}

    @pipeline_def(batch_size=BATCH, num_threads=8, device_id=0, prefetch_queue_depth=AHEAD)
    def pipe():
        v, lab, num = fn.experimental.readers.video(file_list=str(lst), file_list_format="frames", file_list_include_end=False, sequence_length=1,
                                             random_shuffle=own_shuffle, initial_fill=1024, enable_frame_num=True, device="gpu",
                                             name="r", pad_last_batch=True)
        return fn.crop_mirror_normalize(v, dtype=types.FLOAT, output_layout="FCHW", mean=[0.0] * 3, std=[255.0] * 3), lab, num
    p = pipe()
    p.build()
    it, used = DALIGenericIterator([p], ["v", "lab", "num"], reader_name="r", last_batch_policy=LastBatchPolicy.PARTIAL, auto_reset=False), [False]

    def epoch():
        if used[0]:
            it.reset()
        used[0] = True
        for o in it:
            v = o[0]["v"][:, 0]
            if own_shuffle and not cfg.get("timing"):          # the places are for the check, not part of the job
                yield v, [place[runs[k][0], n] for k, n in zip(o[0]["lab"].flatten().tolist(), o[0]["num"].flatten().tolist())]
            else:
                yield v
    torch.cuda.synchronize()
    return _run(cfg, epoch, f"fn.experimental.readers.video(gpu), {len(runs)} runs of frames, random_shuffle={own_shuffle}, crop_mirror_normalize, prefetch {AHEAD}", len(cfg["want"]))


def _batches(want):
    return [want[i:i + BATCH] for i in range(0, len(want), BATCH)]


def tool_torchcodec_gpu(cfg):
    import torch
    from torchcodec.decoders import VideoDecoder, set_cuda_backend
    with set_cuda_backend("nvdec"):
        decs = {f: VideoDecoder(f, device="cuda", seek_mode="approximate") for f in {f for f, _ in cfg["want"]}}

    def epoch():
        for w in _batches(cfg["want"]):
            by, out = {}, None
            for p, (f, i) in enumerate(w):
                by.setdefault(f, []).append((i, p))
            for f, items in by.items():
                got = decs[f].get_frames_at([i for i, _ in items]).data
                if out is None:
                    out = torch.empty((len(w),) + tuple(got.shape[1:]), dtype=torch.uint8, device="cuda")
                out[torch.tensor([p for _, p in items], device="cuda")] = got
            yield out.float().div_(255)
    return _faster(cfg, epoch, "VideoDecoder(cuda, nvdec, approximate) a file, kept; get_frames_at a batch", len(cfg["want"]))


class _Frames:
    """A map-style torch dataset of whole batches; each worker process keeps its own CPU decoders."""

    def __init__(self, want):
        self.batches, self.decs = _batches(want), {}

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, k):
        import torch
        from torchcodec.decoders import VideoDecoder
        w, by, out = self.batches[k], {}, None
        for p, (f, i) in enumerate(w):
            by.setdefault(f, []).append((i, p))
        for f, items in by.items():
            d = self.decs.get(f) or self.decs.setdefault(f, VideoDecoder(f, seek_mode="approximate", num_ffmpeg_threads=1))
            got = d.get_frames_at([i for i, _ in items]).data
            if out is None:
                out = torch.empty((len(w),) + tuple(got.shape[1:]), dtype=torch.uint8)
            out[[p for _, p in items]] = got
        return out


def tool_torchcodec_cpu(cfg):
    import torch
    workers = min(8, (C.os.cpu_count() or 8) - 2)
    dl = torch.utils.data.DataLoader(_Frames(cfg["want"]), batch_size=None, num_workers=workers, pin_memory=True, persistent_workers=True,
                                     prefetch_factor=2, multiprocessing_context="spawn")

    def epoch():
        for b in dl:
            yield b.cuda(non_blocking=True).float().div_(255)
    return _run(cfg, epoch, f"torch DataLoader, {workers} worker processes, torchcodec on the CPU, pinned memory", len(cfg["want"]))


def tool_pynvvideocodec(cfg, simple: bool = False):
    dec = C.PyNvSimple() if simple else C.PyNvFrames()

    def epoch():
        for w in _batches(cfg["want"]):
            yield dec.get([tuple(x) for x in w]).float().div_(255)
    return _faster(cfg, epoch, ("SimpleDecoder a file, kept" if simple else "MultiVideoDecoder kept, a decode thread a file (8 at once)")
                , len(cfg["want"]))


TOOLS = {"engine": tool_engine, "dali": tool_dali, "dali_own_shuffle": lambda cfg: tool_dali(cfg, True), "torchcodec_gpu": tool_torchcodec_gpu, "torchcodec_cpu": tool_torchcodec_cpu,
         "pynvvideocodec": tool_pynvvideocodec, "pynv_simple": lambda cfg: tool_pynvvideocodec(cfg, True), "_order": lambda cfg: {"want": _order(cfg)}}
DEFAULT = [t for t in TOOLS if not t.startswith("_")]


def main():
    a = C.parse_args()
    tools = a.tools.split(",") if a.tools else list(DEFAULT)
    if "engine" not in tools:
        tools.insert(0, "engine")
    payload = C.start_payload("loader", a.quick, a.require_quiet)
    payload["cases"], rows = [], []
    for name, ds in (("libero", C.LIBERO), ("so100", C.SO100)):
        root = C.dataset_root(ds)
        _, cam, eps = D._episodes(root)
        n = (3 if name == "libero" else 1) if a.quick else (60 if name == "libero" else 10)
        episodes = [e["episode_index"] for e in eps[::max(len(eps) // n, 1)][:n]]
        for order in ("scan", "shuffled"):
            cfg = {"case": f"{name}_{order}", "root": str(root), "camera": cam, "episodes": episodes, "order": order,
                   "repeats": 2 if a.quick else a.repeats}
            o = C.run_worker(Path(__file__), "_order", cfg)
            if "error" in o:
                raise SystemExit(f"loader {cfg['case']}: no order from the engine: {o['error']}")
            cfg["want"] = o["want"]
            res = {t: C.run_worker(Path(__file__), t, dict(cfg, tool=t)) for t in tools if t != "dali_own_shuffle" or order == "shuffled"}
            total = len(cfg["want"])
            for t, r in res.items():
                if "error" in r:
                    r["check"] = {"equal": False, "why": "error: " + r["error"][:300]}
                elif t == "engine":
                    r["check"] = {"equal": True, "why": "reference"}
                elif "error" in res["engine"]:
                    r["check"] = {"equal": False, "why": "no reference answer"}
                else:
                    r["check"] = D.compare(res["engine"]["answer"], r["answer"])
                ok = r["check"]["equal"]
                rows.append([cfg["case"], f"{total} frames / {len({f for f, _ in cfg['want']})} files", t, C.fmt_time(r["time"]) if ok else "-",
                             f"{total / r['time']['median_ms'] * 1e3:,.0f}" if ok else "-", r.get("first_batch_ms", "-"),
                             r["check"].get("max_mad", "-") if ok else r["check"]["why"][:160]])
                print("[loader]", *rows[-1], flush=True)
            payload["cases"].append({"case": cfg["case"], "dataset": ds, "episodes": episodes, "frames": total, "results": res})
    payload["state_after"] = C.machine_state()
    C.write_report("loader", payload, rows, ["case", "work", "tool", "epoch ms median (min-max)", "frames/s", "first batch ms",
                                             "max MAD / why not counted"],
                   ["float32 [0,1] (B,3,H,W) on the GPU, batches of 32, one frame a sample, no resize; the consumer does no work",
                    "shuffled: the engine's own order, replayed by every tool except dali_own_shuffle, whose shuffle only mixes frames within a 1024-frame buffer"], a.quick)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        C.worker_main({k: (lambda cfg, f=f: f(dict(cfg, t0=time.perf_counter()))) for k, f in TOOLS.items()})
    else:
        main()
