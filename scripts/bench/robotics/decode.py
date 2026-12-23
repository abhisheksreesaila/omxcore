"""F-232 area 1: decode AV1 frames of LeRobot datasets: the engine's native NVDEC decoder vs DALI, torchcodec and PyAV.

    pixi run -e robotics python scripts/bench/robotics/decode.py [--quick] [--tools engine_device,dali,...]

Workloads (each a list of (episode, seconds-from-episode-start) rows, the same rows for every tool):
  sparse_libero   1 frame every 0.5 s over many LIBERO episodes (256x256, 10 fps, spread over many files)
  sparse_so100    1 frame every 0.5 s over SO-100 pick-place episodes (640x480, 30 fps)
  dense_so100     runs of consecutive frames (3 s at 30 fps) from SO-100 episodes
  dense_libero    runs of consecutive frames (6 s at 10 fps) from LIBERO episodes
  manyfiles       one LIBERO episode from each of many different MP4 files, 4 frames each

Times are taken mid-frame (k * 0.5 s + half a frame), so "the frame played at t" is the same frame for every tool and
no rounding rule decides it (F-227 documents the one boundary where the tools' rules differ). Every tool gets the same
work in its own natural input (episode + seconds for the engine; file + seconds for torchcodec / PyAV; file + frame
index for DALI) and must return the frames of all rows, in row order, as one uint8 batch. GPU tools end with the frames
in GPU memory (timed to a device synchronise); PyAV and `engine_host` end with them in host memory.

Tools (each in its own process):
  engine_device   omxcore.robot.native.Dataset.frames_device: one decoder per file kept for the dataset's life, frames on the GPU
  engine_host     the same with the copy to host memory (Dataset.frames_at)
  dali            nvidia.dali.fn.experimental.readers.video (NVDEC, GPU), a file_list with one one-frame range a row, one
                  batch = all rows in order; output NHWC (left as DALI gives it)
  dali_decoders   nvidia.dali.fn.decoders.video ("mixed") over the encoded files in host memory, `frames=` each file's
                  indices (not in the default set: it decodes from the file's start on every call, see DEFAULT_TOOLS)
  torchcodec      torchcodec VideoDecoder(device="cuda", seek_mode="exact"), NVDEC backend, one decoder per file kept,
                  get_frames_played_at per file, reassembled in row order (tests/reference/robot_ref/decode.py's path)
  torchcodec_approx  the same with seek_mode="approximate" (no full scan on open; same frames for these constant-rate files)
  pynvvideocodec  PyNvVideoCodec 3 MultiVideoDecoder, one decode thread a file (8 files at once), kept between calls
  pyav            PyAV 15 (FFmpeg + libdav1d, CPU), one container per file kept, seek to the keyframe before a row
                  only when it is behind or far ahead, files decoded in parallel threads, rgb24
Frames are compared with engine_device's: mean absolute difference per frame <= 3 (of 255); a tool with any frame past
that gets no time. `first_call_ms` (decoders opened, files indexed) is reported beside the warm median.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402

MAD_LIMIT = 3.0
CHECK_MAX_FRAMES = 400            # frames compared a case (evenly spaced) in a full run; every frame in --quick


# --- the workloads ------------------------------------------------------------------------------------------------

def _episodes(root: Path):
    import pyarrow.parquet as pq
    import json
    info = json.loads((root / "meta/info.json").read_text())
    cam = [k for k, v in info["features"].items() if v.get("dtype") == "video"][0]
    ep = pq.read_table(sorted((root / "meta/episodes").rglob("*.parquet")),
                       columns=["episode_index", "length", f"videos/{cam}/chunk_index", f"videos/{cam}/file_index",
                                f"videos/{cam}/from_timestamp", f"videos/{cam}/to_timestamp"]).sort_by("episode_index")
    rows = ep.to_pylist()
    for r in rows:
        r["file"] = str(root / info["video_path"].format(video_key=cam, chunk_index=r[f"videos/{cam}/chunk_index"],
                                                          file_index=r[f"videos/{cam}/file_index"]))
        r["from"], r["to"] = r[f"videos/{cam}/from_timestamp"], r[f"videos/{cam}/to_timestamp"]
    return info, cam, rows


def workloads(quick: bool) -> list:
    out = []
    for name, ds in (("libero", C.LIBERO), ("so100", C.SO100)):
        root = C.dataset_root(ds)
        info, cam, eps = _episodes(root)
        fps = float(info["fps"])
        half = 0.5 / fps

        def rows_of(e, times):
            return [[e["episode_index"], float(t)] for t in times]

        def sparse(e):
            n = e["length"] / fps - 1.0 / fps
            return rows_of(e, [k * 0.5 + half for k in range(int(n / 0.5) + 1) if k * 0.5 + half < n])

        def dense(e, frames):
            mid = max(e["length"] // 2 - frames // 2, 0)
            return rows_of(e, [(mid + j) / fps + half for j in range(min(frames, e["length"] - mid - 1))])

        n_sparse = (6 if quick else 200) if name == "libero" else (3 if quick else 50)
        step = max(len(eps) // n_sparse, 1)
        pick = eps[::step][:n_sparse]
        out.append({"case": f"sparse_{name}", "dataset": ds, "root": str(root), "camera": cam, "fps": fps,
                    "rows": [r for e in pick for r in sparse(e)]})
        n_dense, run = (2 if quick else 10), (90 if name == "so100" else 60)
        whole = [e for e in eps if e["length"] - 1 >= run]        # runs of one length: DALI then reads each as one sequence
        pick = whole[::max(len(whole) // n_dense, 1)][:n_dense]
        out.append({"case": f"dense_{name}", "dataset": ds, "root": str(root), "camera": cam, "fps": fps,
                    "rows": [r for e in pick for r in dense(e, run)]})
        if name == "libero":
            first_of_file = {}
            for e in eps:
                first_of_file.setdefault(e["file"], e)
            files = list(first_of_file.values())[:(4 if quick else 74)]
            out.append({"case": "manyfiles_libero", "dataset": ds, "root": str(root), "camera": cam, "fps": fps,
                        "rows": [r for e in files for r in sparse(e)[:4]]})
    # every case: the per-row file and the time in the file (the competitors' inputs)
    for w in out:
        _, _, eps = _episodes(Path(w["root"]))
        by = {e["episode_index"]: e for e in eps}
        w["file_rows"] = [[by[e]["file"], by[e]["from"] + t] for e, t in w["rows"]]
        w["files"] = len({f for f, _ in w["file_rows"]})
    return out


def _by_file(file_rows):
    """{file: [(row position, time in file), ...]} in first-seen order."""
    g = {}
    for i, (f, ts) in enumerate(file_rows):
        g.setdefault(f, []).append((i, ts))
    return g


def _check_positions(n: int, quick: bool) -> np.ndarray:
    return np.arange(n) if quick or n <= CHECK_MAX_FRAMES else np.unique(np.linspace(0, n - 1, CHECK_MAX_FRAMES).astype(int))


def _save_answer(cfg, tool, frames_nchw_host: np.ndarray) -> str:
    d = C.CACHE / "answers" / "decode" / cfg["case"]
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{tool}.npy"
    np.save(p, frames_nchw_host[_check_positions(len(cfg["rows"]), cfg["quick"])])
    return str(p)


# --- tools ----------------------------------------------------------------------------------------------------------

def tool_engine(cfg, device: bool):
    native = C.import_native()
    try:
        import torch  # noqa: F401  (DeviceFrames.release waits on torch's streams when torch is up; here nothing is queued)
    except ModuleNotFoundError:
        pass                         # a Mac without torch
    rows = [(int(e), float(t)) for e, t in cfg["rows"]]
    import time
    t0 = time.perf_counter()
    ds = native.Dataset(cfg["root"])
    cam = cfg["camera"]

    def run():
        if device:
            f = ds.frames_device(rows, cam)
            f.release()                      # frames complete when the call returns (documented); release frees them
        else:
            ds.frames_at(rows, cam)
    if device:
        f = ds.frames_device(rows, cam)
        ans = f.numpy()
        f.release()
    else:
        ans = ds.frames_at(rows, cam)
    first = (time.perf_counter() - t0) * 1e3
    t = C.timeit(run, warmup=1, repeats=cfg["repeats"], sync=None)
    return {"first_call_ms": round(first, 2), "time": t, "answer": _save_answer(cfg, cfg["tool"], ans),
            "shape": list(ans.shape), "setup": f"Dataset opened once ({'frames_device' if device else 'frames_at -> host'}), decoders kept"}


def tool_torchcodec(cfg, seek_mode: str):
    import time
    import torch
    from torchcodec.decoders import VideoDecoder, set_cuda_backend
    groups = _by_file(cfg["file_rows"])
    n = len(cfg["rows"])
    t0 = time.perf_counter()
    with set_cuda_backend("nvdec"):
        decs = {f: VideoDecoder(f, device="cuda", seek_mode=seek_mode) for f in groups}

    def run():
        out = None
        for f, items in groups.items():
            got = decs[f].get_frames_played_at([ts for _, ts in items]).data
            if out is None:
                out = torch.empty((n,) + tuple(got.shape[1:]), dtype=torch.uint8, device=got.device)
            out[torch.tensor([i for i, _ in items], device=got.device)] = got
        return out
    ans = run()
    torch.cuda.synchronize()
    first = (time.perf_counter() - t0) * 1e3
    host = ans.cpu().numpy()
    t = C.timeit(run, warmup=1, repeats=cfg["repeats"])
    return {"first_call_ms": round(first, 2), "time": t, "answer": _save_answer(cfg, cfg["tool"], host),
            "shape": list(host.shape),
            "setup": f"VideoDecoder(device='cuda', seek_mode='{seek_mode}'), NVDEC backend, one decoder a file kept, "
                     "get_frames_played_at per file, one (N,3,H,W) tensor in row order"}


def tool_dali(cfg):
    import time
    import torch
    from nvidia.dali import fn, pipeline_def, types
    groups = _by_file(cfg["file_rows"])
    fps = cfg["fps"]
    files = list(groups)
    n = len(cfg["rows"])
    t0 = time.perf_counter()
    blobs = [np.fromfile(f, np.uint8) for f in files]                      # the encoded files, held in host memory
    idx = [np.array([int(np.floor(ts * fps + 1e-6)) for _, ts in groups[f]], np.int32) for f in files]
    pos = torch.tensor([i for f in files for i, _ in groups[f]], device="cuda")

    @pipeline_def(batch_size=len(files), num_threads=8, device_id=0, prefetch_queue_depth=1)
    def pipe():
        enc = fn.external_source(name="enc", dtype=types.UINT8)
        fr = fn.external_source(name="frames", dtype=types.INT32)
        return fn.decoders.video(enc, device="mixed", frames=fr)
    p = pipe()
    p.build()

    def run():
        p.feed_input("enc", blobs)
        p.feed_input("frames", idx)
        (o,) = p.run()
        parts = [torch.from_dlpack(o[i]) for i in range(len(files))]       # (F, H, W, C) uint8 each, on the GPU
        out = torch.empty((n,) + tuple(parts[0].shape[1:]), dtype=torch.uint8, device="cuda")
        out[pos] = torch.cat(parts)
        return out
    ans = run()
    torch.cuda.synchronize()
    first = (time.perf_counter() - t0) * 1e3
    host = ans.permute(0, 3, 1, 2).cpu().numpy()                            # NCHW only for the check, outside the timing
    t = C.timeit(run, warmup=1, repeats=cfg["repeats"])
    return {"first_call_ms": round(first, 2), "time": t, "answer": _save_answer(cfg, "dali", host),
            "shape": list(host.shape),
            "setup": "fn.decoders.video(device='mixed', frames=indices) over the encoded files in host memory, a sample a "
                     "file, num_threads=8, prefetch_queue_depth=1 (no work ahead of a timed run); output NHWC, gathered "
                     "into row order on the GPU; frame index = floor(time * fps)"}


def tool_dali_reader(cfg):
    """DALI's file reader, its fast path for positions in files: fn.experimental.readers.video(device="gpu") over a
    file_list with one line a row (`path label start end`, frame numbers, one-frame range), sequence_length=1, one batch
    = every row in order (random_shuffle off), so each run returns the workload's frames once."""
    import time
    import torch
    from nvidia.dali import fn, pipeline_def
    fps = cfg["fps"]
    n = len(cfg["rows"])
    lst = C.CACHE / "tmp" / f"dali-{cfg['case']}.txt"
    lst.parent.mkdir(parents=True, exist_ok=True)
    idx = [(f, int(np.floor(ts * fps + 1e-6))) for f, ts in cfg["file_rows"]]
    runs = []                                 # maximal runs of consecutive frames of one file, in row order
    for f, i in idx:
        if runs and runs[-1][0] == f and runs[-1][2] == i:
            runs[-1][2] = i + 1
        else:
            runs.append([f, i, i + 1])
    seq = runs[0][2] - runs[0][1]
    if not all(r[2] - r[1] == seq for r in runs):      # runs of unequal length: one one-frame line a row
        runs, seq = [[f, i, i + 1] for f, i in idx], 1
    batch = len(runs)
    lst.write_text("\n".join(f"{f} 0 {a} {b}" for f, a, b in runs) + "\n")
    t0 = time.perf_counter()

    @pipeline_def(batch_size=batch, num_threads=8, device_id=0, prefetch_queue_depth=1)
    def pipe():
        video, _labels = fn.experimental.readers.video(file_list=str(lst), file_list_format="frames", file_list_include_end=False, sequence_length=seq,
                                             random_shuffle=False, device="gpu", name="r", pad_last_batch=True)
        return video
    p = pipe()
    p.build()

    def run():
        o = p.run()[0].as_tensor()                                         # (runs, seq, H, W, C) on the GPU
        t = torch.from_dlpack(o)
        return t.reshape((n,) + tuple(t.shape[2:]))
    ans = run()
    torch.cuda.synchronize()
    first = (time.perf_counter() - t0) * 1e3
    host = ans.permute(0, 3, 1, 2).cpu().numpy()
    t = C.timeit(run, warmup=1, repeats=cfg["repeats"])
    return {"first_call_ms": round(first, 2), "time": t, "answer": _save_answer(cfg, cfg["tool"], host),
            "shape": list(host.shape),
            "setup": f"fn.experimental.readers.video(device='gpu', file_list of {batch} frame ranges ({seq} frames each: a "
                     "run of consecutive rows is one sequence, else one line a row), "
                     "file_list_format=frames, end excluded, random_shuffle off), batch = all ranges, num_threads=8, "
                     "prefetch_queue_depth=1; output NHWC; frame index = floor(time * fps)"}


def tool_pynvvideocodec(cfg, simple: bool = False):
    import time
    import PyNvVideoCodec as nvc
    want = [(f, int(np.floor(ts * cfg["fps"] + 1e-6))) for f, ts in cfg["file_rows"]]
    t0 = time.perf_counter()
    dec = C.PyNvSimple() if simple else C.PyNvFrames()
    ans = dec.get(want)
    C.sync_cuda()
    first = (time.perf_counter() - t0) * 1e3
    host = ans.cpu().numpy()
    t = C.timeit(lambda: dec.get(want), warmup=1, repeats=cfg["repeats"])
    return {"first_call_ms": round(first, 2), "time": t, "answer": _save_answer(cfg, cfg["tool"], host), "shape": list(host.shape),
            "setup": f"PyNvVideoCodec {getattr(nvc, '__version__', '?')} " + ("SimpleDecoder a file, kept, " if simple else
                     "MultiVideoDecoder kept, a decode thread a file (8 at once), ") + "output RGBP, "
                     "gathered into row order on the GPU; frame index = floor(time * fps)"}


def tool_pyav(cfg):
    import time
    from concurrent.futures import ThreadPoolExecutor
    import av
    groups = _by_file(cfg["file_rows"])
    n = len(cfg["rows"])
    workers = min(len(groups), 12)
    threads_each = max(1, (C.os.cpu_count() or 8) // workers)
    t0 = time.perf_counter()
    conts = {}
    for f in groups:
        c = av.open(f)
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        s.codec_context.thread_count = threads_each
        conts[f] = c
    out = [None] * n

    def decode_file(f):
        c = conts[f]
        s = c.streams.video[0]
        tb = float(s.time_base)
        items = sorted(groups[f], key=lambda x: x[1])
        it, last, pending = None, None, None

        def seek(ts):
            c.seek(int(ts / tb), stream=s, backward=True, any_frame=False)
            return c.decode(s), None, None
        for i, ts in items:
            if it is None or (last is not None and last.time > ts) or (last is not None and ts - last.time > 2.0):
                it, last, pending = seek(ts)
            while True:
                if pending is not None and pending.time <= ts + 1e-9:
                    last, pending = pending, None
                    continue
                if pending is not None:
                    break
                fr = next(it, None)
                if fr is None:
                    break
                if fr.time <= ts + 1e-9:
                    last = fr
                else:
                    pending = fr
            out[i] = last.to_ndarray(format="rgb24").transpose(2, 0, 1)

    def run():
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(decode_file, groups))
        return np.stack(out)
    ans = run()
    first = (time.perf_counter() - t0) * 1e3
    t = C.timeit(run, warmup=1, repeats=cfg["repeats"], sync=None)
    return {"first_call_ms": round(first, 2), "time": t, "answer": _save_answer(cfg, cfg["tool"], ans), "shape": list(ans.shape),
            "setup": f"PyAV {av.__version__} libdav1d, containers kept open, {workers} files in parallel threads x "
                     f"{threads_each} decoder threads, seek to the keyframe only when behind or > 2 s ahead, rgb24 on the host"}


TOOLS = {
    "engine_device": lambda c: tool_engine(c, True),
    "engine_host": lambda c: tool_engine(c, False),
    "dali": tool_dali_reader,
    "dali_decoders": tool_dali,
    "torchcodec": lambda c: tool_torchcodec(c, "exact"),
    "torchcodec_approx": lambda c: tool_torchcodec(c, "approximate"),
    "pynvvideocodec": tool_pynvvideocodec,
    "pynv_simple": lambda c: tool_pynvvideocodec(c, True),
    "pyav": tool_pyav,
}
REFERENCE = "engine_device"
# dali_decoders (in-memory fn.decoders.video) decodes each file from its start on every call here (2.7 s for 90 frames
# deep in a 200 MB SO-100 file, measured 2026-11-14): it is kept as a tool (--tools dali_decoders) but left out of the
# default set; DALI's fast path for positions in files is its reader (`dali`)
DEFAULT_TOOLS = ["engine_device", "engine_host", "pyav"] if sys.platform == "darwin" else ["engine_device", "engine_host", "dali", "torchcodec", "torchcodec_approx", "pynvvideocodec", "pynv_simple", "pyav"]


def compare(ref_path: str, got_path: str) -> dict:
    a, b = np.load(ref_path), np.load(got_path)
    if a.shape != b.shape:
        return {"equal": False, "why": f"shape {b.shape} vs {a.shape}"}
    mad = np.abs(a.astype(np.int16) - b.astype(np.int16)).reshape(len(a), -1).mean(1)
    bad = int((mad > MAD_LIMIT).sum())
    return {"equal": bad == 0, "frames_checked": len(a), "max_mad": round(float(mad.max()), 3),
            "mean_mad": round(float(mad.mean()), 3), "frames_over": bad,
            "why": "" if bad == 0 else f"{bad} of {len(a)} frames past {MAD_LIMIT}/255 (max {mad.max():.2f})"}


def ceilings(cases: list, quick: bool) -> dict:
    """The raw decoder rate for each dataset's video (ceiling.py), or why there is none."""
    import ceiling
    out = {}
    for w in cases:
        if w["dataset"] in out:
            continue
        try:
            if not ceiling.TOOL.exists():
                raise RuntimeError("build/nvdec_ceiling is not built (scripts/mojo_build.sh mojo/tools/nvdec_ceiling.mojo build/nvdec_ceiling)")
            out[w["dataset"]] = ceiling.ceiling(w["file_rows"][0][0], 1.0 if quick else 4.0)
        except Exception as e:
            out[w["dataset"]] = {"error": str(e)[:300]}
        print(f"[decode] ceiling {w['dataset']}: {out[w['dataset']]}", flush=True)
    return out


def main():
    a = C.parse_args()
    tools = [t for t in (a.tools.split(",") if a.tools else DEFAULT_TOOLS)]
    if REFERENCE not in tools:
        tools.insert(0, REFERENCE)
    payload = C.start_payload("decode", a.quick, a.require_quiet)
    cases = workloads(a.quick)
    payload["cases"], rows, notes = [], [], []
    payload["ceiling"] = {} if sys.platform == "darwin" else ceilings(cases, a.quick)      # NVDEC's
    for w in cases:
        cfg = dict(w, quick=a.quick, repeats=a.repeats)
        res = {}
        for t in tools:
            res[t] = C.run_worker(Path(__file__), t, dict(cfg, tool=t))
            print(f"[decode] {w['case']} {t}: {res[t].get('time', {}).get('median_ms', res[t].get('error', '')[:200])}",
                  flush=True)
        ref = res[REFERENCE]
        for t in tools:
            r = res[t]
            if "error" in r:
                r["check"] = {"equal": False, "why": "error: " + r["error"][:300]}
            elif t == REFERENCE:
                r["check"] = {"equal": True, "why": "reference"}
            elif "error" in ref:
                r["check"] = {"equal": False, "why": "no reference answer"}
            else:
                r["check"] = compare(ref["answer"], r["answer"])
        n = len(w["rows"])
        top = payload["ceiling"].get(w["dataset"], {}).get("frames_s")
        for t in tools:
            r = res[t]
            ok = r["check"]["equal"]
            ms = r["time"]["median_ms"] if ok else None
            rows.append([w["case"], f"{n} frames / {w['files']} files", t, C.fmt_time(r["time"]) if ok else "-",
                         f"{n / ms * 1e3:,.0f}" if ms else "-", f"{n / ms * 1e5 / top:.0f}%" if ms and top else "-", r.get("first_call_ms", "-"),
                         r["check"].get("max_mad", "-") if ok else r["check"]["why"][:120]])
        payload["cases"].append({"case": w["case"], "dataset": w["dataset"], "camera": w["camera"], "frames": n,
                                 "files": w["files"], "results": {t: {k: v for k, v in r.items()} for t, r in res.items()}})
    payload["state_after"] = C.machine_state()
    for ds, c in payload["ceiling"].items():
        notes.append(f"the decoder's ceiling for {ds}: " + (c["error"] if "error" in c else
                     f"{c['frames_s']:,} pictures/s with {c['sessions']} sessions at once ({c['one_session']:,} with one)" +
                     (f"; session counts that failed: {', '.join(map(str, c['failed']))}" if c["failed"] else "")))
    notes.append("the ceiling is raw NVDEC on one of the case's files, no conversion or copy (ceiling.py); a sparse case must decode more "
                 "pictures than it returns, so its share understates how busy the decoder is; pyav runs on the CPU, its share only compares")
    notes += ["frames/s = frames / warm median; first_call = opening decoders (and DALI reading the files into memory) "
              "plus the first decode", f"check: per-frame mean absolute difference vs engine_device <= {MAD_LIMIT}/255 "
              f"(every frame in --quick, {CHECK_MAX_FRAMES} evenly spaced in a full run)",
              "DALI's AV1 support, checked on the 3090 (Ampere) before this run: fn.decoders.video ('mixed') and fn.experimental.readers.video decode AV1 "
              "on the 3090; the legacy fn.readers.video refuses it ('Unhandled codec 222')"]
    if sys.platform == "darwin":
        notes[:] = [n for n in notes if "ceiling" not in n and "DALI's" not in n] + [
            "the engine decodes through plugins/videotoolbox (the Mac's media engine). Its pictures arrive in host memory: engine_device "
            "copies them to Metal and converts there, frames left on the GPU; engine_host converts them on the CPU, in the threads that decode",
            "pyav is FFmpeg on the CPU: PyAV could not drive Apple's AV1 decoder, so no rival here uses the media engine",
            "a process's first call includes about 37 ms in which macOS starts its video decoder (once per process); on small files that leaves the engine's first call behind PyAV's, every later call is ahead"]
    C.write_report("decode", payload, rows, ["case", "work", "tool", "warm ms median (min-max)", "frames/s",
                                              "of the decoder's ceiling", "first call ms", "max MAD / why not counted"], notes, a.quick)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        C.worker_main(TOOLS)
    else:
        main()
