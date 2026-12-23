"""F-232 head-to-head harness: shared setup, timing, answer checks and report writing.

Every area script (decode.py, search.py, sql.py, fused.py) runs each tool in its own subprocess (`--worker`), so each
tool has the GPU and its own memory to itself, then compares the answers in the parent before any time is reported:
a tool whose answer differs gets no time in the table, only the reason.

Rules (docs/lessons.md): benchmarks for publication only on a quiet machine (`machine_state()` is recorded before and
after every area, and `--require-quiet` refuses to time otherwise); scratch and generated data under ~/.cache, never in
the repo or /tmp; each tool's own recommended fast path, warm-up runs before the timed ones, medians with the spread.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "bench" / "robotics"
CACHE = Path(os.environ.get("F232_CACHE", Path.home() / ".cache" / "f232-bench"))
HF = Path.home() / ".cache" / "huggingface" / "hub"
MAIN_CHECKOUT = Path.home() / "Projects" / "mxframe"


def dataset_root(name: str) -> Path:
    """A LeRobot dataset's snapshot folder in the Hugging Face cache (name like 'lerobot/libero')."""
    d = HF / ("datasets--" + name.replace("/", "--")) / "snapshots"
    snaps = sorted(d.iterdir()) if d.is_dir() else []
    if not snaps:
        raise FileNotFoundError(f"{name} is not in {HF}: download it with huggingface_hub.snapshot_download first")
    return snaps[0]


LIBERO = "lerobot/libero"
SO100 = "lerobot/svla_so100_pickplace"


def index_parquet() -> Path:
    """The 29,124-moment pool (build/robotics/index.parquet, 768-d EmbeddingGemma vectors); a worktree falls back to the
    main checkout's build/ (build/ is not committed)."""
    for p in (ROOT / "build/robotics/index.parquet", MAIN_CHECKOUT / "build/robotics/index.parquet"):
        if p.exists():
            return p
    raise FileNotFoundError("build/robotics/index.parquet: build the pool with `python -m omxcore.robot embed` first")


def engine_lib() -> Path:
    name = "libomxcore_robot.dylib" if sys.platform == "darwin" else "libomxcore_robot.so"
    p = Path(os.environ.get("OMXCORE_ROBOT_LIB", ROOT / "build" / name))
    if not p.exists():
        raise FileNotFoundError(f"{p}: run `pixi run bash scripts/build_robot_capi.sh` first")
    return p


def import_native():
    """omxcore.robot._lib (the ctypes layer) from this checkout's python/ folder, so the robotics env needs no install
    (F-243: `omxcore.robot.native` is a deprecated alias of `_lib`)."""
    os.environ.setdefault("OMXCORE_ROBOT_LIB", str(engine_lib()))
    if str(ROOT / "python") not in sys.path:
        sys.path.insert(0, str(ROOT / "python"))
    from omxcore.robot import _lib
    if ROOT not in Path(_lib.__file__).resolve().parents:
        raise ImportError(f"omxcore.robot comes from {_lib.__file__}, not from this checkout ({ROOT})")
    return _lib


# --- the machine --------------------------------------------------------------------------------------------------

def _run(cmd, timeout=20) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception as e:                       # a missing tool is recorded, not fatal
        return f"<{type(e).__name__}: {e}>"


def gpu_index() -> int:
    """The physical GPU the harness uses: $F232_GPU, else 0. Workers see it as cuda:0 (CUDA_VISIBLE_DEVICES)."""
    return int(os.environ.get("F232_GPU", "0"))


def machine_state() -> dict:
    """Load right now: GPU utilisation and memory, compute processes on the GPU we use, CPU load average, top CPU users."""
    g = gpu_index()
    if sys.platform == "darwin":                 # no tool reads the GPU's load there without root: the load average has to do
        return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": 0, "gpu_util_mem_temp_sm_power": "load not readable on a Mac",
                "gpu_compute_processes": [], "loadavg": [round(x, 2) for x in os.getloadavg()], "top_cpu": []}
    smi = _run(["nvidia-smi", f"--id={g}", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,"
                "clocks.sm,power.draw", "--format=csv,noheader,nounits"])
    procs = _run(["nvidia-smi", f"--id={g}", "--query-compute-apps=pid,process_name,used_memory",
                  "--format=csv,noheader"])
    top = _run(["ps", "-eo", "pcpu,comm", "--sort=-pcpu", "--no-headers"]).splitlines()[:8]
    load = os.getloadavg()
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": g, "gpu_util_mem_temp_sm_power": smi,
            "gpu_compute_processes": [_short(p) for p in procs.splitlines() if p.strip()],
            "loadavg": [round(x, 2) for x in load], "top_cpu": [t.strip() for t in top]}


def _mib(proc_line: str) -> int:
    """The MiB a `pid, name, N MiB` line uses; desktop clients (a browser's GPU process, ~6 MiB) do not count as load."""
    try:
        return int(proc_line.rsplit(",", 1)[1].split()[0])
    except Exception:
        return 1 << 30


def is_quiet(state: dict, max_load: float = 2.0, max_util: int = 5) -> tuple[bool, str]:
    why = []
    try:                                         # on a Mac the GPU's load is not readable: the load average decides
        util = 0 if sys.platform == "darwin" else int(state["gpu_util_mem_temp_sm_power"].split(",")[0])
        if util > max_util:
            why.append(f"GPU {state['gpu']} at {util}% utilisation")
    except Exception:
        why.append("nvidia-smi unreadable")
    others = [p for p in state["gpu_compute_processes"] if str(os.getpid()) not in p and _mib(p) >= 100]
    if others:
        why.append(f"{len(others)} other compute process(es) on GPU {state['gpu']}: {others[:3]}")
    if state["loadavg"][0] > max_load:
        why.append(f"load average {state['loadavg'][0]} > {max_load}")
    return (not why), "; ".join(why) or "quiet"


def wait_quiet(limit_s: int = 900, step_s: int = 15, state=machine_state, sleep=time.sleep) -> tuple[bool, str]:
    """Waits until the machine is quiet with a little to spare (load 1.7; an area checks for 2.0 when it starts), at most `limit_s`: the
    load average still holds the area before for a minute or two after it ends."""
    waited = 0
    while True:
        ok, why = is_quiet(state(), max_load=1.7)
        if ok or waited >= limit_s:
            return ok, f"{why} after {waited} s"
        sleep(step_s)
        waited += step_s


def _short(proc_line: str) -> str:
    """`pid, /path/to/exe --many --flags, N MiB` -> `pid, exe, N MiB`."""
    parts = [x.strip() for x in proc_line.split(",")]
    if len(parts) < 3:
        return proc_line.strip()
    return f"{parts[0]}, {Path(parts[1].split()[0]).name}, {parts[-1]}"


def hardware() -> dict:
    g = gpu_index()
    mac = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) if sys.platform == "darwin" else ""
    return {"cpu": mac or _run(["sh", "-c", "lscpu | grep 'Model name' | sed 's/.*: *//'"]), "cores": os.cpu_count(),
            "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
            "gpu": f"{mac} GPU, memory shared with the CPU" if mac else _run(["nvidia-smi", f"--id={g}", "--query-gpu=name,memory.total,driver_version,pcie.link.gen.max,"
                         "pcie.link.width.max", "--format=csv,noheader"]),
            "kernel": platform.release(), "python": platform.python_version()}


def versions(mods=("numpy", "pyarrow", "torch", "torchcodec", "av", "PyNvVideoCodec", "nvidia.dali", "faiss", "lancedb", "duckdb", "polars",
                   "lerobot")) -> dict:
    out = {}
    for m in mods:
        try:
            mod = __import__(m, fromlist=["__version__"])
            out[m] = getattr(mod, "__version__", "?")
        except Exception as e:
            out[m] = f"not importable: {type(e).__name__}"
    try:
        import torch
        out["torch.cuda"] = torch.version.cuda
    except Exception:
        pass
    return out


def engine_version() -> dict:
    import hashlib
    lib = engine_lib()
    sha = _run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"])
    dirty = _run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "mojo", "python", "include"])
    return {"commit": sha, "engine_sources_dirty": bool(dirty), "lib": str(lib),
            "lib_sha1": hashlib.sha1(lib.read_bytes()).hexdigest()[:12]}


# --- timing -------------------------------------------------------------------------------------------------------

def sync_cuda():
    t = sys.modules.get("torch")
    if t is not None and t.cuda.is_available() and t.cuda.is_initialized():
        t.cuda.synchronize()


def timeit(fn, warmup: int = 2, repeats: int = 7, sync=sync_cuda) -> dict:
    """Wall-clock of fn() after `warmup` untimed calls: median, min, max, IQR (ms) over `repeats` runs. `sync` is called
    after each run, inside the timed region, so queued GPU work counts."""
    for _ in range(warmup):
        fn()
        if sync:
            sync()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return summarize(ts)


def summarize(ts) -> dict:
    ts = sorted(float(x) for x in ts)
    q = statistics.quantiles(ts, n=4) if len(ts) >= 4 else [ts[0], statistics.median(ts), ts[-1]]
    return {"median_ms": round(statistics.median(ts), 4), "min_ms": round(ts[0], 4), "max_ms": round(ts[-1], 4),
            "iqr_ms": round(q[2] - q[0], 4), "runs": len(ts), "all_ms": [round(x, 4) for x in ts]}


# --- workers ------------------------------------------------------------------------------------------------------

def run_worker(script: Path, tool: str, cfg: dict, timeout: int = 3600) -> dict:
    """Run `script --worker tool` in its own process (own GPU memory), the config as JSON on stdin; the worker prints one
    JSON object on its last stdout line. A crash or a missing package comes back as {"error": ...}."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index())
    env.setdefault("OMXCORE_ROBOT_LIB", str(engine_lib()))
    env.setdefault("TMPDIR", str(CACHE / "tmp"))
    (CACHE / "tmp").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, str(script), "--worker", tool], input=json.dumps(cfg), capture_output=True,
                           text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"tool": tool, "error": f"timed out after {timeout} s"}
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not lines:
        return {"tool": tool, "error": f"exit {p.returncode}: " + (p.stderr or p.stdout)[-1500:]}
    out = json.loads(lines[-1])
    out.setdefault("tool", tool)
    out["worker_wall_s"] = round(time.time() - t0, 2)
    return out


def worker_main(tools: dict):
    """The `--worker <tool>` side: read the config, run tools[tool](cfg), print its result as the last JSON line."""
    tool = sys.argv[sys.argv.index("--worker") + 1]
    cfg = json.loads(sys.stdin.read() or "{}")
    try:
        res = tools[tool](cfg)
    except Exception as e:                        # report, the parent marks the tool as failed with this message
        import traceback
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
    res["tool"] = tool
    print(json.dumps(res, default=_jsonable))


def _jsonable(x):
    import numpy as np
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


class PyNvFrames:
    """PyNvVideoCodec 3's MultiVideoDecoder (NVIDIA's own path for sampling many files): frames of many files as one uint8
    (N,3,H,W) tensor on the GPU. One decode thread a file, at most `at_once` files open together; the object is kept."""

    def __init__(self, at_once: int = 8, chunk: int = 32):
        import torch
        import PyNvVideoCodec as nvc
        torch.zeros(1, device="cuda")                      # torch's CUDA context is current, as the library asks
        self.at_once, self.chunk = at_once, chunk
        self.dec = nvc.MultiVideoDecoder(max_files=at_once, buffer_size=4 * chunk, gpu_id=0,
                                         output_color_type=nvc.OutputColorType.RGBP, batch_chunk=chunk)

    def get(self, want: list):
        """`want`: [(file, frame index in the file)] in output order; a file's frames are asked for once, in file order."""
        import torch
        by = {}
        for pos, (f, i) in enumerate(want):
            by.setdefault(f, {}).setdefault(i, []).append(pos)
        out, files = None, list(by)
        for k in range(0, len(files), self.at_once):
            part = files[k:k + self.at_once]
            idx = [sorted(by[f]) for f in part]
            self.dec.configure(part, idx)
            seen = [0] * len(part)
            while any(s < len(i) for s, i in zip(seen, idx)):
                got = self.dec.get_batch_frames(self.chunk)
                if not any(got):
                    raise RuntimeError(f"PyNvVideoCodec returned {seen} of {[len(i) for i in idx]} frames")
                for c, frames in enumerate(got):
                    if not frames:
                        continue
                    t = torch.stack([torch.from_dlpack(f) for f in frames])
                    if out is None:
                        out = torch.empty((len(want),) + tuple(t.shape[1:]), dtype=torch.uint8, device="cuda")
                    src, dst = [], []
                    for j, i in enumerate(idx[c][seen[c]:seen[c] + len(frames)]):
                        for pos in by[part[c]][i]:
                            src.append(j)
                            dst.append(pos)
                    out[torch.tensor(dst, device="cuda")] = t[torch.tensor(src, device="cuda")]
                    seen[c] += len(frames)
        return out


class PyNvSimple:
    """The same frames through PyNvVideoCodec's SimpleDecoder, one kept a file for every file of the case (as torchcodec's are),
    files one after another."""

    def __init__(self):
        import torch
        torch.zeros(1, device="cuda")
        self.decs = {}

    def get(self, want: list):
        import torch
        import PyNvVideoCodec as nvc
        by, out = {}, None
        for pos, (f, i) in enumerate(want):
            by.setdefault(f, []).append((i, pos))
        for f, items in by.items():
            if f not in self.decs:
                self.decs[f] = nvc.SimpleDecoder(f, gpu_id=0, use_device_memory=True, output_color_type=nvc.OutputColorType.RGBP)
            uniq = sorted({i for i, _ in items})
            at = {i: k for k, i in enumerate(uniq)}
            t = torch.stack([torch.from_dlpack(x) for x in self.decs[f].get_batch_frames_by_index(uniq)])
            if out is None:
                out = torch.empty((len(want),) + tuple(t.shape[1:]), dtype=torch.uint8, device="cuda")
            out[torch.tensor([p for _, p in items], device="cuda")] = t[torch.tensor([at[i] for i, _ in items], device="cuda")]
        return out


# --- reports ------------------------------------------------------------------------------------------------------

def _write_whole(path: Path, text: str) -> None:
    """The old report or the new one, never half of it: a run can be stopped while it saves."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_report(area: str, payload: dict, table_rows: list, header: list, notes: list, quick: bool):
    """docs/bench/robotics/<area>[-quick].json and .md: the setup first, then one row per (case, tool)."""
    OUT.mkdir(parents=True, exist_ok=True)
    stem = area + ("-mac" if sys.platform == "darwin" else "") + ("-quick" if quick else "")
    _write_whole(OUT / f"{stem}.json", json.dumps(payload, indent=1, default=_jsonable))
    md = [f"# F-232 {area}{' (quick: small sizes, correctness first; times are not for publication)' if quick else ''}",
          "", f"Run {payload['started']} on {payload['hardware']['gpu']}; engine {payload['engine']['commit']} "
          f"(lib {payload['engine']['lib_sha1']}).", "",
          f"Machine before: load {payload['state_before']['loadavg']}, GPU {payload['state_before']['gpu_util_mem_temp_sm_power']}, "
          f"GPU processes {payload['state_before']['gpu_compute_processes']}; quiet: {payload['quiet_before']}.",
          f"Machine after: load {payload['state_after']['loadavg']}, GPU {payload['state_after']['gpu_util_mem_temp_sm_power']}.", "",
          "Versions: " + ", ".join(f"{k} {v}" for k, v in payload["versions"].items()), "",
          "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in table_rows]
    if notes:
        md += ["", "Notes:"] + [f"- {n}" for n in notes]
    _write_whole(OUT / f"{stem}.md", "\n".join(md) + "\n")
    print("\n".join(md))
    return OUT / f"{stem}.md"


def start_payload(area: str, quick: bool, require_quiet: bool) -> dict:
    st = machine_state()
    quiet, why = is_quiet(st)
    if require_quiet and not quiet:
        raise SystemExit(f"F-232 {area}: the machine is not quiet ({why}); not timing. Run again when it is, or drop "
                         "--require-quiet for a correctness run.")
    return {"area": area, "quick": quick, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "hardware": hardware(),
            "versions": versions(), "engine": engine_version(), "state_before": st, "quiet_before": why}


def fmt_time(r: dict | None) -> str:
    if not r:
        return "-"
    return f"{r['median_ms']:.3f} ({r['min_ms']:.3f}-{r['max_ms']:.3f})"


def parse_args(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes: check every answer, times not for publication")
    ap.add_argument("--require-quiet", action="store_true", help="refuse to run unless the GPU and CPU are idle")
    ap.add_argument("--tools", default="", help="comma list: run only these tools")
    ap.add_argument("--repeats", type=int, default=0, help="timed runs per case (default: 3 quick, 9 full)")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not a.repeats:
        a.repeats = 3 if a.quick else 9
    return a
