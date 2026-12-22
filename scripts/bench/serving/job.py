"""F-259 on a Colab VM: serve Qwen2.5-VL with MAX, load it at 1 / 8 / 32, split time to first token. Results: /content/out."""
import asyncio
import base64
import io
import json
import os
import random
import re
import subprocess as sp
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

OUT, W = Path("/content/out"), Path("/content/work")
VENV, MODEL, VER = W / "venv", os.environ.get("VLM", "Qwen/Qwen2.5-VL-3B-Instruct"), "26.8.0"
URL = "http://127.0.0.1:8000"
N = {1: 30, 8: 80, 32: 128}
MAX_PIXELS = 1280 * 28 * 28       # ~1 megapixel into the model: its vision attention needs memory by the square of the patches
# MAX sizes its KV cache before it knows what vision attention needs ("the KV cache is sized without the vision encoder's
# transients"), so part of the card is held back. The first setting that survives the stress run is used, for both servers.
FLAGS = [["--max-length", "4096", "--max-batch-size", "32", "--max-batch-input-tokens", str(t), "--device-memory-utilization", str(u)]
         for t, u in ((2048, 0.5), (1400, 0.5), (1400, 0.42))]
CELL_CAP = 240            # s; a cell stops taking new requests after this
MAX_TOKENS = 16


def log(*a):
    print(time.strftime("%T"), *a, flush=True)


def sh(c, **k):
    log("$", c)
    return sp.run(c, shell=True, check=True, **k)


def make_jpeg(a):
    """A unique JPEG (quality 90, 4:2:0) from a real photo: a random crop at the target size."""
    src, w, h, seed, tiles = a
    from PIL import Image
    r = random.Random(seed)
    if tiles:                                       # a phone-size picture: four photos side by side, so the detail is real
        im = Image.new("RGB", (w + 64, h + 64))
        tw, th = (w + 64) // 2, (h + 64) // 2
        for i in range(4):
            t = Image.open(r.choice(src)).convert("RGB")
            t = t.rotate(90, expand=True) if t.width < t.height else t
            im.paste(t.resize((tw, th)), ((i % 2) * tw, (i // 2) * th))
    else:
        im = Image.open(src[seed % len(src)]).convert("RGB")
        im = im.rotate(90, expand=True) if im.width < im.height else im
        s = max((w + 16) / im.width, (h + 16) / im.height)
        im = im.resize((max(w + 16, round(im.width * s)), max(h + 16, round(im.height * s))))
    x, y = r.randrange(im.width - w + 1), r.randrange(im.height - h + 1)
    b = io.BytesIO()
    im.crop((x, y, x + w, y + h)).save(b, "JPEG", quality=90, subsampling="4:2:0")
    return b.getvalue()


def body(jpeg: bytes) -> bytes:
    return json.dumps({"model": MODEL, "stream": True, "max_tokens": MAX_TOKENS, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
        {"type": "text", "text": "Describe this picture in one sentence."}]}]}).encode()


async def load(jpegs, c):
    """Closed loop: `c` clients, each sends its next picture when its answer ends. Client-side time to first token, ms."""
    import aiohttp
    todo, ttft, texts, errs, t_end = list(jpegs), [], [], [], time.time() + CELL_CAP
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900), connector=aiohttp.TCPConnector(limit=0)) as s:
        async def client():
            while todo and time.time() < t_end:
                b = body(todo.pop())
                t0, first, text = time.perf_counter(), None, ""
                try:
                    async with s.post(URL + "/v1/chat/completions", data=b, headers={"Content-Type": "application/json"}) as r:
                        if r.status != 200:
                            errs.append(f"{r.status} {(await r.text())[:300]}")
                            continue
                        async for line in r.content:
                            if not line.startswith(b"data: {"):
                                continue
                            ch = json.loads(line[6:]).get("choices") or [{}]
                            d = (ch[0].get("delta") or {}).get("content")
                            if d:
                                first = first or time.perf_counter()
                                text += d
                    if first:
                        ttft.append((first - t0) * 1e3)
                        texts.append(text)
                    else:
                        errs.append("no text")
                except Exception as e:
                    errs.append(repr(e)[:300])
        await asyncio.gather(*[client() for _ in range(c)])
    return ttft, texts, errs


def metrics():
    try:
        t = urllib.request.urlopen("http://127.0.0.1:8001/metrics", timeout=10).read().decode()
    except Exception as e:
        return {"error": repr(e)}
    d = {}
    for m in re.finditer(r"^(\w*(?:image_decode|image_admission_decode|time_to_first_token|input_processing|preprocess_cache)\w*?)(\{[^}]*\})? (\S+)$", t, re.M):
        if "_bucket" not in m[1] and "_by_prompt" not in m[1] and "_created" not in m[1]:
            d[m[1]] = d.get(m[1], 0) + float(m[3])
    return d


class Server:
    def __init__(self, timed: bool):
        self.name = "timed" if timed else "plain"
        self.times = OUT / "times.jsonl"
        env = dict(os.environ, MAX_SERVE_HOST="127.0.0.1", HF_HUB_DISABLE_TELEMETRY="1", MODULAR_TELEMETRY_ENABLED="0", VLM_MAX_PIXELS=str(MAX_PIXELS))
        env.pop("SERVE_TIMES", None)
        if timed:
            env["SERVE_TIMES"] = str(self.times)
        self.f = open(OUT / f"server-{self.name}.log", "a")
        cmd = [str(VENV / "bin/python"), "/content/job/serve_timed.py", "serve", "--model", MODEL, *FLAGS[0]]
        log("start", self.name, " ".join(cmd))
        self.p = sp.Popen(cmd, env=env, stdout=self.f, stderr=sp.STDOUT, start_new_session=True)

    def __enter__(self):
        t0 = time.time()
        while time.time() - t0 < 1500:
            if self.p.poll() is not None:
                break
            try:
                if urllib.request.urlopen(URL + "/health", timeout=3).status == 200:
                    log("healthy after", round(time.time() - t0), "s")
                    return self
            except Exception:
                pass
            time.sleep(5)
            if int(time.time() - t0) % 60 < 5:
                log("waiting for the server")
        self.__exit__()
        log("server did not start:\n" + (OUT / f"server-{self.name}.log").read_text()[-2500:])
        return None

    def __exit__(self, *a):
        import signal
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.p.pid, sig)
                self.p.wait(30)
            except Exception:
                pass
        time.sleep(5)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    W.mkdir(exist_ok=True)
    sh("pip -q install uv aiohttp pillow && uv venv -q --python 3.12 --clear %s && uv pip install -q --python %s/bin/python modular==%s" % (VENV, VENV, VER))
    sys.path.insert(0, "/content/job")
    import report
    info = {"gpu": sp.getoutput("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"), "cpus": os.cpu_count(),
            "cpu": sp.getoutput("lscpu | grep 'Model name'").split(":")[-1].strip(), "model": MODEL, "max_tokens": MAX_TOKENS,
            "packages": sp.getoutput(f"uv pip freeze --python {VENV}/bin/python 2>/dev/null | grep -iE '^(max|modular|mojo|pillow|transformers|numpy)'").split()}
    log(info)
    sh(f"{VENV}/bin/hf download {MODEL} --quiet > /content/work/model_path || {VENV}/bin/huggingface-cli download {MODEL} --quiet > /content/work/model_path")
    info["model_path"] = (W / "model_path").read_text().strip().splitlines()[-1]        # ends with the revision
    (OUT / "info.json").write_text(json.dumps(info, indent=1))

    log("photos")
    z = W / "div2k.zip"
    if not z.exists():
        sh(f"curl -sL --retry 3 -o {z} https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip")
        zipfile.ZipFile(z).extractall(W / "div2k")
    src = sorted(str(p) for p in (W / "div2k").rglob("*.png"))
    assert len(src) == 100, len(src)
    sizes = {"small 640x480": (640, 480, False), "large 1920x1280": (1920, 1280, False), "phone 4032x3024": (4032, 3024, True)}
    seed, pool = 0, {}
    with ProcessPoolExecutor() as ex:
        def pics(size, n):
            nonlocal seed
            w, h, t = sizes[size]
            jobs = [(src, w, h, seed + i, t) for i in range(n)]
            seed += n
            return list(ex.map(make_jpeg, jobs, chunksize=2))
        plan = [(True, s, c, N[c]) for s in sizes for c in N] + [(False, s, c, N[c]) for s in list(sizes)[:2] for c in (1, 8)]
        for timed, s, c, n in plan:
            pool[timed, s, c] = pics(s, n)
        warm = {t: [p for s in sizes for p in pics(s, 32)] for t in (True, False)}
    log("pictures ready", {f"{k[1]} c{k[2]}": round(sum(map(len, v)) / len(v) / 1e3) for k, v in pool.items() if k[0]}, "KB mean")

    cells = open(OUT / "cells.jsonl", "a", buffering=1)
    for timed in (True, False):
        while True:
            srv = Server(timed)
            if srv.__enter__():
                ttft, texts, errs = asyncio.run(load(warm[timed], 32))
                log("stress run:", len(ttft), "ok", len(errs), "failed", texts[:2], errs[:1])
                if not errs:
                    break
                srv.__exit__()
            log("settings failed:", " ".join(FLAGS.pop(0)))
            if not FLAGS:
                raise SystemExit("no server settings worked")
        try:
            for t, s, c, n in plan:
                if t != timed:
                    continue
                skip = len(srv.times.read_text().splitlines()) if timed else 0
                m0, t0 = metrics(), time.time()
                ttft, texts, errs = asyncio.run(load(pool[t, s, c], c))
                m1 = metrics()
                r = {"flags": " ".join(FLAGS[0]), "image": s, "c": c, "server": srv.name, "seconds": time.time() - t0, "sent": n, "errors": len(errs), "error": errs[:2], "answers": texts[:2],
                     "max_counters": {k: v - m0.get(k, 0) for k, v in m1.items() if isinstance(v, float)}, "jpeg_kb": sum(map(len, pool[t, s, c])) / n / 1e3}
                if ttft:
                    r["client_ttft"] = {"p50": report.st.median(ttft), "p95": report.pct(ttft, 0.95)}
                    if timed:
                        rows = [json.loads(x) for x in srv.times.read_text().splitlines()[skip:]]
                        r.update(report.cell(rows), prompt_tokens=report.st.median(x["prompt_tokens"] for x in rows), model_size=rows[0].get("model_size"))
                cells.write(json.dumps(r) + "\n")
                log(json.dumps({k: v for k, v in r.items() if k not in ("max_counters",)})[:900])
                if srv.p.poll() is not None:
                    raise SystemExit("SERVER DIED")
        finally:
            srv.__exit__()
    all_ = [json.loads(x) for x in (OUT / "cells.jsonl").read_text().splitlines()]
    done = [c for c in all_ if "share_work" in c]
    log("\n" + report.table(done) + "\n\n" + report.verdict(done))


if __name__ == "__main__":
    main()
