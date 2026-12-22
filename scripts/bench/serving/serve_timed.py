"""`max serve` with per-request timers around MAX's own functions (F-259). Same arguments as `max`.

One JSON line a request goes to $SERVE_TIMES. All times are ms from the server's own arrival stamp (perf_counter_ns, the
clock behind MAX's time-to-first-token metric). Only the API process is patched: decode, resize and tokenizing run there.
Written against max 26.8.0 (Qwen2.5-VL); a renamed function fails at start-up, never silently.
"""
import json
import os
import sys
import threading
import time
import zlib

now = time.perf_counter_ns


def key(image: bytes) -> int:
    """The same image seen by the router and by the tokenizer (every request's image is unique)."""
    return zlib.crc32(image[-4096:]) ^ len(image)


def patch(path: str) -> None:
    from max.pipelines.architectures.qwen2_5vl import tokenizer as tk
    from max.serve.pipelines.llm import TokenGeneratorPipeline
    from max.serve.router import openai_routes as routes

    out = open(path, "a", buffering=1)
    lock = threading.Lock()
    media: dict[int, dict] = {}      # by image: what the router did
    reqs: dict[str, dict] = {}       # by request id
    local = threading.local()        # the request the tokenizer thread is on

    resolve, decode = routes.resolve_image_from_url, routes.decode_and_validate_images

    async def resolve_timed(*a, **k):
        t0 = now()
        data = await resolve(*a, **k)
        media[key(data)] = {"fetch0": t0, "fetch1": now()}
        return data

    def decode_timed(images, *a, **k):
        t0 = now()
        r = decode(images, *a, **k)
        media[key(images[0])].update(dec0=t0, dec1=now(), size=[r[0].width, r[0].height], bytes=len(images[0]))
        return r

    routes.resolve_image_from_url, routes.decode_and_validate_images = resolve_timed, decode_timed

    T = tk.Qwen2_5VLTokenizer
    blocking, process, fetch_image = T.new_context_blocking, T._process_images, tk.fetch_image

    def blocking_timed(self, request):
        r = reqs.get(str(request.request_id))
        local.r = r
        if r is not None:
            r["ctx0"] = now()
        try:
            c = blocking(self, request)
            if r is not None:
                r["ctx1"] = now()
                r["prompt_tokens"] = int(c.tokens.prompt_length)
            return c
        finally:
            local.r = None

    def process_timed(self, request):
        t0 = now()
        v = process(self, request)
        if getattr(local, "r", None) is not None:
            local.r.update(pre0=t0, pre1=now())
        return v

    def fetch_image_timed(*a, **k):
        t0 = now()
        v = fetch_image(*a, **k)
        r = getattr(local, "r", None)
        if r is not None:
            r["resize_ns"] = r.get("resize_ns", 0) + now() - t0
            r["model_size"] = [v.width, v.height]
        return v

    T.new_context_blocking, T._process_images, tk.fetch_image = blocking_timed, process_timed, fetch_image_timed

    chunk = TokenGeneratorPipeline.next_token_chunk

    async def chunk_timed(self, request, *a, **k):
        r = {"arrive": request.timestamp_ns, "enter": now()}
        if request.images:
            r.update(media.pop(key(request.images[0]), {}))
        reqs[str(request.request_id)] = r
        gen = await chunk(self, request, *a, **k)
        r["submitted"] = now()

        async def relay():
            first = True
            try:
                async for c in gen:
                    if first:
                        first = False
                        r["first"] = now()
                        with lock:
                            out.write(json.dumps(r) + "\n")
                    yield c
            finally:
                reqs.pop(str(request.request_id), None)
                await gen.aclose()

        return relay()

    TokenGeneratorPipeline.next_token_chunk = chunk_timed


def cap_pixels(n: int) -> None:
    """Resize pictures to at most `n` pixels before the model (MAX has no flag for it; its default is 12.8 megapixels)."""
    from max.pipelines.architectures.qwen2_5vl import tokenizer as tk
    from max.pipelines.architectures.qwen2_5vl.nn import qwen_vl_utils as u
    assert u.MAX_PIXELS and tk.MAX_PIXELS and tk.fetch_image is u.fetch_image
    u.MAX_PIXELS = tk.MAX_PIXELS = n


if __name__ == "__main__":
    if os.environ.get("VLM_MAX_PIXELS"):
        cap_pixels(int(os.environ["VLM_MAX_PIXELS"]))
    if os.environ.get("SERVE_TIMES"):
        patch(os.environ["SERVE_TIMES"])
    from max._entrypoints.pipelines import main
    sys.argv[0] = "max"
    sys.exit(main())
