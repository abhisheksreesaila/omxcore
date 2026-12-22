"""Turn serve_timed.py's raw stamps into the share of time to first token spent before the model (F-259).

`share_work` counts the work a faster decoder could remove: JPEG decode + resize + patches. `share_with_queue` adds the
wait for MAX's single preprocessing thread, which exists because of that work. The verdict quotes both.
"""
import json
import statistics as st
import sys
from pathlib import Path

PARTS = ["parse", "fetch", "decode", "preprocess_queue", "preprocess", "tokenize", "model", "other"]


def split(r: dict) -> dict:
    """One request's stamps (ns) as ms. The parts add up to `ttft`; `other` is what no timer covers."""
    ms = lambda a, b: (r[b] - r[a]) / 1e6
    p = {
        "parse": ms("arrive", "fetch0"),
        "fetch": ms("fetch0", "fetch1"),
        "decode": ms("dec0", "dec1"),
        "preprocess_queue": ms("enter", "ctx0"),
        "preprocess": ms("pre0", "pre1"),
        "tokenize": ms("ctx0", "ctx1") - ms("pre0", "pre1"),
        "model": ms("submitted", "first"),
    }
    p["ttft"] = ms("arrive", "first")
    p["other"] = p["ttft"] - sum(p[k] for k in PARTS if k != "other")
    p["resize"] = r.get("resize_ns", 0) / 1e6
    work = p["decode"] + p["preprocess"]
    p["share_work"] = work / p["ttft"]
    p["share_with_queue"] = (work + p["preprocess_queue"]) / p["ttft"]
    return p


def pct(v: list, q: float) -> float:
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def cell(rows: list) -> dict:
    s = [split(r) for r in rows]
    out = {"n": len(s)}
    for k in PARTS + ["ttft", "resize", "share_work", "share_with_queue"]:
        v = [x[k] for x in s]
        out[k] = {"p50": st.median(v), "p95": pct(v, 0.95)}
    return out


def verdict(cells: list) -> str:
    """The brief's stop line: under 15% at every concurrency level closes the branch."""
    m = max(c["share_work"]["p50"] for c in cells)
    q = max(c["share_with_queue"]["p50"] for c in cells)
    if m >= 0.15:
        return f"at or over 15% (work alone, highest median {m:.1%}): write the image-path brief"
    if q >= 0.15:
        return f"work alone under 15% (highest {m:.1%}), over it with the preprocessing queue ({q:.1%}): owner decides"
    return f"under 15% everywhere (highest median {m:.1%}, {q:.1%} with the queue): close the branch"


def table(cells: list) -> str:
    h = ["image", "c", "n", "TTFT p50", "p95", "decode", "preprocess", "its queue", "model (queue + vision + prefill)", "other",
         "share: work", "share: with queue"]
    L = ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    for c in cells:
        f = lambda k, q="p50": f"{c[k][q]:.1f}"
        L.append(f"| {c['image']} | {c['c']} | {c['n']} | {f('ttft')} | {f('ttft', 'p95')} | {f('decode')} | {f('preprocess')} | "
                 f"{f('preprocess_queue')} | {f('model')} | {f('other')} | {c['share_work']['p50']:.1%} | {c['share_with_queue']['p50']:.1%} |")
    return "\n".join(L)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    cells = [json.loads(x) for x in (d / "cells.jsonl").read_text().splitlines()]
    timed = [c for c in cells if "share_work" in c]
    print(table(timed) + "\n\nVerdict: " + verdict(timed))
