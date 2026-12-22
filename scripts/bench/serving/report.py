"""Turn serve_timed.py's raw stamps into the share of time to first token spent before the model (F-259).

`share_line` is the brief's stop line: JPEG decode + resize. `share_work` adds the rest of MAX's preprocessing (patches, the
image hash, the cache insert); `share_with_queue` adds the wait for its single preprocessing thread. `model` holds the wait
for the GPU, vision and prefill together: the API process cannot tell them apart.

    python scripts/bench/serving/report.py cells.jsonl times.jsonl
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
    p["decode_resize"] = p["decode"] + p["resize"]
    p["patches"] = p["preprocess"] - p["resize"]
    p["rest"] = p["parse"] + p["fetch"] + p["tokenize"] + p["other"]
    p["share_decode"] = p["decode"] / p["ttft"]
    p["share_line"] = (p["decode"] + p["resize"]) / p["ttft"]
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
    for k in PARTS + ["ttft", "resize", "decode_resize", "patches", "rest", "share_decode", "share_line", "share_work", "share_with_queue"]:
        v = [x[k] for x in s]
        out[k] = {"p50": st.median(v), "p95": pct(v, 0.95)}
    return out


def verdict(cells: list) -> str:
    """The brief's stop line: decode + resize under 15% (median) at every concurrency level closes the branch."""
    over = [f"{c['image']} at {c['c']} ({c['share_line']['p50']:.1%})" for c in cells if c["share_line"]["p50"] >= 0.15]
    if over:
        return f"decode + resize at or over 15% in {len(over)} of {len(cells)} cells: " + ", ".join(over) + ": write the image-path brief"
    return f"under 15% everywhere (highest median {max(c['share_line']['p50'] for c in cells):.1%}): close the branch"


COLS = [("TTFT", "ttft"), ("JPEG decode", "decode"), ("resize", "resize"), ("**decode + resize**", "decode_resize"), ("patches", "patches"), ("wait for the preprocessing thread", "preprocess_queue"),
        ("model", "model"), ("rest", "rest")]
SHARES = [("decode", "share_decode"), ("**decode + resize**", "share_line"), ("all image work", "share_work"), ("+ its wait", "share_with_queue")]


def table(cells: list) -> str:
    """Two tables, each entry `median / p95`: the parts in ms, then the shares."""
    ms = lambda v: f"{v:,.1f}" if v < 10 else f"{v:,.0f}"
    out = []
    for cols, fmt in ((COLS, ms), (SHARES, lambda v: f"{v:.1%}")):
        L = ["| picture | clients | n | " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * (len(cols) + 3)]
        L += [f"| {c['image']} | {c['c']} | {c['n']} | " + " | ".join(f"{fmt(c[k]['p50'])} / {fmt(c[k]['p95'])}" for _, k in cols) + " |" for c in cells]
        out.append("\n".join(L))
    return "\n\n".join(out)


def recompute(cells: list, rows: list) -> list:
    """Every timed cell again from the raw stamps: the rows are the stress run, then the cells in order."""
    timed = [c for c in cells if c["server"] == "timed"]
    at, out = len(rows) - sum(c["n"] for c in timed), []
    for c in timed:
        out.append({"image": c["image"], "c": c["c"], **cell(rows[at:at + c["n"]])})
        at += c["n"]
    return out


if __name__ == "__main__":
    cells, rows = [[json.loads(x) for x in Path(p).read_text().splitlines()] for p in sys.argv[1:3]]
    r = recompute(cells, rows)
    print(table(r) + "\n\nVerdict: " + verdict(r))
