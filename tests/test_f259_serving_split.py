"""F-259: the parts of a request's time to first token add up, and the verdict follows the brief's 15% line."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("f259_report", Path(__file__).resolve().parents[1] / "scripts/bench/serving/report.py")
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)

MS = 1_000_000


def stamps(first=100):
    t = dict(arrive=0, fetch0=1, fetch1=3, dec0=4, dec1=9, enter=10, ctx0=15, pre0=16, pre1=26, ctx1=28, submitted=29, first=first)
    return {k: v * MS for k, v in t.items()} | {"resize_ns": 4 * MS}


def test_parts_add_up_to_time_to_first_token():
    p = rep.split(stamps())
    assert abs(sum(p[k] for k in rep.PARTS) - p["ttft"]) < 1e-9
    assert (p["decode"], p["preprocess"], p["preprocess_queue"], p["tokenize"], p["model"]) == (5, 10, 5, 3, 71)
    assert p["other"] == 3                       # 3..4, 9..10, 28..29: seen, not hidden in another part


def test_shares_count_the_queue_apart():
    p = rep.split(stamps())
    assert p["share_work"] == 0.15 and p["share_with_queue"] == 0.20


def test_verdict_follows_the_line():
    c = lambda first: dict(rep.cell([stamps(first)]), image="x", c=1)
    assert rep.split(stamps())["share_line"] == 0.09                  # decode 5 + resize 4, not the patches
    assert "1 of 2 cells: x at 1 (15.0%)" in rep.verdict([c(1000), c(60)])
    assert "close the branch" in rep.verdict([c(100)])                # 15% of all image work, 9% on the line


@pytest.mark.parametrize("raw, page", [("2026-12-22-L4", "2026-12-22-vlm-ttft.md"), ("2026-12-23-A100", "2026-12-23-vlm-ttft-a100.md")])
def test_the_published_tables_come_from_the_raw_stamps(raw, page):
    d = Path(__file__).resolve().parents[1] / "docs/bench/serving"
    load = lambda n: [rep.json.loads(x) for x in (d / f"{raw}-{n}.jsonl").read_text().splitlines()]
    text = (d / page).read_text()
    for t in rep.table(rep.recompute(load("cells"), load("times"))).split("\n\n"):
        assert t in text
