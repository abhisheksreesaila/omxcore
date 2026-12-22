"""F-232: the full race waits between areas for the load of the area before to fade (a run on 2026-12-22 lost four of its five areas to it)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "bench" / "robotics"))
import common as C  # noqa: E402


def _states(*loads):
    it = iter(loads)
    return lambda: {"gpu": 0, "gpu_util_mem_temp_sm_power": "0, 0", "gpu_compute_processes": [], "loadavg": [next(it), 0, 0]}


def test_it_waits_for_the_load_to_fade():
    slept = []
    ok, why = C.wait_quiet(state=_states(2.16, 1.9, 1.6), sleep=slept.append)
    assert ok and slept == [15, 15] and why == "quiet after 30 s"


def test_it_gives_up_and_says_why():
    ok, why = C.wait_quiet(limit_s=30, state=_states(3.0, 3.0, 3.0), sleep=lambda s: None)
    assert not ok and why == "load average 3.0 > 1.7 after 30 s"


def test_a_report_is_replaced_whole(tmp_path):
    p = tmp_path / "search.json"
    p.write_text("old")
    C._write_whole(p, "new")
    assert p.read_text() == "new" and [x.name for x in tmp_path.iterdir()] == ["search.json"]
