"""The robotics v1 goal's checker (docs/goals/robotics/GOAL.md): PASS or FAIL per milestone.

Run: pixi run -e robotics python scripts/check_robotics.py [M0 M1 ...]
M0 and M6 read the results their scripts wrote under build/robotics/; M1-M5 run their pytest files.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "robotics"


def m0():
    f = BUILD / "m0" / "result.json"
    if not f.exists():
        return False, "no build/robotics/m0/result.json (run scripts/robotics/m0_spike.py)"
    r = json.loads(f.read_text())
    eps, sets, tasks = r["episodes"], len(r["datasets"]), r["distinct_tasks"]
    if eps < 50 or sets < 3 or tasks < 10:
        return False, f"too small: {eps} episodes, {sets} datasets, {tasks} tasks"
    if len(r["phrases"]) != 10 or any(p["phrase"].strip().lower() == p["task"].strip().lower() for p in r["phrases"]):
        return False, "need 10 phrases, none equal to its task string"
    modes = {m: v["mean_p_at_10"] for m, v in r["modes"].items()}
    chosen = r.get("chosen")
    decided = chosen and f"chose {chosen} mode" in (ROOT / "docs/goals/robotics/decisions.md").read_text()
    ok = chosen in modes and modes[chosen] >= 0.6 and decided
    rates = {m: v.get("frames_per_s") for m, v in r["modes"].items()}
    return ok, f"p@10 {modes}, frames/s {rates}, chosen {chosen}{'' if decided else ' (not in decisions.md)'}"


def _shim_root() -> Path:
    """The checkout seen through a link named `omxcore` (as scripts/run_tests.sh does): pytest names the repo root's
    package after its directory, so a worktree directory such as `t3-9936e090-...` fails to import otherwise."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import scratch
    shim = scratch.shim_dir(ROOT, "omxcore-shim")
    link = shim / "omxcore"
    if not link.exists():
        link.symlink_to(ROOT)
    return link


def pytest_file(name):
    def run():
        t = ROOT / "tests" / name
        if not t.exists():
            return False, f"no tests/{name}"
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(_shim_root() / "tests" / name)], cwd=ROOT,
                           capture_output=True, text=True)
        last = (p.stdout.strip().splitlines() or ["(no output)"])[-1]
        return p.returncode == 0, last
    return run


def m6():
    f = BUILD / "m6" / "bench.json"
    if not f.exists():
        return False, "no build/robotics/m6/bench.json"
    r = json.loads(f.read_text())
    ok = r.get("answers_equal") is True and r.get("ours_s", 0) > 0 and r.get("theirs_s", 0) > 0
    return ok, f"ours {r.get('ours_s')} s, today's stack {r.get('theirs_s')} s, answers equal {r.get('answers_equal')}"


CHECKS = {
    "M0": m0,
    "M1": pytest_file("test_robot_open.py"),
    "M2": pytest_file("test_robot_frames.py"),
    "M3": pytest_file("test_robot_search.py"),
    "M4": pytest_file("test_robot_export.py"),
    "M5": pytest_file("test_robot_verbs.py"),
    "M6": m6,
}

# Amendment D-R08 / D-R09 (owner, 2026-11-13): M0 stays FAIL as recorded and no longer gates; M6 comes after the films.
# They still run and print, marked "(not gating)", so the record stays visible.
NOT_GATING = {"M0", "M6"}

if __name__ == "__main__":
    want = sys.argv[1:] or list(CHECKS)
    bad = 0
    for m in want:
        ok, why = CHECKS[m]()
        gate = m not in NOT_GATING
        bad += gate and not ok
        print(f"{m} {'PASS' if ok else 'FAIL'}{'' if gate else ' (not gating, D-R08)'}  {why}")
    sys.exit(1 if bad else 0)
