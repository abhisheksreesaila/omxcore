"""F-311: the core and robotics are two Mojo packages (scripts/build_mojo_pkg.sh). The core builds with no robot code in it, robotics is
used beside it, and the bundle keeps the old name `omxcore.robot` for one release."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# robotics declares its readers in the core's registry: the two packages share one
PROGRAM = """from {core}.plugins import plugin_find, KIND_READER
from {robot} import {name}


def main() raises:
    {call}
    print("mcap" if plugin_find(KIND_READER, "mcap") != 0 else "none")
"""


def _build(robot, name, call, bundle, tmp_path):
    src, exe = tmp_path / "p.mojo", tmp_path / "p"
    src.write_text(PROGRAM.format(core="mxframe" if robot.startswith("mxframe") else "omxcore", robot=robot, name=name, call=call))
    env = {k: v for k, v in os.environ.items() if k != "OMX_BUNDLE"} | ({"OMX_BUNDLE": "1"} if bundle else {})
    return exe, subprocess.run(["bash", str(ROOT / "scripts/mojo_build.sh"), str(src), str(exe)], capture_output=True, text=True, env=env)


@pytest.mark.parametrize("robot, bundle", [("omxcore_robot", False), ("omxcore.robot", True), ("mxframe.robot", True)])
def test_robotics_works_under_its_name(robot, bundle, tmp_path):
    exe, r = _build(robot, "register_readers", "register_readers()", bundle, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout == "mcap\n"


@pytest.mark.parametrize("robot, name, says", [("omxcore.robot", "register_readers", "robot"), ("omxcore", "open_lerobot", "open_lerobot")])
def test_the_core_package_has_no_robotics(robot, name, says, tmp_path):
    _, r = _build(robot, name, "pass", False, tmp_path)
    assert r.returncode != 0 and says in r.stdout + r.stderr, r.stdout + r.stderr
