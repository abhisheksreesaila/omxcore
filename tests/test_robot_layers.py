"""F-233: scripts/check_robot_layers.py: the robot subpackage's imports point down docs/design/robot-api.md 3.1's diagram. The repo
passes; a copy of the package with one forbidden import added fails, naming the line."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_robot_layers.py"
PKG = ROOT / "mojo" / "omxcore"


def check(pkg):
    return subprocess.run([sys.executable, str(SCRIPT), str(pkg)], capture_output=True, text=True)


def test_the_repos_package_passes():
    r = check(PKG)
    assert r.returncode == 0, r.stdout


def test_the_robot_modules_sit_in_the_subpackage():
    robot = PKG / "robot"
    for rel in ["__init__", "errors", "json", "trust", "dataset", "readers/__init__", "readers/lerobot",
                "video/__init__", "video/mp4", "video/nvdec", "video/convert", "video/decode"]:
        assert (robot / f"{rel}.mojo").is_file(), rel
    for old in ["lerobot", "video", "mp4", "json"]:
        assert not (PKG / f"{old}.mojo").exists(), f"{old}.mojo is still in the core"


@pytest.fixture
def pkg_copy(tmp_path):
    dst = tmp_path / "omxcore"
    shutil.copytree(PKG, dst, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    return dst


def _add_import(pkg, rel, line):
    p = pkg / rel
    p.write_text(line + "\n" + p.read_text())


@pytest.mark.parametrize("rel, line, says", [
    ("table.mojo", "from .robot.video.nvdec import VideoDecoder", "core module table.mojo imports robot/video/nvdec.mojo"),
    ("robot/video/mp4.mojo", "from .nvdec import VideoDecoder", "imports point down"),
    ("robot/video/nvdec.mojo", "from ..readers.lerobot import LeRobotDataset", "imports point down"),
    ("robot/readers/lerobot.mojo", "from ..video.decode import decode_frames", "which the design forbids"),
    ("robot/readers/lerobot.mojo", "from ..video.nvdec import VideoDecoder", "which the design forbids"),   # F-233b: no exception left
    ("robot/dataset.mojo", "from .readers.lerobot import open_lerobot", "which the design forbids"),
    ("robot/dataset.mojo", "from .index import Index", "imports point down"),
    ("robot/json.mojo", "from omxcore.robot.video.mp4 import Mp4Video", "imports point down"),
    ("robot/json.mojo", "import omxcore.robot.video.mp4", "imports point down"),                       # bare import (F-233 review)
    ("robot/video/mp4.mojo", "from omxcore import VideoDecoder", "imports the package root"),          # through the re-exports
    ("robot/video/mp4.mojo", "from ... import VideoDecoder", "imports the package root"),
    ("table.mojo", "from . import robot", "core module table.mojo imports robot/__init__.mojo"),
    ("table.mojo", "from omxcore import VideoDecoder", "imports the package root"),                    # core through the re-exports (re-review)
    ("table.mojo", "from . import VideoDecoder", "imports the package root"),
])
def test_a_forbidden_import_fails(pkg_copy, rel, line, says):
    _add_import(pkg_copy, rel, line)
    r = check(pkg_copy)
    assert r.returncode == 1 and says in r.stdout, r.stdout
    assert f"{Path(rel).name}:1:" in r.stdout, r.stdout


def test_the_core_may_import_the_json_reader(pkg_copy):
    _add_import(pkg_copy, "output.mojo", "from .robot.json import parse_json")
    r = check(pkg_copy)
    assert r.returncode == 0, r.stdout


def _script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_robot_layers", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_pending_exception_is_left():
    """F-233b removed the last one (reader -> video/nvdec): the strict rule holds for the whole package."""
    assert _script().PENDING == {}


def test_a_pending_exception_no_longer_needed_fails():
    mod = _script()
    mod.PENDING[("readers/lerobot", "video/nvdec")] = "a stale entry"
    problems = mod.check(str(PKG))
    assert any("is no longer needed" in p for p in problems), problems


def test_a_module_with_no_layer_fails(pkg_copy):
    (pkg_copy / "robot" / "stray.mojo").write_text("from .json import parse_json\n")
    r = check(pkg_copy)
    assert r.returncode == 1 and "robot/stray.mojo has no layer" in r.stdout, r.stdout


@pytest.mark.parametrize("body", ["", "from std.os import getenv\n", "from ..table import Table\n"])
def test_a_module_with_no_layer_fails_whatever_it_imports(pkg_copy, body):
    """F-233 review: a stray module that imports nothing from robot/ was never looked at."""
    (pkg_copy / "robot" / "stray.mojo").write_text(body)
    r = check(pkg_copy)
    assert r.returncode == 1 and "robot/stray.mojo has no layer" in r.stdout, r.stdout


@pytest.mark.parametrize("line", ["from omxcore.robot_x import Y", "import omxcore.robot_x"])
def test_robot_prefixed_names_are_not_robot(pkg_copy, line):
    """`omxcore.robot_x` is not the robot subpackage (the old pattern read it as robot/_x and failed the check)."""
    _add_import(pkg_copy, "robot/json.mojo", line)
    r = check(pkg_copy)
    assert r.returncode == 0, r.stdout
