"""F-233: scripts/check_robot_layers.py: the core never imports robot/, and imports point down (F-309: video/, plugins, json and trust are core). The repo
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


def test_the_general_modules_sit_in_the_core():
    """F-309: robot/ holds only what knows episodes, frames and tasks."""
    for rel in ["json", "trust", "plugins", "errors", "video/__init__", "video/mp4", "video/nvdec", "video/convert", "video/decode"]:
        assert (PKG / f"{rel}.mojo").is_file(), rel
    left = sorted(p.relative_to(PKG / "robot").as_posix()[:-5] for p in (PKG / "robot").rglob("*.mojo"))
    assert left == ["__init__", "dataset", "embed", "errors", "export", "index", "loader",
                    "readers/__init__", "readers/lerobot", "readers/mcap", "readers/reader"]


@pytest.fixture
def pkg_copy(tmp_path):
    dst = tmp_path / "omxcore"
    shutil.copytree(PKG, dst, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    return dst


def _add_import(pkg, rel, line):
    p = pkg / rel
    p.write_text(line + "\n" + p.read_text())


@pytest.mark.parametrize("rel, line, says", [
    ("table.mojo", "from .robot.dataset import Dataset", "core module table.mojo imports robot/dataset.mojo"),
    ("table.mojo", "from omxcore.robot.dataset import Dataset", "core module table.mojo imports robot/dataset.mojo"),
    ("video/decoder.mojo", "from ..robot.dataset import Dataset", "core module video/decoder.mojo imports robot/dataset.mojo"),
    ("plugins.mojo", "from .robot.readers.lerobot import open_lerobot", "core module plugins.mojo imports robot/readers/lerobot.mojo"),
    ("table.mojo", "from .robot.errors import fail", "core module table.mojo imports robot/errors.mojo"),
    ("video/mp4.mojo", "from .nvdec import VideoDecoder", "imports point down"),
    ("json.mojo", "from .video.mp4 import Mp4Video", "imports point down"),
    ("json.mojo", "from omxcore.video.mp4 import Mp4Video", "imports point down"),
    ("json.mojo", "import omxcore.video.mp4", "imports point down"),                                   # bare import (F-233 review)
    ("robot/readers/lerobot.mojo", "from ...video.decode import decode_frames", "which the design forbids"),
    ("robot/readers/lerobot.mojo", "from ...video.nvdec import VideoDecoder", "which the design forbids"),   # F-233b: no exception left
    ("robot/dataset.mojo", "from .readers.lerobot import open_lerobot", "which the design forbids"),
    ("robot/dataset.mojo", "from .index import Index", "imports point down"),
    ("video/mp4.mojo", "from omxcore import VideoDecoder", "imports the package root"),                # through the re-exports
    ("video/mp4.mojo", "from .. import VideoDecoder", "imports the package root"),
    ("table.mojo", "import omxcore as o", "imports the package root"),
    ("robot/errors.mojo", "from ..json import parse_json", "imports point down"),                      # F-309 review
    ("robot/dataset.mojo", "from ..video.decode import decode_frames", "imports point down"),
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
    _add_import(pkg_copy, "output.mojo", "from .json import parse_json")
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
    mod.PENDING[("robot/readers/lerobot", "video/nvdec")] = "a stale entry"
    problems = mod.check(str(PKG))
    assert any("is no longer needed" in p for p in problems), problems


def test_a_module_with_no_layer_fails(pkg_copy):
    (pkg_copy / "robot" / "stray.mojo").write_text("from ..json import parse_json\n")
    r = check(pkg_copy)
    assert r.returncode == 1 and "robot/stray.mojo has no layer" in r.stdout, r.stdout


def test_a_video_module_with_no_layer_fails(pkg_copy):
    (pkg_copy / "video" / "stray.mojo").write_text("")
    r = check(pkg_copy)
    assert r.returncode == 1 and "video/stray.mojo has no layer" in r.stdout, r.stdout


@pytest.mark.parametrize("body", ["", "from std.os import getenv\n", "from ..table import Table\n"])
def test_a_module_with_no_layer_fails_whatever_it_imports(pkg_copy, body):
    """F-233 review: a stray module that imports nothing from robot/ was never looked at."""
    (pkg_copy / "robot" / "stray.mojo").write_text(body)
    r = check(pkg_copy)
    assert r.returncode == 1 and "robot/stray.mojo has no layer" in r.stdout, r.stdout


@pytest.mark.parametrize("line", ["from omxcore.robot_x import Y", "import omxcore.robot_x"])
def test_robot_prefixed_names_are_not_robot(pkg_copy, line):
    """`omxcore.robot_x` is not the robot subpackage (the old pattern read it as robot/_x and failed the check)."""
    _add_import(pkg_copy, "json.mojo", line)
    r = check(pkg_copy)
    assert r.returncode == 0, r.stdout
