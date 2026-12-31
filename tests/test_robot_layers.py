"""F-233, F-311: scripts/check_robot_layers.py: the core never imports robotics (its own package, mojo/omxcore_robot), robotics uses only the
core's public names, and imports point down. The repo passes; a copy with one forbidden import added fails, naming the line."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_robot_layers.py"
PKG = ROOT / "mojo"
CORE, ROBOT = PKG / "omxcore", PKG / "omxcore_robot"


def check(pkg):
    return subprocess.run([sys.executable, str(SCRIPT), str(pkg)], capture_output=True, text=True)


def test_the_repos_package_passes():
    r = check(PKG)
    assert r.returncode == 0, r.stdout


def test_the_general_modules_sit_in_the_core():
    """F-309: robotics holds only what knows episodes, frames and tasks."""
    for rel in ["json", "trust", "plugins", "errors", "video/__init__", "video/mp4", "video/nvdec", "video/convert", "video/decode"]:
        assert (CORE / f"{rel}.mojo").is_file(), rel
    left = sorted(p.relative_to(ROBOT).as_posix()[:-5] for p in ROBOT.rglob("*.mojo"))
    assert left == ["__init__", "dataset", "embed", "errors", "export", "index", "loader",
                    "readers/__init__", "readers/lerobot", "readers/mcap", "readers/reader"]


@pytest.fixture
def pkg_copy(tmp_path):
    for src in (CORE, ROBOT):
        shutil.copytree(src, tmp_path / src.name)
    return tmp_path


def _path(pkg, rel):
    """robot/x.mojo is a module of the robot package."""
    return pkg / "omxcore_robot" / rel[6:] if rel.startswith("robot/") else pkg / "omxcore" / rel


def _add_import(pkg, rel, line):
    p = _path(pkg, rel)
    p.write_text(line + "\n" + p.read_text())


@pytest.mark.parametrize("rel, line, says", [
    ("table.mojo", "from omxcore_robot.dataset import Dataset", "core module table.mojo imports robot/dataset.mojo"),
    ("table.mojo", "from omxcore.robot.dataset import Dataset", "core module table.mojo imports robot/dataset.mojo"),
    ("video/decoder.mojo", "from omxcore_robot.dataset import Dataset", "core module video/decoder.mojo imports robot/dataset.mojo"),
    ("plugins.mojo", "from omxcore_robot.readers.lerobot import open_lerobot", "core module plugins.mojo imports robot/readers/lerobot.mojo"),
    ("table.mojo", "import omxcore_robot.errors", "core module table.mojo imports robot/errors.mojo"),
    ("video/mp4.mojo", "from .nvdec import VideoDecoder", "imports point down"),
    ("json.mojo", "from .video.mp4 import Mp4Video", "imports point down"),
    ("json.mojo", "from omxcore.video.mp4 import Mp4Video", "imports point down"),
    ("json.mojo", "import omxcore.video.mp4", "imports point down"),                                   # bare import (F-233 review)
    ("robot/readers/lerobot.mojo", "from omxcore.video.decode import decode_frames", "which the design forbids"),
    ("robot/readers/lerobot.mojo", "from omxcore.video.nvdec import VideoDecoder", "which the design forbids"),   # F-233b: no exception left
    ("robot/dataset.mojo", "from .readers.lerobot import open_lerobot", "which the design forbids"),
    ("robot/dataset.mojo", "from .index import Index", "imports point down"),
    ("video/mp4.mojo", "from omxcore import VideoDecoder", "imports the package root"),                # through the re-exports
    ("video/mp4.mojo", "from .. import VideoDecoder", "imports the package root"),
    ("table.mojo", "import omxcore as o", "imports the package root"),
    ("robot/errors.mojo", "from omxcore.json import parse_json", "imports point down"),                      # F-309 review
    ("robot/dataset.mojo", "from omxcore.video.decode import decode_frames", "imports point down"),
    ("table.mojo", "from . import robot", "core module table.mojo imports robot/__init__.mojo"),
    ("table.mojo", "from omxcore import VideoDecoder", "imports the package root"),                    # core through the re-exports (re-review)
    ("table.mojo", "from . import VideoDecoder", "imports the package root"),
    ("robot/dataset.mojo", "from omxcore import Table", "imports the package root"),
    ("robot/dataset.mojo", "from omxcore.parquet import _read_footer", "the core's private _read_footer"),              # F-311: public names only
    ("robot/dataset.mojo", "from omxcore.parquet import (read_parquet,\n    _read_footer)", "the core's private _read_footer"),
    ("robot/dataset.mojo", "from omxcore.kernels._fpenv import par_n", "the core's private _fpenv"),
    ("robot/dataset.mojo", "from omxcore.parquet import (read_parquet,   # reads (all of it)\n    _read_footer)", "the core's private _read_footer"),
    ("robot/dataset.mojo", "from omxcore.parquet import read_parquet, \\\n    _read_footer", "the core's private _read_footer"),
    ("robot/dataset.mojo", "import omxcore.parquet", "the bundle rewrites only that form"),
    ("robot/readers/mcap.mojo", "import omxcore._libc", "the core's private _libc"),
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
    (pkg_copy / "omxcore_robot" / "stray.mojo").write_text("from omxcore.json import parse_json\n")
    r = check(pkg_copy)
    assert r.returncode == 1 and "robot/stray.mojo has no layer" in r.stdout, r.stdout


def test_a_video_module_with_no_layer_fails(pkg_copy):
    (pkg_copy / "omxcore" / "video" / "stray.mojo").write_text("")
    r = check(pkg_copy)
    assert r.returncode == 1 and "video/stray.mojo has no layer" in r.stdout, r.stdout


@pytest.mark.parametrize("body", ["", "from std.os import getenv\n", "from omxcore.table import Table\n"])
def test_a_module_with_no_layer_fails_whatever_it_imports(pkg_copy, body):
    """F-233 review: a stray module that imports nothing from robot/ was never looked at."""
    (pkg_copy / "omxcore_robot" / "stray.mojo").write_text(body)
    r = check(pkg_copy)
    assert r.returncode == 1 and "robot/stray.mojo has no layer" in r.stdout, r.stdout


@pytest.mark.parametrize("line", ["from omxcore.robot_x import Y", "import omxcore.robot_x", "from omxcore_robotx import Y"])
def test_robot_prefixed_names_are_not_robot(pkg_copy, line):
    """`omxcore.robot_x` is not the robot package (the old pattern read it as robot/_x and failed the check)."""
    _add_import(pkg_copy, "json.mojo", line)
    r = check(pkg_copy)
    assert r.returncode == 0, r.stdout


def test_robot_code_put_back_into_the_core_fails(pkg_copy):
    (pkg_copy / "omxcore" / "robot").mkdir()
    (pkg_copy / "omxcore" / "robot" / "dataset.mojo").write_text("")
    r = check(pkg_copy)
    assert r.returncode == 1 and "belongs in mojo/omxcore_robot" in r.stdout, r.stdout
    shutil.rmtree(pkg_copy / "omxcore" / "robot")
    (pkg_copy / "omxcore" / "robot.mojo").write_text("")
    r = check(pkg_copy)
    assert r.returncode == 1 and "belongs in mojo/omxcore_robot" in r.stdout, r.stdout
