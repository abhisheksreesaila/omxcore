"""Shared bits for the robot C interface tests (F-230): build libomxcore_robot.so once, find a real AV1 MP4."""
import glob
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "build" / "libomxcore_robot.so"
HEADER = ROOT / "include" / "omxcore_robot.h"
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))


def build_lib() -> Path:
    """Build (or find up to date) the library through the default environment, which has the Mojo compiler; the script
    skips the build when nothing changed and publishes by rename, so concurrent workers are safe."""
    import shutil
    import pytest
    if shutil.which("pixi") is None:
        if LIB.exists():
            return LIB
        pytest.skip("no pixi to build build/libomxcore_robot.so with (scripts/build_robot_capi.sh)")
    r = subprocess.run(["pixi", "run", "-e", "default", "bash", "scripts/build_robot_capi.sh"], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return LIB


def libero_mp4():
    """A LeRobot LIBERO camera file (AV1, 256x256) from the Hugging Face cache, or None."""
    files = sorted(glob.glob(str(HUB / "datasets--lerobot--libero" / "snapshots" / "*" / "videos" / "*" / "chunk-000" / "file-000.mp4")))
    return Path(files[0]) if files and Path(files[0]).exists() else None


def so100_root():
    """LeRobot SO-100 pick-place (meta, data and videos) from the Hugging Face cache, or None (F-227's C dataset checks)."""
    snaps = sorted(glob.glob(str(HUB / "datasets--lerobot--svla_so100_pickplace" / "snapshots" / "*")))
    if not snaps or not (Path(snaps[-1]) / "meta" / "info.json").exists() or not (Path(snaps[-1]) / "videos").exists():
        return None
    return Path(snaps[-1])
