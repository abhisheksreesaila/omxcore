"""Shared bits for the robot C interface tests (F-230): build libomxcore_robot.so once, find a real AV1 MP4."""
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "build" / ("libomxcore_robot.dylib" if sys.platform == "darwin" else "libomxcore_robot.so")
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


def same_column(got: pa.Array, want: pa.Array, name: str):
    want = want.combine_chunks() if isinstance(want, pa.ChunkedArray) else want
    got = got.combine_chunks() if isinstance(got, pa.ChunkedArray) else got
    if pa.types.is_list(want.type) or pa.types.is_large_list(want.type) or pa.types.is_fixed_size_list(want.type):
        if pa.types.is_string(want.type.value_type):              # LeRobot's `tasks`: one string a row, read as TEXT
            assert got.to_pylist() == [None if v is None else v[0] for v in want.to_pylist()], name
            return
        assert pa.types.is_fixed_size_list(got.type), (name, got.type)
        d = got.type.list_size
        w = np.asarray(want.flatten(), dtype=np.float32).reshape(-1, d)
        g = np.asarray(got.flatten()).reshape(-1, d)
        assert g.view(np.uint32).tolist() == w.view(np.uint32).tolist(), name
        return
    if pa.types.is_floating(want.type):
        w = np.asarray(want.cast(pa.float64()), dtype=np.float64)
        g = np.asarray(got, dtype=np.float64)
        assert g.view(np.int64).tolist() == w.view(np.int64).tolist(), name       # bit for bit
        return
    assert got.to_pylist() == want.to_pylist(), name
