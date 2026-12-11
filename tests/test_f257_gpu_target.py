"""F-257: the committed GPU libraries and the built `mx` carry code for the oldest NVIDIA GPU omxcore supports (sm_80, A100) and nothing newer.
Mojo's default target is the build machine's own GPU: a 3090 build carried sm_86 only, which runs on newer GPUs and fails on an A100 (7,205
tests failed there). The NVIDIA driver compiles sm_80 code for every newer GPU, so one target serves them all."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WANT = "sm_80"
LIBS = ["kernels_aot/libmxpipeline_gpu.so", "kernels_aot/libmxkernels_aot_gpu.so"]


def _targets(path: Path) -> set:
    return set(re.findall(rb"sm_\d{2,3}a?", path.read_bytes()))


@pytest.mark.parametrize("lib", LIBS)
def test_committed_gpu_library_targets_the_oldest_supported_gpu(lib):
    path = ROOT / lib
    if not path.exists():
        pytest.skip(f"{lib} is not built on this platform")
    found = _targets(path)
    assert found == {WANT.encode()}, f"{lib} carries {sorted(found)}; rebuild it with scripts/build_pipeline.sh (it passes --target-accelerator {WANT})"


@pytest.mark.parametrize("script", ["scripts/build_pipeline.sh", "scripts/build_mx.sh", "scripts/build_robot_capi.sh", "scripts/mojo_build.sh"])
def test_every_build_script_names_the_gpu_target(script):
    text = (ROOT / script).read_text()
    assert "--target-accelerator" in text and f"OMX_GPU_TARGET:-{WANT}" in text, f"{script} builds for the build machine's GPU (Mojo's default)"
