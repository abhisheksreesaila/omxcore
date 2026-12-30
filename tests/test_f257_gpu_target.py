"""F-257: GPU code is built for the oldest NVIDIA GPU omxcore supports (sm_75, the T4) as PTX, never for the build machine's own GPU.
Mojo's default target is the local GPU: a 3090 build embedded sm_86 cubins and no PTX, and 7,205 tests failed on an A100. PTX for sm_75
is compiled by the driver for every newer GPU. scripts/gpu_target.sh picks the flag (OMX_GPU_TARGET overrides it; macOS gets
metal:1, every Apple Silicon Mac) and every script that runs `mojo build` on GPU code passes it."""
import os
import re
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WANT = b"sm_75"
MAC = "--target-cpu apple-m1 --target-triple arm64-apple-macosx15.0"
SCRIPTS = ["scripts/build_mx.sh", "scripts/build_capi.sh", "scripts/mojo_build.sh",
           "scripts/robotics/build_vector_probe.sh"]
SM = re.compile(rb"\bsm_\d{2,3}[af]?\b")
PTX_TARGET = re.compile(rb"\.target\s+(sm_\d{2,3}[af]?)\b")


def _check_gpu_binary(path: Path):
    data = path.read_bytes()
    ptx = set(PTX_TARGET.findall(data))
    assert ptx == {WANT}, f"{path.name}: PTX targets {sorted(ptx)} (wanted only {WANT.decode()}; none means cubins only, which run on one GPU family)"
    other = set(SM.findall(data)) - {WANT}
    assert not other, f"{path.name} also names {sorted(other)}: built for another GPU"


@pytest.mark.skipif(os.uname().sysname == "Darwin", reason="libomxcore on a Mac targets Metal")
def test_the_built_libomxcore_carries_sm75_ptx_only():
    lib = ROOT / "build" / "libomxcore.so"
    if not lib.exists():
        pytest.skip("build/libomxcore.so is not built")
    _check_gpu_binary(lib)


@pytest.mark.skipif(os.uname().sysname == "Darwin", reason="mx on a Mac targets Metal")
def test_the_built_mx_carries_sm75_ptx_only():
    mx = ROOT / "build" / "mx"
    if not mx.exists():
        pytest.skip("build/mx is not built")
    _check_gpu_binary(mx)


def _flag(env_extra, fake_uname=None, tmp=None):
    env = {k: v for k, v in os.environ.items() if k not in ("OMX_GPU_TARGET", "OMX_TARGET_CPU", "MACOSX_DEPLOYMENT_TARGET")} | env_extra
    if fake_uname:
        machine = "arm64" if fake_uname == "Darwin" else "x86_64"
        (tmp / "uname").write_text(f'#!/bin/sh\n[ "$1" = -m ] && echo {machine} || echo {fake_uname}\n')
        (tmp / "uname").chmod(stat.S_IRWXU)
        env["PATH"] = f"{tmp}:{env['PATH']}"
    # as strict as the build scripts (set -euo pipefail), and the element count: an `OMX_GPU_FLAG=("")` would pass a bogus empty argument
    out = subprocess.run(["bash", "-euo", "pipefail", "-c", f'. "{ROOT}/scripts/gpu_target.sh"; echo "${{#OMX_GPU_FLAG[@]}} ${{OMX_GPU_FLAG[*]:-none}}"'], env=env,
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_linux_builds_for_sm75(tmp_path):
    assert _flag({}, "Linux", tmp_path) == "2 --target-accelerator sm_75"


def test_macos_names_the_oldest_apple_gpu(tmp_path):
    """Named, not left to Mojo: detecting it wrote an empty Metal library when MACOSX_DEPLOYMENT_TARGET was 15.0 (F-253)."""
    assert _flag({}, "Darwin", tmp_path) == f"6 --target-accelerator metal:1 {MAC}"


def test_macos_names_the_cpu_and_the_oldest_macos(tmp_path):
    """Left to Mojo they are the build machine's: a virtual Mac's CPU left the run-time GPU compiler out, and code was compiled for
    macOS 26 in a wheel for macOS 15 (2026-12-27)."""
    assert _flag({"MACOSX_DEPLOYMENT_TARGET": "14.0"}, "Darwin", tmp_path).endswith("--target-triple arm64-apple-macosx14.0")
    assert "--target-cpu apple-m4" in _flag({"OMX_TARGET_CPU": "apple-m4"}, "Darwin", tmp_path)


def test_the_override_wins_everywhere(tmp_path):
    assert _flag({"OMX_GPU_TARGET": "sm_90"}, "Linux", tmp_path) == "2 --target-accelerator sm_90"
    assert _flag({"OMX_GPU_TARGET": "sm_90"}, "Darwin", tmp_path) == f"6 --target-accelerator sm_90 {MAC}"


@pytest.mark.parametrize("script", SCRIPTS)
def test_every_gpu_build_passes_the_flag(script):
    lines = [l for l in (ROOT / script).read_text().splitlines() if not l.lstrip().startswith("#")]
    code = "\n".join(lines)
    assert re.search(r'^\. "\$(root|ROOT)/scripts/gpu_target\.sh"', code, re.M), f"{script} does not source scripts/gpu_target.sh"
    builds = [l for l in lines if (re.search(r"\bmojo build\b", l) and "$@" not in l)   # build_pipeline.sh's helper takes the flag as arguments
              or re.match(r"\s*build \w+_gpu ", l)]
    assert builds, f"{script} has no GPU build line"
    for l in builds:
        assert "OMX_GPU_FLAG" in l, f"{script}: `{l.strip()[:100]}` builds without the GPU target"


def test_the_robot_library_stamp_changes_with_the_target():
    text = (ROOT / "scripts/build_capi.sh").read_text()
    stamp = next(l for l in text.splitlines() if l.startswith("stamp="))
    assert "OMX_GPU_FLAG" in stamp, "an OMX_GPU_TARGET change would leave a library built for another GPU 'up to date'"
