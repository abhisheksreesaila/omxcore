"""F-292: an NVIDIA GPU older than the kernels' target (a T4, on Colab's free machines) counts as no GPU, by name. It used to pass
`gpu_available()` and fail at the first kernel with CUDA_ERROR_INVALID_PTX. OMX_FAKE_GPU_ARCH stands in for the old card."""
import os
import re
import subprocess
import sys

import pytest

from capi_common import ROOT

PROGRAM = """
import json, pyarrow as pa, omxcore
n = 1_500_000
t = pa.table({"k": pa.array(range(n), pa.int64())})
q = "SELECT COUNT(*) AS n, SUM(k) AS s FROM t WHERE k > 10"
c = omxcore.connect(); c.register("t", t)
r = c.sql(q)
out = {"available": omxcore.gpu_available(), "info": str(omxcore.device_info()), "auto": [r.device, r.fetchall() == [(n - 11, n * (n - 1) // 2 - 55)]], "notes": r.notes, "errors": []}
for f in (lambda: c.sql(q, device="gpu"), lambda: c.register("p", t, pin=True)):
    try:
        f().close(); out["errors"].append("")
    except omxcore.NoGPUError as e:
        out["errors"].append(str(e))
print(json.dumps(out))
"""


def _run(arch):
    import json
    env = {k: v for k, v in os.environ.items() if k != "OMX_FAKE_GPU_ARCH"} | ({"OMX_FAKE_GPU_ARCH": arch} if arch else {})
    r = subprocess.run([sys.executable, "-c", PROGRAM], env=env, capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.splitlines()[-1])


@pytest.mark.skipif(sys.platform != "linux", reason="NVIDIA GPUs only")
def test_an_old_gpu_counts_as_none_and_is_named():
    got = _run("70")
    assert got["available"] is False and got["auto"] == ["cpu", True]
    assert "sm_70" in got["notes"] and "older than omxcore can use" in got["notes"]
    assert all("sm_70" in e and "RTX" in e for e in got["errors"]), got["errors"]


@pytest.mark.skipif(sys.platform != "linux", reason="NVIDIA GPUs only")
def test_the_gpu_here_is_still_used():
    got = _run(None)
    if not got["available"]:
        pytest.skip("no GPU here")
    assert got["errors"] == ["", ""] and "older" not in got["notes"]


def test_the_oldest_gpu_is_the_one_we_build_for():
    built = re.search(r"--target-accelerator sm_(\d+)", (ROOT / "scripts" / "gpu_target.sh").read_text()).group(1)
    named = re.search(r"comptime OLDEST_NVIDIA = (\d+)", (ROOT / "mojo" / "omxcore" / "gpu_age.mojo").read_text()).group(1)
    assert built == named
