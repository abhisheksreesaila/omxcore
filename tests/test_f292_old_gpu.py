"""F-292: an NVIDIA GPU older than the kernels' target (a T4, on Colab's free machines) counts as no GPU, by name. It used to pass
`gpu_available()` and fail at the first kernel with CUDA_ERROR_INVALID_PTX. OMX_FAKE_GPU_ARCH stands in for the old card."""
import json
import os
import subprocess
import sys

import pytest

import capi_common  # noqa: F401  (finds this checkout's library)

PROGRAM = """
import json, pyarrow as pa, omxcore
n = 1_500_000
t = pa.table({"k": pa.array(range(n), pa.int64())})
q = "SELECT COUNT(*) AS n, SUM(k) AS s FROM t WHERE k > 10"
c = omxcore.connect(); c.register("t", t)
r = c.sql(q)
few = pa.table({"at": pa.array(range(100), pa.int64())})
c.register("few", few)
assert c.sql("SELECT COUNT(*) AS n FROM few a ASOF JOIN few b ON a.at >= b.at").fetchall() == [(100,)]      # small: must not start CUDA either
out = {"auto": [r.device, r.fetchall() == [(n - 11, n * (n - 1) // 2 - 55)]], "cuda_after_a_cpu_query": "libcuda.so" in open("/proc/self/maps").read()}
out |= {"available": omxcore.gpu_available(), "info": str(omxcore.device_info()), "errors": []}
for f in (lambda: c.sql(q, device="gpu"), lambda: c.register("p", t, pin=True)):
    try:
        f(); out["errors"].append("")
    except omxcore.NoGPUError as e:
        out["errors"].append(str(e))
from omxcore._lib import load_lib
small = pa.table({"at": pa.array(range(70_000), pa.int64())})
c.register("l", small); c.register("r", small)
j = c.sql("SELECT COUNT(*) AS n FROM l ASOF JOIN r ON l.at >= r.at")
out["asof"] = [j.fetchall() == [(70_000,)], j.notes]
out["nvdec"] = bool(load_lib().omx_nvdec_available())
print(json.dumps(out))
"""


def _run(arch):
    env = {k: v for k, v in os.environ.items() if k != "OMX_FAKE_GPU_ARCH"} | ({"OMX_FAKE_GPU_ARCH": arch} if arch else {})
    r = subprocess.run([sys.executable, "-c", PROGRAM], env=env, capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.splitlines()[-1])


def _card():
    """The first card's name, as the driver gives it; the test is skipped without one."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    except FileNotFoundError:
        pytest.skip("no NVIDIA GPU here")
    if r.returncode or not r.stdout.strip():
        pytest.skip("no NVIDIA GPU here")
    return r.stdout.splitlines()[0].strip()


@pytest.mark.skipif(sys.platform != "linux", reason="NVIDIA GPUs only")
def test_an_old_gpu_counts_as_none_and_is_named():
    card, got = _card(), _run("60")
    assert got["available"] is False and got["info"] in ("", "None") and got["nvdec"] is False
    assert got["auto"] == ["cpu", True]
    said = got["errors"] + [got["asof"][1]]                       # the errors, and the notes of a join AUTO would have sent to the GPU
    assert got["asof"][0] and all(f"the {card} here (sm_60) is older than omxcore can use (it needs sm_75 or newer, a T4 or an RTX 20 series card)" in e for e in said), said


@pytest.mark.skipif(sys.platform != "linux", reason="NVIDIA GPUs only")
def test_the_gpu_here_is_still_used_and_a_cpu_query_leaves_cuda_alone():
    """A process that started CUDA can't use it in a fork (a PyTorch DataLoader), so a query that stays on the CPU must not start it."""
    _card()
    got = _run(None)
    if not got["available"]:
        pytest.skip("omxcore can't use this GPU")
    assert got["errors"] == ["", ""] and got["cuda_after_a_cpu_query"] is False
