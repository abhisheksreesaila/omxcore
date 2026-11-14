"""F-240: the video decoder contract (include/omxcore_robot.h, omx_decoder), NVDEC behind it, and the dav1d CPU plugin.

- the registry lists `nvdec` (built in) and `dav1d` (plugins/dav1d/build) with their facts and capabilities;
- with the GPU hidden (CUDA_VISIBLE_DEVICES=""), a whole decode runs through dav1d on the CPU from Python, C and `mx`, and its
  frames equal NVDEC's (decoded in this process, on the GPU) byte for byte; device frames are then NoGPUError;
- the choice rules: an unknown name is a PluginError, a codec a decoder does not take is UnsupportedError, and a process with
  neither NVDEC nor a CPU decoder plugin gets NoGPUError whose hint names plugins/dav1d;
- decoder plugins that break the contract (tests/c/decoder_misbehave.c: wrong sizes, NULL planes, narrow pitches, a bad layout,
  device pictures, AGAIN for ever, pictures for ever, statuses outside the contract, failing calls) are refused with the
  decoder's name, and never crash or hang the process (each runs in a subprocess with a timeout).
The frame-level oracles (PyAV, NVDEC, hidden frames, malformed MP4s) run through dav1d in tests/test_robot_frames_native.py.
Runs in the default environment (`pixi run test tests/test_robot_decoders.py`).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from capi_common import ROOT, LIB, build_lib, libero_mp4, so100_root
from mx_oracle import mx_binary

SO100 = "lerobot/svla_so100_pickplace"
CAM = "observation.images.top"
ROWS = [(3, 0.5), (7, 1.0), (3, 2.0), (3, 0.0), (11, 5.25), (7, 1.0)]      # two files' worth, repeats, out of order


def _shim_path() -> str:
    import omxcore
    return str(Path(omxcore.__file__).parent.parent)


def _py(code, env=None, timeout=300):
    e = dict(os.environ, **(env or {}))
    e["PYTHONPATH"] = os.pathsep.join([_shim_path(), e.get("PYTHONPATH", "")])
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=e, capture_output=True, text=True, timeout=timeout)


def _last_json(r):
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def lib():
    return build_lib()


@pytest.fixture(scope="module")
def dav1d(lib):
    r = subprocess.run(["bash", str(ROOT / "plugins/dav1d/build.sh")], capture_output=True, text=True)
    if r.returncode != 0 and "dav1d/dav1d.h" in r.stderr:
        pytest.skip("libdav1d's headers are not installed (dav1d/dav1d.h)")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return ROOT / "plugins/dav1d/build/libomx_dav1d.so"


@pytest.fixture(scope="module")
def so100():
    root = so100_root()
    if root is None:
        pytest.skip("SO-100 pick-place (with videos) is not in the Hugging Face cache")
    return root


@pytest.fixture(scope="module")
def nvdec_frames(lib, so100):
    """ROWS decoded by NVDEC in this process (the reference every other decoder must equal)."""
    from omxcore.robot import _lib
    if not _lib.nvdec_available():
        pytest.skip("no NVDEC: the comparison needs it")
    with _lib.Dataset(so100) as d:
        d.set_decoder("nvdec")
        return d.frames_at(ROWS, CAM)


# ---- the registry --------------------------------------------------------------------------------------------------

def test_registry_lists_nvdec_and_dav1d(dav1d):
    got = _last_json(_py("""
        import json
        from omxcore.robot import plugins
        print(json.dumps({p.name: [p.source, sorted(p.caps), p.facts, p.table, p.version] for p in plugins.list("decoder")}))
        """.replace("\n        ", "\n")))
    assert got["nvdec"] == ["builtin", ["device_output"], {"codecs": "av01"}, False, "builtin (NVIDIA NVDEC, av01)"]
    src, caps, facts, table, version = got["dav1d"]
    assert src == "library" and caps == ["host_output", "thread_safe"] and facts == {"codecs": "av01"} and table, got["dav1d"]
    assert version.startswith("1.0 (libdav1d API 7")


# ---- no GPU: the whole decode through dav1d, from Python, C and mx -----------------------------------------------------

def test_python_decode_without_a_gpu(dav1d, so100, nvdec_frames, tmp_path):
    """robot.open + ds.decode with CUDA_VISIBLE_DEVICES="": host Frames from dav1d (auto and by name), equal to NVDEC's;
    device="cuda" is NoGPUError."""
    out = tmp_path / "cpu.npy"
    got = _last_json(_py(f"""
        import json, numpy as np
        import omxcore.robot as robot
        from omxcore.robot import _lib
        rows = {ROWS!r}
        with robot.open({str(so100)!r}) as ds:
            f = ds.decode(rows, camera={CAM!r})
            a = f.numpy()
            b = ds.decode(rows, camera={CAM!r}, decoder="dav1d").numpy()
            np.save({str(out)!r}, a)
            try:
                ds.decode(rows[:1], camera={CAM!r}, device="cuda")
                dev = None
            except robot.NoGPUError as e:
                dev = [str(e), e.hint]
            try:
                ds.decode(rows[:1], camera={CAM!r}, decoder="nvdec")
                nv = None
            except robot.NoGPUError as e:
                nv = [str(e), e.hint]
        print(json.dumps({{"gpu": _lib.gpu_available(), "device": ds.device, "same": bool((a == b).all()),
                          "shape": list(a.shape), "dev": dev, "nv": nv, "on_device": bool(f.on_gpu)}}))
        """.replace("\n        ", "\n"), env={"CUDA_VISIBLE_DEVICES": ""}))
    assert got["gpu"] is False and got["device"] == "cpu" and got["same"] and not got["on_device"], got
    assert got["dev"] is not None and "no GPU" in got["dev"][0] and "device=\"cpu\"" in got["dev"][1], got
    assert got["nv"] is not None and "NVDEC" in got["nv"][0] and "plugins/dav1d" in got["nv"][1], got
    cpu = np.load(out)
    assert cpu.shape == nvdec_frames.shape and (cpu == nvdec_frames).all(), np.abs(cpu.astype(int) - nvdec_frames).max()


def test_python_decode_by_name_on_the_gpu(dav1d, so100, nvdec_frames, lib):
    """With the GPU: decoder="dav1d" decodes on the CPU and converts on the GPU (the pictures uploaded), the same bytes; device
    Frames too."""
    import omxcore.robot as robot
    with robot.open(str(so100)) as ds:
        a = ds.decode(ROWS, camera=CAM, decoder="dav1d", device="cpu").numpy()
        with ds.decode(ROWS, camera=CAM, decoder="dav1d") as dev:
            b = dev.numpy()
        c = ds.decode(ROWS, camera=CAM, decoder="auto", device="cpu").numpy()   # auto on this machine: nvdec
    assert (a == nvdec_frames).all() and (b == nvdec_frames).all() and (c == nvdec_frames).all()


C_PROGRAM = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "omxcore_robot.h"
/* argv: dataset folder, camera, decoder, out.raw, mp4: the dataset's frames for six rows through `decoder`, on the host */
int main(int argc, char **argv) {
    if (argc != 6) return 2;
    omx_dataset *d = NULL;
    int64_t eps[6] = {3, 7, 3, 3, 11, 7}, hw[2];
    double ts[6] = {0.5, 1.0, 2.0, 0.0, 5.25, 1.0};
    if (omx_dataset_open(argv[1], &d) || omx_dataset_set_decoder(d, argv[3]) || omx_dataset_frame_size(d, argv[2], 3, hw)) {
        printf("ERR %s\n", omx_last_error());
        return 1;
    }
    size_t need = (size_t)(6 * 3 * hw[0] * hw[1]);
    uint8_t *buf = malloc(need);
    omx_status rc = omx_dataset_frames(d, argv[2], eps, ts, 6, buf, (int64_t)need);
    if (rc) { printf("ERR %s\n", omx_last_error()); return 1; }
    FILE *f = fopen(argv[4], "wb");
    fwrite(buf, 1, need, f);
    fclose(f);
    omx_frames *fr = NULL;
    omx_status dev = omx_dataset_frames_device(d, argv[2], eps, ts, 6, &fr);
    omx_video *v = NULL;
    omx_status vo = omx_video_open_with(argv[5], argv[3], &v);
    printf("{\"h\": %lld, \"w\": %lld, \"device\": %d, \"device_msg\": \"%s\", \"video\": %d, \"video_decoder\": \"%s\", "
           "\"decoders_open\": %lld}\n", (long long)hw[0], (long long)hw[1], dev, dev ? omx_status_name(dev) : "",
           vo, vo ? "" : omx_video_decoder(v), (long long)omx_dataset_decoders_open(d));
    omx_video_free(v);
    omx_frames_free(fr);
    omx_dataset_free(d);
    free(buf);
    return 0;
}
"""


def test_c_decode_without_a_gpu(dav1d, so100, nvdec_frames, lib, tmp_path):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no system C compiler")
    src = tmp_path / "decode_cpu.c"
    src.write_text(C_PROGRAM)
    exe = tmp_path / "decode_cpu"
    r = subprocess.run([cc, "-std=c11", "-O1", "-Wall", "-Werror", str(src), "-I", str(ROOT / "include"), "-L", str(lib.parent),
                        "-lomxcore_robot", f"-Wl,-rpath,{lib.parent}", "-o", str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    mp4 = sorted((so100 / "videos" / CAM).rglob("*.mp4"))[0]
    for choice in ("auto", "dav1d"):
        raw = tmp_path / f"{choice}.raw"
        p = subprocess.run([str(exe), str(so100), CAM, choice, str(raw), str(mp4)], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        assert p.returncode == 0 and p.stderr == "", p.stdout + p.stderr
        got = json.loads(p.stdout.strip().splitlines()[-1])
        assert got["device"] == -4 and got["device_msg"] == "OMX_E_NO_GPU", got        # device frames need a GPU
        assert got["video"] == 0 and got["video_decoder"] == "dav1d" and got["decoders_open"] >= 1, got
        frames = np.fromfile(raw, np.uint8).reshape(nvdec_frames.shape)
        assert (frames == nvdec_frames).all(), choice


def test_mx_decode_with_dav1d(dav1d, so100, nvdec_frames, tmp_path):
    mx = mx_binary()
    times = "0.5,2.0,0.0"
    want = nvdec_frames[[0, 2, 3]]
    for args, env, dev in ((["--decoder", "dav1d", "--device", "cpu"], None, "cpu"), (["--decoder", "dav1d"], None, "gpu"),
                           ([], {"CUDA_VISIBLE_DEVICES": ""}, "cpu")):
        out = tmp_path / f"f{len(args)}{dev}.npy"
        p = subprocess.run([str(mx), "robot", "decode", SO100, "--episode", "3", "--times", times, "--camera", CAM, "--out", str(out),
                            "--json"] + args, capture_output=True, text=True, timeout=300, env=dict(os.environ, **(env or {})))
        assert p.returncode == 0 and p.stderr == "", p.stdout + p.stderr
        got = json.loads(p.stdout)
        assert got["decoder"] == "dav1d" and got["device"] == dev, got
        assert (np.load(out) == want).all(), args
    p = subprocess.run([str(mx), "robot", "decode", SO100, "--episode", "3", "--times", "0", "--out", str(tmp_path / "x.npy"), "--json",
                        "--device", "gpu"], capture_output=True, text=True, timeout=300, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert p.returncode == 1 and json.loads(p.stdout)["error"]["code"] == "OMX_E_NO_GPU", p.stdout


# ---- the choice rules ------------------------------------------------------------------------------------------------

def test_a_codec_the_decoder_does_not_take(dav1d, tmp_path):
    """dav1d by name on an MPEG-4 Part 2 file: UnsupportedError naming what it decodes; "auto": no decoder takes `mp4v`."""
    av = pytest.importorskip("av")
    path = tmp_path / "mpeg4.mp4"
    with av.open(str(path), "w", format="mp4") as c:
        s = c.add_stream("mpeg4", rate=10)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for k in range(5):
            for pk in s.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), 20 * k, np.uint8), format="rgb24")):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)
    got = _last_json(_py(f"""
        import json
        from omxcore.robot import _lib, errors
        out = {{}}
        for choice in ("dav1d", "auto", "no_such_decoder"):
            try:
                _lib.Video({str(path)!r}, decoder=choice)
                out[choice] = None
            except errors.OmxError as e:
                out[choice] = [type(e).__name__, str(e)]
        print(json.dumps(out))
        """.replace("\n        ", "\n"), env={"CUDA_VISIBLE_DEVICES": ""}))
    assert got["dav1d"][0] == "UnsupportedError" and "does not decode `mp4v` (it decodes: av01)" in got["dav1d"][1], got
    assert got["auto"][0] == "UnsupportedError" and "no registered decoder decodes it" in got["auto"][1], got
    assert got["no_such_decoder"][0] == "PluginError" and "no decoder `no_such_decoder`" in got["no_such_decoder"][1], got


def test_no_decoder_at_all_is_no_gpu_with_the_hint(lib, so100, tmp_path):
    """An installed library (no checkout beside it, so no plugins/*/build) with the GPU hidden has no decoder that can run:
    NoGPUError before any file is opened, its hint naming plugins/dav1d."""
    (tmp_path / "build").mkdir()
    shutil.copy2(LIB, tmp_path / "build" / LIB.name)
    os.symlink(ROOT / ".pixi", tmp_path / ".pixi")                 # the runtime the library's RUNPATH names ($ORIGIN/../.pixi/...)
    got = _last_json(_py(f"""
        import json
        import omxcore.robot as robot
        from omxcore.robot import plugins
        with robot.open({str(so100)!r}) as ds:
            try:
                ds.decode(3, [0.0])
                out = None
            except robot.NoGPUError as e:
                out = [str(e), e.hint, ds.native.decoders_open]
        print(json.dumps({{"out": out, "decoders": [p.name for p in plugins.list("decoder")]}}))
        """.replace("\n        ", "\n"), env={"CUDA_VISIBLE_DEVICES": "", "OMXCORE_ROBOT_LIB": str(tmp_path / "build" / LIB.name),
                                            "OMXCORE_PLUGIN_PATH": ""}))
    assert got["decoders"] == ["nvdec"], got
    msg, hint, opened = got["out"]
    assert "NVDEC" in msg and "no CPU decoder plugin" in msg and "plugins/dav1d" in hint and opened == 0, got


# ---- decoder plugins that break the contract -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def misbehave(lib, tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no system C compiler")
    d = tmp_path_factory.mktemp("misbehave")
    r = subprocess.run([cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-I", str(ROOT / "include"),
                        str(ROOT / "tests/c/decoder_misbehave.c"), "-o", str(d / "libmisbehave.so")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return d


# decoder -> (error class, words of its message); None: frames come back (garbage in, garbage out)
MISBEHAVE = {
    "bad_big": ("PluginError", "returned a 1280x960 picture; the stream's pictures are at most 640x480: refused"),
    "bad_resize": ("UnsupportedError", "the picture size changes inside the file (640x480 to 320x240, decoder `bad_resize`)"),
    "bad_null": ("PluginError", "returned a picture with a NULL plane: refused"),
    "bad_pitch": ("PluginError", "with pitches 10, 320, 320"),
    "bad_layout": ("PluginError", "returned a picture of layout 7"),
    "bad_device": ("PluginError", "returned a picture in device memory"),
    "bad_again": ("PluginError", "frames were not produced"),
    "bad_flood": ("PluginError", "pictures for"),
    "bad_status": ("PluginError", "send returned 5, not a status of the decoder contract"),
    "bad_fail": ("FormatError", "decoder `bad_fail`: send failed: the misbehaving decoder failed on purpose"),
    "bad_open": ("UnsupportedError", "decoder `bad_open`: open failed: this decoder opens nothing"),
    "garbage": None,
}


@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_misbehaving_decoders_are_refused(misbehave, so100, device):
    got = _last_json(_py(f"""
        import json
        import omxcore.robot as robot
        out = {{}}
        with robot.open({str(so100)!r}) as ds:
            for name in {sorted(MISBEHAVE)!r}:
                try:
                    f = ds.decode([(3, 0.5), (3, 2.0), (7, 0.0)], camera={CAM!r}, decoder=name, device={device!r})
                    out[name] = ["frames", list(f.shape)]
                except robot.OmxError as e:
                    out[name] = [type(e).__name__, str(e)]
            ok = ds.decode([(3, 0.5)], camera={CAM!r}, decoder="auto", device="cpu").shape     # the dataset still decodes
        print(json.dumps({{"out": out, "after": list(ok)}}))
        """.replace("\n        ", "\n"), env={"OMXCORE_PLUGIN_PATH": str(misbehave)}, timeout=600))
    for name, want in MISBEHAVE.items():
        cls, msg = got["out"][name]
        if want is None:
            assert cls == "frames" and msg == [3, 3, 480, 640], (name, got["out"][name])
            continue
        assert cls == want[0] and want[1] in msg, (name, got["out"][name])
        if want[0] == "PluginError":
            assert f"decoder `{name}`" in msg, (name, msg)
    assert got["after"] == [1, 3, 480, 640]
