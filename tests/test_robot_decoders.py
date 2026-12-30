"""F-240: the video decoder contract (include/omxcore_robot.h, omx_decoder), NVDEC behind it, and the dav1d CPU plugin.

- the registry lists `nvdec` (built in) and `dav1d` (plugins/dav1d/build) with their facts and capabilities;
- with the GPU hidden (CUDA_VISIBLE_DEVICES=""), a whole decode runs through dav1d on the CPU from Python, C and `mx`, and its
  frames equal NVDEC's (decoded in this process, on the GPU) byte for byte; device frames are then NoGPUError;
- the choice rules: an unknown name is a PluginError, a codec a decoder does not take is UnsupportedError, and a process with
  neither NVDEC nor a CPU decoder plugin gets NoGPUError whose hint names plugins/dav1d;
- decoder plugins that break the contract (tests/c/decoder_misbehave.c: wrong sizes, NULL planes, narrow pitches, a bad layout,
  device pictures, AGAIN for ever, pictures for ever, statuses outside the contract, failing calls) are refused with the
  decoder's name, and never crash or hang the process (each runs in a subprocess with a timeout), on a GPU and without one
  (U and V planes of different pitches: refused before a byte is read; the engine's own status codes: OMX_E_PLUGIN);
- "auto" skips a decoder whose session does not open (libdav1d missing) for the next one; dav1d prints nothing on a corrupt
  stream (its logger is off).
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
    assert got["nvdec"] == [
        "builtin",
        ["device_output"],
        {"codecs": "av01,avc1,avc3,hvc1,hev1"},
        False,
        "builtin (NVIDIA NVDEC, av01,avc1,avc3,hvc1,hev1)",
    ]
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
    from omxcore.robot import plugins
    with robot.open(str(so100)) as ds:
        try:
            a = ds.decode(ROWS, camera=CAM, decoder="dav1d", device="cpu").numpy()
        except robot.PluginNotFoundError as e:      # a rare flake under -n 8 (F-243b re-review): let it name its own cause
            raise AssertionError(f"{e}\nsearch path: {plugins.search_path()}\ndecoders: {plugins.list('decoder')}\n"
                                 f"refused: {plugins.refused()}\nOMXCORE_PLUGIN_PATH={os.environ.get('OMXCORE_PLUGIN_PATH')}") from e
        with ds.decode(ROWS, camera=CAM, decoder="dav1d") as dev:
            b = dev.numpy()
        c = ds.decode(ROWS, camera=CAM, decoder="auto", device="cpu").numpy()   # auto on this machine: nvdec
    assert (a == nvdec_frames).all() and (b == nvdec_frames).all() and (c == nvdec_frames).all()


def test_many_files_and_long_calls_equal_short_ones(dav1d, so100, lib):
    """F-269: rows over many files (NVDEC side by side, dav1d one file after another) and 300 rows of one file (split over the card's
    engines) are the frames a call for one file and few rows gives."""
    import omxcore.robot as robot
    from omxcore.robot import _lib
    mp4 = libero_mp4()
    if mp4 is None or not _lib.nvdec_available():
        pytest.skip("needs LIBERO's videos in the Hugging Face cache and NVDEC")
    with robot.open(str(Path(mp4).parents[3])) as ds:
        cam = "observation.images.image"
        eps = list(range(0, 400, 25))
        rows = [(e, t) for t in (2.05, 0.55, 1.05) for e in eps]
        got = ds.decode(rows, camera=cam, decoder="nvdec").numpy()
        for e in eps:
            at = [i for i, r in enumerate(rows) if r[0] == e]
            assert (ds.decode([rows[i] for i in at], camera=cam, decoder="nvdec").numpy() == got[at]).all(), e
        with ds.decode(rows, camera=cam, decoder="dav1d") as dev:                  # decoded on the CPU, frames on the GPU
            assert (dev.numpy() == got).all()
    with robot.open(str(so100)) as ds:
        rows = [(3, (i * 7 % 300) / 30 + 0.01) for i in range(300)]
        got = ds.decode(rows, camera=CAM, decoder="nvdec").numpy()
        short = [ds.decode(rows[i:i + 100], camera=CAM, decoder="nvdec").numpy() for i in range(0, 300, 100)]
        assert (np.concatenate(short) == got).all()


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


def test_a_gpu_without_an_av1_decoder(dav1d, so100, nvdec_frames, lib, tmp_path):
    """F-292: a T4 (or an A100) has NVDEC, but not for AV1. "auto" then decodes through dav1d, the same bytes; "nvdec" by name is
    UnsupportedError in plain words; and with no plugin "auto" says so, its hint naming the plugin to build."""
    code = """
import json
import numpy as np
import omxcore.robot as robot
from omxcore.robot import plugins
def tried(ds, which):
    try:
        return ["ok", ds.decode(%r, camera=%r, decoder=which, device="cpu").numpy()]
    except robot.OmxError as e:
        return [type(e).__name__, str(e), e.hint]
with robot.open(%r) as ds:
    auto, named = tried(ds, "auto"), tried(ds, "nvdec")
if auto[0] == "ok":
    np.save(%r, auto.pop())
print(json.dumps({"auto": auto, "named": named, "decoders": [p.name for p in plugins.list("decoder")]}))
""" % (ROWS, CAM, str(so100), str(tmp_path / "auto.npy"))
    lacks = {"OMX_FAKE_NVDEC_LACKS": "av01"}
    got = _last_json(_py(code, env=lacks))
    assert got["auto"] == ["ok"] and (np.load(tmp_path / "auto.npy") == nvdec_frames).all(), got
    assert got["named"][0] == "UnsupportedError" and "cannot decode `av01`" in got["named"][1] and "dav1d" in got["named"][2], got
    (tmp_path / "build").mkdir()                                   # an installed library, with no plugins beside it
    shutil.copy2(LIB, tmp_path / "build" / LIB.name)
    os.symlink(ROOT / ".pixi", tmp_path / ".pixi")
    got = _last_json(_py(code, env=lacks | {"OMXCORE_ROBOT_LIB": str(tmp_path / "build" / LIB.name), "OMXCORE_PLUGIN_PATH": ""}))
    assert got["decoders"] == ["nvdec"] and got["auto"][0] == "UnsupportedError", got
    assert "cannot decode `av01`" in got["auto"][1] and "plugins/dav1d" in got["auto"][2], got


def test_the_drivers_own_answer_in_a_fresh_process(dav1d, so100, nvdec_frames, tmp_path):
    """F-292 review: the first thing a process does is "auto" on an AV1 file, from four threads: the driver is asked for real (no fake), its
    library stays loaded through the call, and a card that decodes AV1 is used. Then a card without AV1: a plain Video, and H.264 still on NVDEC."""
    av = pytest.importorskip("av")
    import omxcore.robot as robot
    with robot.open(str(so100)) as ds:
        mp4 = str(ds.video_path(3))
    code = """
import json, sys
from concurrent.futures import ThreadPoolExecutor
import omxcore.robot as robot
def tried(path, which):
    try:
        with robot.Video(path, which) as v:
            return [v.decoder, int(v.frames([0.0]).sum())]
    except robot.OmxError as e:
        return [type(e).__name__, str(e)]
jobs = json.loads(sys.argv[1])
with ThreadPoolExecutor(4) as pool:
    print(json.dumps(list(pool.map(lambda j: tried(*j), jobs))))
"""
    def run(jobs, **env):
        e = dict(os.environ, **env)
        e["PYTHONPATH"] = os.pathsep.join([_shim_path(), e.get("PYTHONPATH", "")])
        return _last_json(subprocess.run([sys.executable, "-c", code, json.dumps(jobs)], cwd=ROOT, env=e, capture_output=True, text=True, timeout=120))
    got = run([[mp4, "auto"]] * 4)
    assert [g[0] for g in got] == ["nvdec"] * 4 and len({g[1] for g in got}) == 1, got
    h264 = tmp_path / "h264.mp4"
    with av.open(str(h264), "w") as out:
        st = out.add_stream("libx264", rate=10)
        st.width, st.height, st.pix_fmt = 256, 128, "yuv420p"
        for i in range(8):
            out.mux(st.encode(av.VideoFrame.from_ndarray(np.full((128, 256, 3), i * 20, np.uint8), format="rgb24")))
        out.mux(st.encode())
    auto, named, plain, other, other_named = run([[mp4, "auto"], [mp4, "nvdec"], [mp4, None], [str(h264), "auto"], [str(h264), "nvdec"]], OMX_FAKE_NVDEC_LACKS="av01")
    assert auto == ["dav1d", got[0][1]]
    for refused in (named, plain):                                 # Video(path) without a decoder is NVDEC's
        assert refused[0] == "UnsupportedError" and "cannot decode `av01`" in refused[1], refused
    assert other[0] == other_named[0] == "nvdec" and other == other_named


def test_no_decoder_at_all_is_no_gpu_with_the_hint(lib, so100, tmp_path):
    """An installed library (no checkout beside it, so no plugins/*/build) with the GPU hidden has no decoder that can run:
    NoGPUError before any file is opened, its hint naming the plugin to build (dav1d; on a Mac videotoolbox)."""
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
    plugin = "plugins/videotoolbox" if sys.platform == "darwin" else "plugins/dav1d"
    assert "NVDEC" in msg and "no CPU decoder plugin" in msg and plugin in hint and opened == 0, got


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
    "bad_vpitch": ("PluginError", "returned U and V planes of different pitches (640, 320): refused"),
}


@pytest.mark.parametrize("device", ["cpu", "auto", "nogpu"])
def test_misbehaving_decoders_are_refused(misbehave, so100, device):
    """Each misbehaving decoder by name, its frames to the host ("cpu"), wherever the engine puts them ("auto"), and with the
    GPU hidden ("nogpu": the CPU converter reads the pictures; after the failures `garbage` still decodes, as nvdec does on a
    GPU; a Mac has no NVDEC and its `auto` starts with the plugins of this folder)."""
    after = "garbage" if device == "nogpu" or sys.platform == "darwin" else "auto"
    env = {"OMXCORE_PLUGIN_PATH": str(misbehave)}
    if device == "nogpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        device = "cpu"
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
            ok = ds.decode([(3, 0.5)], camera={CAM!r}, decoder={after!r}, device="cpu").shape     # the dataset still decodes
        print(json.dumps({{"out": out, "after": list(ok)}}))
        """.replace("\n        ", "\n"), env=env, timeout=600))
    for name, want in MISBEHAVE.items():
        cls, msg = got["out"][name]
        if want is None:
            assert cls == "frames" and msg == [3, 3, 480, 640], (name, got["out"][name])
            continue
        assert cls == want[0] and want[1] in msg, (name, got["out"][name])
        if want[0] == "PluginError":
            assert f"decoder `{name}`" in msg, (name, msg)
    assert got["after"] == [1, 3, 480, 640]


def test_u_and_v_pitches_that_differ_without_a_gpu(misbehave, so100):
    """F-240 review: I420 pitches (640, 640, 320) with the V plane's last byte before an unreadable page. Both converters read U
    and V with one pitch, so on the CPU (no GPU) V read with U's pitch ran into the page and the process died (signal 11). The
    picture is refused before a byte is read: the process exits 1 with the decoder named, never by a signal."""
    r = _py(f"""
        import sys
        import omxcore.robot as robot
        with robot.open({str(so100)!r}) as ds:
            try:
                ds.decode([(3, 0.5), (3, 2.0)], camera={CAM!r}, decoder="bad_vpitch")
            except robot.OmxError as e:
                print(type(e).__name__, e, file=sys.stderr)
                sys.exit(1)
        print("frames came back")
        """.replace("\n        ", "\n"), env={"OMXCORE_PLUGIN_PATH": str(misbehave), "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 1, (r.returncode, r.stdout[-2000:] + r.stderr[-2000:])
    assert "PluginError OMX_E_PLUGIN: decoder `bad_vpitch` returned U and V planes of different pitches (640, 320): refused" in r.stderr, r.stderr


def test_auto_skips_a_decoder_that_cannot_open(dav1d, misbehave, so100):
    """D-W240-8: libdav1d missing (OMX_DAV1D_LIB names no file) and no GPU: "auto" skips dav1d, whose session does not open, for the
    next registered decoder of the codec (bad_big, the first of the misbehave library on the path after dav1d's folder); with
    dav1d the only one, the error is dav1d's own (what is missing), at open."""
    mp4 = sorted((so100 / "videos" / CAM).rglob("*.mp4"))[0]
    code = f"""
        import json
        from omxcore.robot import _lib, errors
        try:
            out = ["opened", _lib.Video({str(mp4)!r}, decoder="auto").decoder]
        except errors.OmxError as e:
            out = [type(e).__name__, str(e)]
        print(json.dumps(out))
        """.replace("\n        ", "\n")
    env = {"CUDA_VISIBLE_DEVICES": "", "OMX_DAV1D_LIB": "/nonexistent/libdav1d.so.7"}
    both = _last_json(_py(code, env=dict(env, OMXCORE_PLUGIN_PATH=os.pathsep.join([str(dav1d.parent), str(misbehave)]))))
    assert both == ["opened", "bad_big"], both
    alone = _last_json(_py(code, env=dict(env, OMXCORE_PLUGIN_PATH=str(dav1d.parent))))
    assert alone[0] == "UnsupportedError" and "decoder `dav1d`: open failed: libdav1d could not be loaded (/nonexistent/libdav1d.so.7)" \
        in alone[1], alone
    ok = _last_json(_py(code, env={"CUDA_VISIBLE_DEVICES": "", "OMXCORE_PLUGIN_PATH": os.pathsep.join([str(dav1d.parent), str(misbehave)])}))
    assert ok == ["opened", "dav1d"], ok                                   # the control: with libdav1d, dav1d is first


def test_decoder_statuses_the_engine_owns_are_plugin_errors(misbehave, so100):
    """A decoder returning one of the engine's own codes (OMX_E_BUDGET, OMX_E_MISMATCH) is refused as OMX_E_PLUGIN: a BudgetError
    would promise budget numbers the plugin never set. OMX_MISBEHAVE_STATUS sets bad_fail's code."""
    out = {}
    for code, name in ((-9, "OMX_E_BUDGET"), (-10, "OMX_E_MISMATCH")):
        out[name] = _last_json(_py(f"""
            import json
            import omxcore.robot as robot
            with robot.open({str(so100)!r}) as ds:
                try:
                    ds.decode([(3, 0.5)], camera={CAM!r}, decoder="bad_fail", device="cpu")
                    r = None
                except robot.OmxError as e:
                    r = [type(e).__name__, str(e)]
            print(json.dumps(r))
            """.replace("\n            ", "\n"), env={"OMXCORE_PLUGIN_PATH": str(misbehave), "OMX_MISBEHAVE_STATUS": str(code)}))
    for name, got in out.items():
        assert got is not None and got[0] == "PluginError", (name, got)
        assert f"decoder `bad_fail`: send failed with {name}, a code outside the decoder contract: the misbehaving decoder failed " \
            "on purpose" in got[1], (name, got)


def _small_av1(path, w=96, h=64, n=12, full=False):
    """A short AV1 MP4 from libaom (PyAV, the default environment); `full`: full-range BT.601, as libaom writes it."""
    av = pytest.importorskip("av")
    with av.open(str(path), "w", format="mp4") as c:
        s = c.add_stream("libaom-av1", rate=30)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = {"cpu-used": "8", "g": "6"}
        if full:
            s.codec_context.color_range = av.video.reformatter.ColorRange.JPEG
            s.codec_context.colorspace = av.video.reformatter.Colorspace.ITU601
        for i in range(n):
            img = np.zeros((h, w, 3), np.uint8)
            img[..., 0] = (np.arange(w) * 255 // w)[None]
            img[..., 1] = (np.arange(h) * 255 // h)[:, None]
            img[..., 2] = (i * 20) % 256
            f = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
            if full:
                f.color_range = s.codec_context.color_range
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return path


def test_dav1d_prints_nothing_on_a_corrupt_stream(dav1d, tmp_path):
    """F-240 review: libdav1d logs to stderr by default ("Unknown OBU type 12", "Error parsing sequence header"); the plugin
    turns its logger off, so a corrupt stream is the call's error and nothing is printed. The av1C sequence header and the
    first sample's bytes are overwritten (seeded), each file decoded through dav1d with the GPU hidden, in one subprocess."""
    src = _small_av1(tmp_path / "ok.mp4").read_bytes()
    i = src.index(b"av1C")
    cfg0, cfgend = i + 8, i - 4 + int.from_bytes(src[i - 4:i], "big")
    j = src.index(b"mdat") + 4
    files = []
    for k in range(24):
        b = bytearray(src)
        r = np.random.default_rng(k)
        if k % 2 == 0:                                                # the sequence header in av1C
            for _ in range(1 + k % 4):
                b[int(r.integers(cfg0, cfgend))] = int(r.integers(256))
        else:                                                         # the first sample's OBUs: reserved / unknown types
            b[j:j + 24] = bytes([0x62, 0x05]) + bytes(r.integers(0, 256, 22, dtype=np.uint8))
        f = tmp_path / f"bad{k}.mp4"
        f.write_bytes(bytes(b))
        files.append(str(f))
    r = _py(f"""
        import json
        from omxcore.robot import _lib, errors
        out = []
        for p in {files!r}:
            try:
                _lib.Video(p, decoder="dav1d").frames([0.0, 0.2])
                out.append("frames")
            except errors.OmxError as e:
                out.append(type(e).__name__)
        print(json.dumps(out))
        """.replace("\n        ", "\n"), env={"CUDA_VISIBLE_DEVICES": "", "OMXCORE_PLUGIN_PATH": str(dav1d.parent)})
    got = _last_json(r)
    assert r.stderr == "", r.stderr[-3000:]
    assert len(got) == len(files) and got.count("frames") < len(files), got           # some streams are refused, none print


def test_a_cpu_loader_over_a_plugins_file_and_nvdecs(dav1d, tmp_path):
    """One batch over an AV1 file (dav1d, on the CPU) and an H.264 one (no CPU decoder for it: NVDEC): each file's frames, as the GPU loader
    gives them. NVDEC must not write into host memory (F-282 review)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from omxcore.robot import _lib
    from test_f248_codecs import _encode_mp4, _lerobot_dataset
    if not _lib.nvdec_available():
        pytest.skip("no NVDEC on this machine")
    root, first = _lerobot_dataset(tmp_path, "libx264", "avc1", "h264")
    first.unlink()
    _encode_mp4(first, "libsvtav1", n=10, w=160, h=144, fps=10, gop=10, codec_tag=None, options={"preset": "10", "crf": "20"})
    _encode_mp4(first.with_name("file-001.mp4"), "libx264", n=10, w=160, h=144, fps=10, gop=10, codec_tag="avc1")
    at = next((root / "meta" / "episodes").rglob("*.parquet"))
    t, cam = pq.read_table(at), "videos/observation.images.top/"
    for name, values in (("file_index", [0, 1]), ("from_timestamp", [0.0, 0.0]), ("to_timestamp", [1.0, 1.0])):
        k = t.schema.get_field_index(cam + name)
        t = t.set_column(k, cam + name, pa.array(values, type=t.schema.field(k).type))
    pq.write_table(t, at)
    got = _last_json(_py(f"""
        import json, numpy as np
        import omxcore.robot as robot
        out = {{}}
        with robot.open({str(root)!r}) as ds:
            for dev in ("cpu", "gpu"):
                with ds.loader(batch_size=20, device=dev, output="numpy", prefetch=0) as ldr:
                    out[dev] = np.asarray(ldr.next()["frames"]).reshape(20, -1).copy()
        d = np.abs(out["cpu"] - out["gpu"]).max(axis=1)
        print(json.dumps({{"worst": float(d.max()), "std": float(out["cpu"].std())}}))
        """.replace("\n        ", "\n"), env={"OMXCORE_PLUGIN_PATH": str(dav1d.parent)}))
    assert got["worst"] < 1.1 / 255 and got["std"] > 0.01, got


def test_a_cpu_loader_on_a_plugin_leaves_the_gpu_alone(dav1d, so100):
    """A CPU loader whose files a plugin decodes, named or "auto": no CUDA context is made in the process (hundreds of MB of the GPU's
    memory), and the GPU's budget is not read (F-282 review)."""
    if shutil.which("nvidia-smi") is None:
        pytest.skip("no NVIDIA GPU")
    got = _last_json(_py(f"""
        import ctypes, json, numpy as np
        import omxcore.robot as robot
        cuda = ctypes.CDLL("libcuda.so.1")
        def active():
            flags, on = ctypes.c_uint(), ctypes.c_int()
            assert cuda.cuInit(0) == 0 and cuda.cuDevicePrimaryCtxGetState(0, ctypes.byref(flags), ctypes.byref(on)) == 0
            return on.value
        out = {{}}
        with robot.open({str(so100)!r}) as ds:
            for name in ("dav1d", "auto"):
                with ds.loader(batch_size=4, device="cpu", output="numpy", prefetch=0, decoder=name, gpu_budget=1 << 30) as ldr:
                    out[name] = [float(np.asarray(next(v for k, v in ldr.next().items() if np.asarray(v).ndim >= 4)).std()), active()]
        print(json.dumps(out))
        """.replace("\n        ", "\n"), env={"OMXCORE_PLUGIN_PATH": str(dav1d.parent), "MXFRAME_GPU_MEM_BUDGET": "bogus"}))
    assert all(std > 0.01 and on == 0 for std, on in got.values()), got
