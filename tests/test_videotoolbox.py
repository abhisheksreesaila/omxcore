"""F-253: plugins/videotoolbox, the Mac's media engine behind the engine's decoder contract (macOS only: skipped elsewhere).

H.264, HEVC and AV1 decoding is bit-exact, so PyAV's planes are the reference: every frame must be those planes converted with the matrix and
range the stream states (tests/test_f248_codecs.py, `_planes_to_rgb`), whichever of the two conversions ran (the GPU's or the CPU's).
"""
import ctypes as C
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

if sys.platform != "darwin":
    pytest.skip("VideoToolbox is macOS only", allow_module_level=True)

from test_f248_codecs import _encode_mp4, _planes_to_rgb

ROOT = Path(__file__).resolve().parent.parent
CODECS = [("libx264", "avc1"), ("libx265", "hvc1"), ("libsvtav1", None)]


@pytest.fixture(scope="module")
def lib():
    r = subprocess.run(["bash", str(ROOT / "plugins/videotoolbox/build.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    from omxcore.robot import _lib
    return _lib


def off(got, ref):
    """The largest difference to the reference, in levels: a truncated value is less than one below it."""
    return np.abs(got.transpose(0, 2, 3, 1).astype(np.float64) - ref).max()


@pytest.mark.parametrize("name, tag", CODECS)
@pytest.mark.parametrize("bt709, full", [(False, False), (True, False), (False, True), (True, True)])
def test_frames_are_the_streams_own(lib, tmp_path, name, tag, bt709, full):
    """Cropped 164x148 pictures, reordered (B-frames), several runs: dense, sparse, backwards and repeated times."""
    opts = {} if tag else {"preset": "10", "crf": "20", "svtav1-params": f"lp=2:matrix-coefficients={1 if bt709 else 2}:color-range={int(full)}"}
    mp4 = _encode_mp4(tmp_path / "a.mp4", name, n=40, w=164, h=148, fps=10, gop=8, codec_tag=tag, bt709=bt709, full_range=full, options=opts,
                      pix_fmt="yuvj420p" if full and tag else "yuv420p")
    dense = [i / 10 for i in range(40)]
    ref = _planes_to_rgb(mp4, dense, bt709, full)
    v = lib.Video(mp4, decoder="videotoolbox")
    assert v.decoder == "videotoolbox" and (v.width, v.height) == (164, 148)
    assert off(v.frames(dense), ref) < 1.01
    for pick in ([39, 0, 17, 17, 3], [5], list(range(39, -1, -3))):
        assert off(v.frames([dense[i] for i in pick]), ref[pick]) < 1.01, pick
    v.close()


@pytest.mark.parametrize("name, tag", [("libx264", "avc3"), ("libx265", "hev1")])
def test_parameter_sets_in_band(lib, tmp_path, name, tag):
    mp4 = _encode_mp4(tmp_path / "a.mp4", name, n=16, w=128, h=96, fps=10, gop=8, codec_tag=tag, bt709=True)
    t = [0.0, 0.9, 1.5]
    assert off(lib.Video(mp4, decoder="videotoolbox").frames(t), _planes_to_rgb(mp4, t, True, False)) < 1.01


def test_auto_picks_it_on_a_mac(lib, tmp_path):
    mp4 = _encode_mp4(tmp_path / "a.mp4", "libx264", n=4, codec_tag="avc1")
    assert lib.Video(mp4, decoder="auto").decoder == "videotoolbox"


def test_a_damaged_packet_is_an_error_and_the_session_goes_on(lib, tmp_path):
    """The second run's keyframe is overwritten: its frames are refused, the first run's still come, before and after."""
    import av
    mp4 = _encode_mp4(tmp_path / "a.mp4", "libx264", n=24, fps=10, gop=8, bframes=0, codec_tag="avc1")
    with av.open(str(mp4)) as c:
        key = [p for p in c.demux(video=0) if p.size and p.is_keyframe][1]
        at, size = key.pos, key.size
    ref = _planes_to_rgb(mp4, [0.0, 0.5], False, False)
    b = bytearray(mp4.read_bytes())
    b[at + 4:at + size] = bytes([0x65]) + bytes((i * 37 + 11) % 256 for i in range(size - 5))      # the length stays right
    mp4.write_bytes(b)
    v = lib.Video(mp4, decoder="videotoolbox")
    for _ in range(3):
        assert off(v.frames([0.0, 0.5]), ref) < 1.01
        try:
            v.frames([0.8, 1.2])                         # an error, or a concealed picture: the media engine decides
        except lib.EngineError as e:
            assert "videotoolbox" in str(e), e
    v.close()


def test_twelve_files_from_four_threads(lib, tmp_path):
    mp4 = _encode_mp4(tmp_path / "a.mp4", "libx265", n=32, fps=10, gop=8, codec_tag="hvc1")
    t = [i / 10 for i in range(32)]
    ref = _planes_to_rgb(mp4, t, False, False)
    bad = []

    def work():
        try:
            for _ in range(3):
                with lib.Video(mp4, decoder="videotoolbox") as v:
                    if off(v.frames(t), ref) >= 1.01:
                        bad.append("frames differ")
        except Exception as e:
            bad.append(repr(e))
    ts = [threading.Thread(target=work) for _ in range(4)]
    [x.start() for x in ts]
    [x.join() for x in ts]
    assert not bad, bad


def test_memory_does_not_grow(lib, tmp_path):
    """200 opens and decodes: the pictures and sessions are given back (peak memory, so it is taken after a warm-up)."""
    import resource
    mp4 = _encode_mp4(tmp_path / "a.mp4", "libx264", n=16, w=640, h=480, fps=10, gop=8, codec_tag="avc1")
    peak = []
    for k in range(200):
        with lib.Video(mp4, decoder="videotoolbox") as v:
            v.frames([0.0, 1.5])
        if k in (60, 199):
            peak.append(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    assert peak[1] - peak[0] < 60, peak


def test_an_av1_file_whose_box_holds_no_header(lib, tmp_path):
    """av1C may leave the sequence header out: the session starts with the first keyframe's."""
    from test_f248_codecs import _find_top, _rebuild_mp4_with_moov, _replace_in_moov
    mp4 = _encode_mp4(tmp_path / "a.mp4", "libsvtav1", n=16, w=128, h=96, fps=10, gop=8, options={"preset": "10"})
    t = [0.0, 1.5, 0.4]
    ref = _planes_to_rgb(mp4, t, False, False)
    b = mp4.read_bytes()
    at, size = _find_top(b)[b"moov"]
    moov = b[at:at + size]
    i = moov.index(b"av1C") - 4
    head = moov[i + 8:i + 12]
    kinds = [b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"av01", b"av1C"]
    mp4.write_bytes(_rebuild_mp4_with_moov(b, _replace_in_moov(moov, kinds, (12).to_bytes(4, "big") + b"av1C" + head)))
    assert off(lib.Video(mp4, decoder="videotoolbox").frames(t), ref) < 1.01


def test_a_dataset_and_its_loader_on_a_mac(lib):
    """The product's own calls: frames come to the host, batches say where they are, nothing claims to be CUDA."""
    import omxcore.robot as robot
    from omxcore.robot import hub
    try:
        hub.resolve("lerobot/svla_so100_pickplace", download_missing=False)
    except Exception:
        pytest.skip("LeRobot SO-100 pick-place is not in the Hugging Face cache")
    ds = robot.open("lerobot/svla_so100_pickplace")
    px = ds.decode(3, [0.0, 0.5])
    assert ds.device == "metal:0" and px.device == "cpu" and px.numpy().shape == (2, 3, 480, 640) and px.numpy().std() > 1
    with pytest.raises(robot.ArgError, match="on a Mac"):
        ds.decode(3, [0.0], device="cuda")
    rows = {}
    for dev in ("auto", "gpu"):                      # auto is the CPU for a loader on a Mac: faster there (F-282)
        with ds.loader(batch_size=4, episodes=[3], resize=(96, 128), device=dev, output="tensor") as ldr:
            t = ldr.next()["frames"]
            rows[dev] = t.numpy()
            assert ldr.device == t.device == ("metal:0" if dev == "gpu" else "cpu")
            if t.on_gpu:
                with pytest.raises(BufferError, match="use .numpy"):
                    np.from_dlpack(t)
                assert not hasattr(t, "__cuda_array_interface__")
    assert np.abs(rows["auto"] - rows["gpu"]).max() < 1.1 / 255      # a value truncated one level apart, at most


class _Picture(C.Structure):
    _fields_ = [("width", C.c_int64), ("height", C.c_int64), ("on_device", C.c_int32), ("device_id", C.c_int64), ("plane", C.c_void_p * 3),
                ("pitch", C.c_int64 * 3), ("layout", C.c_int32), ("pts", C.c_int64)]


class _Decoder(C.Structure):
    _fields_ = [("size", C.c_int64), ("abi", C.c_int32), ("kind", C.c_int32), ("name", C.c_char_p), ("version", C.c_char_p), ("caps", C.c_uint64),
                ("self", C.c_void_p), ("last_error", C.CFUNCTYPE(C.c_char_p, C.c_void_p)), ("codecs", C.c_char_p),
                ("open", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_char_p, C.c_char_p, C.c_int64, C.c_int64, C.c_int64, C.c_int64, C.POINTER(C.c_void_p))),
                ("send", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_void_p, C.c_char_p, C.c_int64, C.c_int64, C.c_int32)),
                ("receive", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_void_p, C.POINTER(_Picture))),
                ("flush", C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_void_p)), ("close", C.CFUNCTYPE(None, C.c_void_p, C.c_void_p))]


def test_packets_may_run_ahead_of_the_pictures(lib, tmp_path):
    """The plugin's own table: when no picture has come by the time 16 packets are out, the next send waits and goes through, and every
    picture is kept. Nothing is received here until the end, so how fast the Mac decodes does not matter."""
    import av
    mp4 = _encode_mp4(tmp_path / "a.mp4", "libx264", n=24, fps=10, gop=24, codec_tag="avc1")
    with av.open(str(mp4)) as c:
        st = c.streams.video[0]
        config, w, h = bytes(st.codec_context.extradata), st.width, st.height
        packets = [(bytes(p), p.pts, p.is_keyframe) for p in c.demux(st) if p.size]
    so = C.CDLL(str(ROOT / "plugins/videotoolbox/build/libomx_videotoolbox.dylib"))
    so.omx_plugin_entry.restype = C.POINTER(C.POINTER(_Decoder))
    n = C.c_int64()
    d = so.omx_plugin_entry(1, C.byref(n))[0].contents
    ses = C.c_void_p()
    assert n.value == 1 and d.open(d.self, b"avc1", config, len(config), w, h, -1, C.byref(ses)) == 0
    for data, pts, key in packets:
        assert d.send(d.self, ses, data, len(data), pts, int(key)) == 0, d.last_error(d.self)
    assert d.flush(d.self, ses) == 0
    got, pic = [], _Picture()
    while d.receive(d.self, ses, C.byref(pic)) == 0:
        got.append(pic.pts)
    d.close(d.self, ses)
    assert sorted(got) == sorted(p[1] for p in packets)


def test_a_closed_session_is_taken_over(lib, tmp_path):
    """The next stream of the same codec and size gets the closed session (its frames its own), another size a new one, and a session whose
    stream failed is not kept."""
    import av

    def stream(name, **kw):
        mp4 = _encode_mp4(tmp_path / name, "libx264", n=8, fps=10, gop=8, codec_tag="avc1", **kw)
        with av.open(str(mp4)) as c:
            st = c.streams.video[0]
            return bytes(st.codec_context.extradata), st.width, st.height, [(bytes(p), p.pts, p.is_keyframe) for p in c.demux(st) if p.size]

    so = C.CDLL(str(ROOT / "plugins/videotoolbox/build/libomx_videotoolbox.dylib"))
    so.omx_plugin_entry.restype = C.POINTER(C.POINTER(_Decoder))
    d = so.omx_plugin_entry(1, C.byref(C.c_int64()))[0].contents

    def opened(m):
        ses = C.c_void_p()
        assert d.open(d.self, b"avc1", m[0], len(m[0]), m[1], m[2], -1, C.byref(ses)) == 0, d.last_error(d.self)
        return ses

    def pictures(m, ses):
        pic, got = _Picture(), []
        for data, pts, key in m[3]:
            assert d.send(d.self, ses, data, len(data), pts, int(key)) == 0, d.last_error(d.self)
        assert d.flush(d.self, ses) == 0
        while d.receive(d.self, ses, C.byref(pic)) == 0:
            got.append((pic.pts, C.string_at(pic.plane[0], pic.width)))
        return sorted(got)

    a, b, other = stream("a.mp4", w=176, h=112), stream("b.mp4", w=176, h=112, bt709=True), stream("c.mp4", w=320, h=240)
    fresh = opened(b)
    want = pictures(b, fresh)
    one = opened(a)
    pictures(a, one)
    d.close(d.self, one)
    big = opened(other)
    assert big.value != one.value
    again = opened(b)
    assert again.value == one.value, "the closed session was not taken over"
    assert pictures(b, again) == want
    assert d.send(d.self, again, b"\x00\x00\x00\x04\x65\xff\xff\xff", 8, 0, 1) != 0 or d.flush(d.self, again) != 0 or \
        d.receive(d.self, again, C.byref(_Picture())) < 0
    d.close(d.self, again)
    after = opened(b)
    assert pictures(b, after) == want
    for s in (after, big, fresh):
        d.close(d.self, s)


def test_large_pictures_fill_the_session(lib, tmp_path):
    """Packets go in faster than such pictures come out: send waits for room, and the pictures that came meanwhile are kept."""
    mp4 = _encode_mp4(tmp_path / "a.mp4", "libx264", n=48, w=2560, h=1440, fps=10, gop=48, codec_tag="avc1", bt709=True)
    t = [0.0, 1.7, 4.7]
    ref = _planes_to_rgb(mp4, t, True, False)
    for _ in range(3):
        v = lib.Video(mp4, decoder="videotoolbox")
        assert off(v.frames(t), ref) < 1.01
        v.close()


def test_a_batch_on_metal_is_no_cuda_tensor(lib, tmp_path):
    """DLPack consumers ask for the device first: they must hear Metal (8), not CUDA (2)."""
    mp4 = _encode_mp4(tmp_path / "a.mp4", "libx264", n=4, codec_tag="avc1")
    from omxcore.robot.pixels import Frames
    f = Frames(lib.Video(mp4, decoder="videotoolbox").frames_device([0.0]))
    assert f.__dlpack_device__() == (8, 0)
    with pytest.raises(BufferError):
        f.__dlpack__()
