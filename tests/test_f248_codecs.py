"""F-248: H.264 (avc1/avc3/avcC) and HEVC (hvc1/hev1/hvcC) on NVDEC behind the video decoder contract.

Tests tiny synthetic H.264 and HEVC MP4 clips (B-frames / ctts composition offsets, open-GOP CRA + RASL frames,
non-16/64-aligned crop dimensions, BT.709 / full-range VUI, LeRobot v3 dataset decode, and malformed avcC/hvcC/NAL
boxes) single-threaded against PyAV.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

av = pytest.importorskip("av")

import omxcore.robot as robot
from omxcore.robot import _lib, errors, plugins

ROOT = Path(__file__).resolve().parent.parent


def _make_pattern_frame(k: int, w: int, h: int) -> np.ndarray:
    """Smoothly varying RGB test pattern so lossy H.264/HEVC quantization stays crisp and distinct per frame."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = ((xx * 2 + k * 11) & 0xFF).astype(np.uint8)
    img[..., 1] = ((yy * 3 + k * 7) & 0xFF).astype(np.uint8)
    img[..., 2] = (((xx + yy) + k * 17) & 0xFF).astype(np.uint8)
    cx = (20 + k * 5) % max(w - 16, 1)
    cy = (14 + k * 3) % max(h - 16, 1)
    img[cy : cy + 14, cx : cx + 14] = (240, 220, 40)
    return img


def _encode_mp4(
    path: Path,
    codec_name: str,
    *,
    n: int = 24,
    w: int = 128,
    h: int = 96,
    fps: int = 12,
    gop: int = 8,
    bframes: int = 3,
    codec_tag: str | None = None,
    pix_fmt: str = "yuv420p",
    options: dict[str, str] | None = None,
    bt709: bool = False,
    full_range: bool = False,
) -> Path:
    opts = dict(options or {})
    if codec_name == "libx264":
        opts.setdefault("crf", "12")
        opts.setdefault("preset", "ultrafast" if bframes == 0 else "veryfast")
        opts["bf"] = str(bframes)                        # FFmpeg's names: x264's own (keyint, bframes) are ignored here, one keyframe a file
        opts["g"] = str(gop)
        opts["keyint_min"] = str(gop)
        if bt709 or full_range:
            params = []
            if bt709:
                params += ["colormatrix=bt709", "colorprim=bt709", "transfer=bt709"]
            if full_range:
                params.append("fullrange=on")
            opts["x264-params"] = ":".join(params)
    elif codec_name == "libx265":
        x265 = [f"keyint={gop}", f"min-keyint={gop}", f"bframes={bframes}", "log-level=error"]
        if bt709:
            x265 += ["colormatrix=bt709", "colorprim=bt709", "transfer=bt709"]
        if full_range:
            x265.append("range=full")
        if "x265-params" in opts:
            x265.append(opts.pop("x265-params"))
        opts.setdefault("crf", "12")
        opts.setdefault("preset", "ultrafast" if bframes == 0 else "superfast")
        opts["x265-params"] = ":".join(x265)

    with av.open(str(path), "w", format="mp4") as c:
        s = c.add_stream(codec_name, rate=fps)
        s.width = w
        s.height = h
        s.pix_fmt = pix_fmt
        if codec_tag is not None:
            s.codec_context.codec_tag = codec_tag
        if bt709:
            s.codec_context.colorspace = 1
            s.codec_context.color_primaries = 1
            s.codec_context.color_trc = 1
        if full_range:
            s.codec_context.color_range = 2
        s.codec_context.options = opts
        for k in range(n):
            vf = av.VideoFrame.from_ndarray(_make_pattern_frame(k, w, h), format="rgb24")
            if bt709:
                vf.colorspace = 1
            if full_range:
                vf.color_range = 2
            vf = vf.reformat(width=w, height=h, format=pix_fmt, dst_colorspace=1 if bt709 else None,
                             dst_color_range=2 if full_range else 1)
            for pkt in s.encode(vf):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
    with av.open(str(path)) as c:
        keys = [p.pts for p in c.demux(video=0) if p.size and p.is_keyframe]
    assert codec_name not in ("libx264", "libx265") or len(keys) >= min(n // gop, 2), f"{codec_name}: {len(keys)} keyframes in {n} frames, asked for one in {gop}"
    return path


def _pyav_frames(path: Path, times: list[float]) -> np.ndarray:
    """Decode all frames of tiny clip with PyAV in presentation order and match each requested timestamp."""
    frames: list[tuple[float, np.ndarray]] = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        for f in c.decode(s):
            frames.append((float(f.pts) * tb, f.to_ndarray(format="rgb24")))
    frames.sort(key=lambda item: item[0])
    out = []
    for t in times:
        chosen = frames[0][1]
        for ft, arr in frames:
            if ft <= t + 1e-6:
                chosen = arr
            else:
                break
        out.append(chosen)
    return np.stack(out)  # (N, H, W, 3)


def _planes_to_rgb(path: Path, times: list[float], bt709: bool, full_range: bool) -> np.ndarray:
    """PyAV's decoded planes converted here, from the standard's luma coefficients (H.273): PyAV 15's own rgb24 ignores the matrix a
    stream states (it converts everything as BT.601), PyAV 17's does not."""
    kr, kb = (0.2126, 0.0722) if bt709 else (0.299, 0.114)
    kg = 1 - kr - kb
    out = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        frames = sorted(c.decode(s), key=lambda f: f.pts)
        for t in times:
            f = [f for f in frames if float(f.pts * s.time_base) <= t + 1e-6][-1]
            y, u, v = (np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:p.height, :p.width].astype(np.float64) for p in f.planes)
            u, v = (x.repeat(2, 0).repeat(2, 1)[:f.height, :f.width] - 128 for x in (u, v))
            if not full_range:
                y, u, v = (y - 16) * 255 / 219, u * 255 / 224, v * 255 / 224
            r = y + 2 * (1 - kr) * v
            b = y + 2 * (1 - kb) * u
            out.append(np.stack([r, (y - kr * r - kb * b) / kg, b], -1).clip(0, 255))
    return np.stack(out)


def _mad(got_nchw: np.ndarray, ref_nhwc: np.ndarray) -> np.ndarray:
    got_nhwc = got_nchw.transpose(0, 2, 3, 1).astype(np.float32)
    return np.abs(got_nhwc - ref_nhwc.astype(np.float32)).mean(axis=(1, 2, 3))


def test_nvdec_plugin_advertises_h264_and_hevc():
    decs = {p.name: p for p in plugins.list("decoder")}
    assert "nvdec" in decs
    assert decs["nvdec"].facts["codecs"] == "av01,avc1,avc3,hvc1,hev1"


@pytest.mark.parametrize(
    "codec_name,tag,open_gop",
    [
        ("libx264", "avc1", False),
        ("libx265", "hvc1", False),
        ("libx265", "hev1", True),
    ],
)
def test_h264_and_hevc_bframes_and_seeks_equal_pyav(tmp_path: Path, codec_name: str, tag: str, open_gop: bool):
    if not _lib.nvdec_available():
        pytest.skip("NVDEC not available on this machine")

    extra = {"x265-params": "open-gop=1"} if open_gop else ({"x265-params": "no-open-gop=1"} if codec_name == "libx265" else {})
    mp4 = _encode_mp4(tmp_path / f"clip_{tag}.mp4", codec_name, n=24, w=160, h=144, fps=12, gop=8, bframes=3,
                      codec_tag=tag, options=extra)

    # Confirm B-frames / out-of-order PTS actually occurred in the encoded MP4
    with av.open(str(mp4)) as c:
        s = c.streams.video[0]
        pts_list = [p.pts for p in c.demux(s) if p.size > 0]
        assert any(pts_list[i] < pts_list[i - 1] for i in range(1, len(pts_list))), "expected B-frame PTS reordering"

    dense_times = [k / 12.0 for k in range(24)]
    with _lib.Video(mp4, decoder="auto") as v:
        assert v.decoder == "nvdec"
        assert (v.width, v.height) == (160, 144)
        got_dense = v.frames(dense_times)

    ref_dense = _pyav_frames(mp4, dense_times)
    mad_dense = _mad(got_dense, ref_dense)
    assert mad_dense.max() <= 3.0, f"{tag} dense max MAD {mad_dense.max():.3f}: {mad_dense}"

    # Out-of-order multi-GOP seeks + repeats + GOP boundary B-frames & reference P-frames
    sparse_times = [19 / 12.0, 1 / 12.0, 9 / 12.0, 8 / 12.0, 4 / 12.0, 19 / 12.0, 0.0, 23 / 12.0]
    with _lib.Video(mp4, decoder="nvdec") as v:
        got_sparse = v.frames(sparse_times)

    ref_sparse = _pyav_frames(mp4, sparse_times)
    mad_sparse = _mad(got_sparse, ref_sparse)
    assert mad_sparse.max() <= 3.0, f"{tag} sparse max MAD {mad_sparse.max():.3f}: {mad_sparse}"
    assert np.array_equal(got_sparse[0], got_sparse[5])


@pytest.mark.parametrize("codec_name,tag", [("libx264", "avc1"), ("libx265", "hvc1")])
@pytest.mark.parametrize("bt709,full_range", [(True, True), (True, False), (False, True), (False, False)])
def test_cropped_dimensions_and_colour(tmp_path: Path, codec_name: str, tag: str, bt709: bool, full_range: bool):
    """164x148 requires macroblock/CTU cropping (176x160 in H.264, 192x192 in HEVC); the matrix and range the stream states (read by
    the engine, video/h26x.mojo) decide the conversion."""
    if not _lib.nvdec_available():
        pytest.skip("NVDEC not available on this machine")

    mp4 = _encode_mp4(
        tmp_path / f"crop_bt709_{tag}.mp4",
        codec_name,
        n=16,
        w=164,
        h=148,
        fps=10,
        gop=8,
        bframes=2,
        codec_tag=tag,
        pix_fmt="yuvj420p" if full_range else "yuv420p",
        bt709=bt709,
        full_range=full_range,
    )
    times = [0.0, 0.3, 0.7, 1.1, 1.5]
    with _lib.Video(mp4, decoder="nvdec") as v:
        assert (v.width, v.height) == (164, 148)
        got = v.frames(times)
    ref = _planes_to_rgb(mp4, times, bt709, full_range)
    assert got.shape == (len(times), 3, 148, 164)
    mad = _mad(got, ref)
    assert mad.max() <= 1.0, f"{tag} cropped, BT.709 {bt709}, full range {full_range}: MAD {mad}"


def _lerobot_dataset(tmp_path: Path, codec_name: str, tag: str, info_codec: str, drop=()) -> tuple[Path, Path]:
    """A two-episode LeRobot v3 dataset over one H.264 / HEVC camera MP4; `drop`: episodes columns left out. Returns (folder, mp4)."""
    ds_dir = tmp_path / f"ds_{info_codec}"
    (ds_dir / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (ds_dir / "data" / "chunk-000").mkdir(parents=True)
    (ds_dir / "videos" / "observation.images.top" / "chunk-000").mkdir(parents=True)

    mp4 = ds_dir / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4"
    _encode_mp4(mp4, codec_name, n=20, w=160, h=144, fps=10, gop=10, bframes=2, codec_tag=tag)

    info = {
        "codebase_version": "v3.0",
        "robot_type": "aloha",
        "total_episodes": 2,
        "total_frames": 20,
        "total_tasks": 1,
        "fps": 10,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [4]},
            "action": {"dtype": "float32", "shape": [4]},
            "observation.images.top": {
                "dtype": "video",
                "shape": [144, 160, 3],
                "names": ["height", "width", "channels"],
                "info": {"video.fps": 10.0, "video.codec": info_codec, "video.pix_fmt": "yuv420p"},
            },
        },
    }
    (ds_dir / "meta" / "info.json").write_text(json.dumps(info))

    tasks_tbl = pa.table({"task_index": pa.array([0], type=pa.int64()), "__index_level_0__": ["pick cube"]})
    pq.write_table(tasks_tbl, ds_dir / "meta" / "tasks.parquet")

    ep_tbl = pa.table({
        "episode_index": pa.array([0, 1], type=pa.int64()),
        "length": pa.array([10, 10], type=pa.int64()),
        "tasks": pa.array([["pick cube"], ["pick cube"]], type=pa.list_(pa.string())),
        "data/chunk_index": pa.array([0, 0], type=pa.int64()),
        "data/file_index": pa.array([0, 0], type=pa.int64()),
        "dataset_from_index": pa.array([0, 10], type=pa.int64()),
        "dataset_to_index": pa.array([10, 20], type=pa.int64()),
        "videos/observation.images.top/chunk_index": pa.array([0, 0], type=pa.int64()),
        "videos/observation.images.top/file_index": pa.array([0, 0], type=pa.int64()),
        "videos/observation.images.top/from_timestamp": pa.array([0.0, 1.0], type=pa.float64()),
        "videos/observation.images.top/to_timestamp": pa.array([1.0, 2.0], type=pa.float64()),
    })
    ep_tbl = ep_tbl.drop_columns(list(drop))
    pq.write_table(ep_tbl, ds_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    f_tbl = pa.table({
        "index": pa.array(list(range(20)), type=pa.int64()),
        "episode_index": pa.array([0] * 10 + [1] * 10, type=pa.int64()),
        "frame_index": pa.array(list(range(10)) * 2, type=pa.int64()),
        "timestamp": pa.array([k / 10.0 for k in range(10)] * 2, type=pa.float64()),
        "task_index": pa.array([0] * 20, type=pa.int64()),
        "observation.state": pa.FixedSizeListArray.from_arrays(pa.array([0.1] * 80, type=pa.float32()), 4),
        "action": pa.FixedSizeListArray.from_arrays(pa.array([0.2] * 80, type=pa.float32()), 4),
    })
    pq.write_table(f_tbl, ds_dir / "data" / "chunk-000" / "file-000.parquet")

    return ds_dir, mp4


@pytest.mark.parametrize("codec_name,tag,info_codec", [("libx264", "avc1", "h264"), ("libx265", "hvc1", "hevc")])
def test_lerobot_dataset_decodes_h264_and_hevc_on_gpu(tmp_path: Path, codec_name: str, tag: str, info_codec: str):
    """End-to-end robot.open(ds).decode(...) on a LeRobot v3 dataset whose camera MP4 is H.264 or HEVC."""
    if not _lib.nvdec_available():
        pytest.skip("NVDEC not available on this machine")

    ds_dir, mp4 = _lerobot_dataset(tmp_path, codec_name, tag, info_codec)
    with robot.open(ds_dir) as ds:
        frames = ds.decode([(1, 0.2), (0, 0.5)], camera="observation.images.top", device="cuda")
        assert frames.on_gpu
        arr = frames.numpy()
    ref = _pyav_frames(mp4, [1.2, 0.5])
    assert _mad(arr, ref).max() <= 3.0


def test_an_episodes_table_without_to_timestamp_refuses_decode(tmp_path: Path):
    """F-233b review: a reader whose episodes lack `videos/<cam>/to_timestamp` opens, and the first decode that needs the episode's end
    raises a format error naming the column (Dataset._vto_err); it must never decode as if the end were 0."""
    if not _lib.nvdec_available():
        pytest.skip("NVDEC not available on this machine")
    ds_dir, _ = _lerobot_dataset(tmp_path, "libx264", "avc1", "h264", drop=["videos/observation.images.top/to_timestamp"])
    with robot.open(ds_dir) as ds:
        assert ds.episodes.num_rows == 2                               # the open itself is fine
        with pytest.raises(errors.FormatError, match="videos/observation.images.top/to_timestamp"):
            ds.decode([(1, 0.2)], camera="observation.images.top", device="cuda")


@pytest.mark.skipif(sys.platform == "darwin", reason="a Mac decodes H.264 with VideoToolbox, which CUDA_VISIBLE_DEVICES does not hide")
def test_no_gpu_h264_gives_clear_no_gpu_error(tmp_path: Path):
    mp4 = _encode_mp4(tmp_path / "cpu_refusal.mp4", "libx264", n=6, w=64, h=48, fps=10, gop=6, bframes=0, codec_tag="avc1")
    code = f"""
import json
from omxcore.robot import _lib, errors
try:
    _lib.Video({str(mp4)!r}, decoder="auto")
    print(json.dumps({{"ok": True}}))
except errors.NoGPUError as e:
    print(json.dumps({{"err": type(e).__name__, "msg": str(e), "hint": e.hint}}))
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["err"] == "NoGPUError"
    assert "avc1" in got["msg"]
    assert "avc1" in got["hint"]


# ---- Malformed avcC / hvcC / length-prefixed NAL unit tests ----------------------------------------------------------

def _box(kind: bytes, payload: bytes) -> bytes:
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


def _find_top(data: bytes) -> dict[bytes, tuple[int, int]]:
    out = {}
    i = 0
    while i + 8 <= len(data):
        n = int.from_bytes(data[i : i + 4], "big")
        if n == 1:
            n = int.from_bytes(data[i + 8 : i + 16], "big")
        elif n == 0:
            n = len(data) - i
        out[data[i + 4 : i + 8]] = (i, n)
        i += n
    return out


def _chain_moov(moov: bytes, kinds: list[bytes]) -> list[tuple[int, int]]:
    chain = [(0, int.from_bytes(moov[0:4], "big"))]
    for k in kinds:
        s, sz = chain[-1]
        i = s + 8
        if moov[s + 4 : s + 8] == b"stsd":
            i = s + 16
        elif moov[s + 4 : s + 8] in (b"avc1", b"avc3", b"hvc1", b"hev1", b"av01"):
            i = s + 86
        while i + 8 <= s + sz:
            n = int.from_bytes(moov[i : i + 4], "big")
            if moov[i + 4 : i + 8] == k:
                chain.append((i, n))
                break
            i += n
        else:
            raise KeyError(k)
    return chain


def _replace_in_moov(moov: bytes, kinds: list[bytes], new_box: bytes) -> bytes:
    chain = _chain_moov(moov, kinds)
    s, n = chain[-1]
    out = bytearray(moov[:s] + new_box + moov[s + n :])
    delta = len(new_box) - n
    for a, sz in chain[:-1]:
        out[a : a + 4] = (sz + delta).to_bytes(4, "big")
    return bytes(out)


def _rebuild_mp4_with_moov(orig: bytes, new_moov: bytes) -> bytes:
    boxes = _find_top(orig)
    ft_s, ft_n = boxes[b"ftyp"]
    md_s, md_n = boxes[b"mdat"]
    mv_s, _ = boxes[b"moov"]
    ftyp = orig[ft_s : ft_s + ft_n]
    mdat = orig[md_s : md_s + md_n]
    assert mv_s > md_s, "PyAV default MP4 writes ftyp + free/mdat + moov"
    prefix = orig[:mv_s]
    return prefix + new_moov


def test_malformed_avcc_hvcc_and_nal_lengths_raise_format_error(tmp_path: Path):
    h264_mp4 = _encode_mp4(tmp_path / "good_h264.mp4", "libx264", n=4, w=64, h=48, fps=10, gop=4, bframes=0, codec_tag="avc1")
    hevc_mp4 = _encode_mp4(tmp_path / "good_hevc.mp4", "libx265", n=4, w=64, h=48, fps=10, gop=4, bframes=0, codec_tag="hvc1")

    h264_bytes = h264_mp4.read_bytes()
    hevc_bytes = hevc_mp4.read_bytes()
    h264_moov = h264_bytes[_find_top(h264_bytes)[b"moov"][0] : sum(_find_top(h264_bytes)[b"moov"])]
    hevc_moov = hevc_bytes[_find_top(hevc_bytes)[b"moov"][0] : sum(_find_top(hevc_bytes)[b"moov"])]

    avcc_path = [b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"avc1", b"avcC"]
    hvcc_path = [b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"hvc1", b"hvcC"]

    bad_files: dict[str, bytes] = {
        "no_avcc": _rebuild_mp4_with_moov(h264_bytes, _replace_in_moov(h264_moov, avcc_path, b"")),
        "short_avcc": _rebuild_mp4_with_moov(h264_bytes, _replace_in_moov(h264_moov, avcc_path, _box(b"avcC", b"\x01\x42\x00"))),
        "avcc_ver_2": _rebuild_mp4_with_moov(
            h264_bytes, _replace_in_moov(h264_moov, avcc_path, _box(b"avcC", b"\x02\x42\x00\x1e\xff\xe1\x00\x01\x67\x01\x00\x01\x68"))
        ),
        "avcc_nal_len_3": _rebuild_mp4_with_moov(
            h264_bytes, _replace_in_moov(h264_moov, avcc_path, _box(b"avcC", b"\x01\x42\x00\x1e\xfe\xe1\x00\x01\x67\x01\x00\x01\x68"))
        ),
        "avcc_sps_overflow": _rebuild_mp4_with_moov(
            h264_bytes, _replace_in_moov(h264_moov, avcc_path, _box(b"avcC", b"\x01\x42\x00\x1e\xff\xe1\x00\xff\x67"))
        ),
        "avcc_empty_sps": _rebuild_mp4_with_moov(
            h264_bytes, _replace_in_moov(h264_moov, avcc_path, _box(b"avcC", b"\x01\x42\x00\x1e\xff\xe0\x00"))
        ),
        "no_hvcc": _rebuild_mp4_with_moov(hevc_bytes, _replace_in_moov(hevc_moov, hvcc_path, b"")),
        "short_hvcc": _rebuild_mp4_with_moov(hevc_bytes, _replace_in_moov(hevc_moov, hvcc_path, _box(b"hvcC", b"\x01" + bytes(10)))),
        "hvcc_ver_0": _rebuild_mp4_with_moov(hevc_bytes, _replace_in_moov(hevc_moov, hvcc_path, _box(b"hvcC", b"\x00" + bytes(22)))),
        "hvcc_nal_len_3": _rebuild_mp4_with_moov(
            hevc_bytes, _replace_in_moov(hevc_moov, hvcc_path, _box(b"hvcC", b"\x01" + bytes(20) + b"\x02\x00"))
        ),
        "hvcc_nal_overflow": _rebuild_mp4_with_moov(
            hevc_bytes,
            _replace_in_moov(hevc_moov, hvcc_path, _box(b"hvcC", b"\x01" + bytes(20) + b"\x03\x01\x20\x00\x01\x00\xff\x40")),
        ),
        "hvcc_empty_arrays": _rebuild_mp4_with_moov(
            hevc_bytes, _replace_in_moov(hevc_moov, hvcc_path, _box(b"hvcC", b"\x01" + bytes(20) + b"\x03\x00"))
        ),
    }

    for name, raw in bad_files.items():
        p = tmp_path / f"{name}.mp4"
        p.write_bytes(raw)
        with pytest.raises(errors.FormatError):
            _lib.Video(p, decoder="nvdec" if _lib.nvdec_available() else "auto")

    # Corrupt sample NAL unit length inside mdat (0x7FFFFFFF > sample size) must raise FormatError cleanly on decode
    if _lib.nvdec_available():
        with av.open(str(h264_mp4)) as c:
            first_pkt_pos = next(pk.pos for pk in c.demux(c.streams.video[0]) if pk.size > 0)
        corrupt_mdat = bytearray(h264_bytes)
        corrupt_mdat[first_pkt_pos : first_pkt_pos + 4] = (0x7FFFFFFF).to_bytes(4, "big")
        p_nal = tmp_path / "corrupt_nal_len.mp4"
        p_nal.write_bytes(bytes(corrupt_mdat))
        with _lib.Video(p_nal, decoder="nvdec") as v:
            with pytest.raises(errors.FormatError, match="NAL unit"):
                v.frames([0.0])


def test_avc3_and_10bit_refusal_and_cli_plugins(tmp_path: Path):
    # CLI mx robot plugins --json reports updated nvdec codecs
    mx = ROOT / "build" / "mx"
    if mx.exists():
        r = subprocess.run([str(mx), "robot", "plugins", "--kind", "decoder", "--json"], capture_output=True, text=True, check=True)
        reg = json.loads(r.stdout)
        nv = next(p for p in reg["plugins"] if p["name"] == "nvdec")
        assert nv["codecs"] == "av01,avc1,avc3,hvc1,hev1"

    if not _lib.nvdec_available():
        pytest.skip("NVDEC not available on this machine")

    # avc3 sample entry (in-band parameter sets allowed) decodes cleanly on NVDEC
    avc3_mp4 = _encode_mp4(tmp_path / "clip_avc3.mp4", "libx264", n=12, w=160, h=144, fps=12, gop=6, bframes=2, codec_tag="avc3")
    with _lib.Video(avc3_mp4, decoder="nvdec") as v:
        got = v.frames([0.0, 0.25, 0.75])
    ref = _pyav_frames(avc3_mp4, [0.0, 0.25, 0.75])
    assert _mad(got, ref).max() <= 3.0

    # 10-bit 4:2:0 HEVC raises UnsupportedError cleanly ("only 8-bit 4:2:0 video is supported")
    hevc10_mp4 = _encode_mp4(
        tmp_path / "hevc_10bit.mp4", "libx265", n=6, w=160, h=144, fps=10, gop=6, bframes=0, codec_tag="hvc1", pix_fmt="yuv420p10le"
    )
    with _lib.Video(hevc10_mp4, decoder="nvdec") as v:
        with pytest.raises(errors.UnsupportedError, match="8-bit 4:2:0"):
            v.frames([0.0])

