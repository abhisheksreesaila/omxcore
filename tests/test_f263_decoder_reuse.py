"""F-263: files past the 16 kept open take over another file's hardware decoder instead of creating one (~30 ms each).

Two cameras of different codec and size, 17 files each (one more than the decoders), every file with its own pictures, against PyAV: a picture of
another file, or a decoder used for a stream it was not made for, would show. Needs NVDEC."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

av = pytest.importorskip("av")

import omxcore.robot as robot
from omxcore.robot import _lib
import test_f248_codecs as clips

HI, LO = "observation.images.hi", "observation.images.lo"
CAMS = {HI: ("libx264", "avc1", "h264", 160, 144), LO: ("libx265", "hvc1", "hevc", 240, 176)}
FILES, N, FPS = 17, 10, 10


@pytest.fixture(scope="module")
def many(tmp_path_factory):
    if not _lib.nvdec_available():
        pytest.skip("NVDEC not available on this machine")
    root = tmp_path_factory.mktemp("f263") / "ds"
    pattern = clips._make_pattern_frame
    try:
        for cam, (codec, tag, _, w, h) in CAMS.items():
            (root / "videos" / cam / "chunk-000").mkdir(parents=True)
            for i in range(FILES):
                clips._make_pattern_frame = lambda k, w, h, i=i: pattern(k + 13 * i, w, h)
                clips._encode_mp4(root / "videos" / cam / "chunk-000" / f"file-{i:03d}.mp4", codec, n=N, w=w, h=h, fps=FPS,
                                  gop=5, bframes=2, codec_tag=tag)
    finally:
        clips._make_pattern_frame = pattern
    feats = {k: {"dtype": "float32", "shape": [4]} for k in ("observation.state", "action")}
    feats |= {k: {"dtype": "int64", "shape": [1]} for k in ("index", "episode_index", "frame_index", "task_index")}
    feats["timestamp"] = {"dtype": "float64", "shape": [1]}
    for cam, (_, _, name, w, h) in CAMS.items():
        feats[cam] = {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
                      "info": {"video.fps": float(FPS), "video.codec": name, "video.pix_fmt": "yuv420p"}}
    for d in ("meta/episodes/chunk-000", "data/chunk-000"):
        (root / d).mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "robot_type": "aloha", "total_episodes": FILES, "total_frames": FILES * N, "total_tasks": 1,
        "fps": FPS, "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4", "features": feats}))
    i64 = lambda xs: pa.array(list(xs), pa.int64())
    pq.write_table(pa.table({"task_index": i64([0]), "__index_level_0__": ["pick"]}), root / "meta" / "tasks.parquet")
    ep = {"episode_index": i64(range(FILES)), "length": i64([N] * FILES), "tasks": pa.array([["pick"]] * FILES),
          "data/chunk_index": i64([0] * FILES), "data/file_index": i64([0] * FILES),
          "dataset_from_index": i64(N * i for i in range(FILES)), "dataset_to_index": i64(N * (i + 1) for i in range(FILES))}
    for cam in CAMS:
        ep |= {f"videos/{cam}/chunk_index": i64([0] * FILES), f"videos/{cam}/file_index": i64(range(FILES)),
               f"videos/{cam}/from_timestamp": pa.array([0.0] * FILES), f"videos/{cam}/to_timestamp": pa.array([N / FPS] * FILES)}
    pq.write_table(pa.table(ep), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    rows = FILES * N
    vec = lambda x: pa.FixedSizeListArray.from_arrays(pa.array([x] * (4 * rows), pa.float32()), 4)
    pq.write_table(pa.table({
        "index": i64(range(rows)), "episode_index": i64(i // N for i in range(rows)), "frame_index": i64(i % N for i in range(rows)),
        "timestamp": pa.array([(i % N) / FPS for i in range(rows)], pa.float64()), "task_index": i64([0] * rows),
        "observation.state": vec(0.1), "action": vec(0.2)}), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def want(root, cam, rows):
    return np.concatenate([clips._pyav_frames(root / "videos" / cam / "chunk-000" / f"file-{e:03d}.mp4", [t]) for e, t in rows])


ROWS = [(e, t) for e in range(FILES) for t in (0.75, 0.15)]


def test_two_kinds_of_file_share_16_decoders(many):
    """Every file's own pictures, in every round. 17 of the first kind need 16 decoders; the first file of the second kind finds
    none it can take over, so one is destroyed and one made (17); from then on both kinds pass theirs around."""
    refs = {cam: want(many, cam, ROWS) for cam in CAMS}
    for order in ((HI, LO), (LO, HI)):
        with _lib.Dataset(many) as ds:
            made = []
            for _ in range(3):
                for cam in order:
                    got = ds.frames_at(ROWS, cam)
                    assert clips._mad(got, refs[cam]).max() <= 3.0
                    assert ds.decoders_open == 16
                    made.append(ds.decoders_made)
            # a card with E > 1 engines decodes 2E files side by side (F-269): that many of the second kind are at work at once
            assert made[0] == 16 and made[1:] == [made[1]] * 5
            assert made[1] == 17 or made[1] in (20, 22, 24, 26, 28, 30, 32)


def damage(mp4: Path):
    """Turn every H.264 slice that is not a keyframe's into filler data (type 12): the first picture decodes, the others never come out."""
    data = bytearray(mp4.read_bytes())
    at = data.index(b"mdat") + 4
    end = at - 8 + int.from_bytes(data[at - 8:at - 4], "big")
    while at < end:
        n = int.from_bytes(data[at:at + 4], "big")
        if data[at + 4] & 31 == 1:
            data[at + 4] = 12
        at += 4 + n
    assert at == end
    mp4.write_bytes(data)


def test_a_damaged_files_decoder_is_not_handed_on(many, tmp_path):
    """A batch that fails after its decoder was made: that decoder is destroyed, not given to the next file, whose pictures are right."""
    root = tmp_path / "ds"
    shutil.copytree(many, root)
    damage(root / "videos" / HI / "chunk-000" / "file-000.mp4")
    good = [r for r in ROWS if r[0] != 0]
    ref = want(many, HI, good)
    with _lib.Dataset(root) as ds:
        ds.frames_at([(0, 0.0)], HI)
        with pytest.raises(Exception, match="not produced by the decoder"):
            ds.frames_at([(0, 0.75)], HI)
        assert ds.decoders_made == 1
        assert clips._mad(ds.frames_at(good, HI), ref).max() <= 3.0          # 16 more files: the damaged one loses its decoder
        assert (ds.decoders_open, ds.decoders_made) == (16, 17)
        with pytest.raises(Exception, match="not produced by the decoder"):   # open still, and it still says so
            ds.frames_at([(0, 0.75)], HI)
        assert clips._mad(ds.frames_at(good, HI), ref).max() <= 3.0


def test_the_loader_over_more_than_16_files(many):
    """Both cameras in every batch, shuffled: each picture is its own file's."""
    with robot.open(many) as ds:
        with ds.loader(batch_size=8, cameras=list(CAMS), shuffle=True, seed=3, device="cuda", output="numpy") as ldr:
            seen = 0
            for b in ldr:
                rows = [(int(e), int(f) / FPS) for e, f in zip(np.ravel(b["episode_index"]), np.ravel(b["frame_index"]))]
                for cam in CAMS:
                    got = 255.0 * np.asarray(b[cam]).reshape(len(rows), 3, CAMS[cam][4], CAMS[cam][3])
                    assert clips._mad(got, want(many, cam, [(e, t + 0.01) for e, t in rows])).max() <= 3.0
                seen += len(rows)
            assert seen == FILES * N
