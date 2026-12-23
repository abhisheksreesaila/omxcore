"""F-227 review: a LeRobot dataset folder is untrusted input. Broken folders are built at test time in tmp_path from the
SO-100 pick-place snapshot (its files hard-linked, or copied across filesystems, so they are inside the copy; nothing is
written to the cache), and opened through the C interface (omxcore.robot._lib.Dataset):
- paths from info.json (video_path with each camera key, data_path) that are absolute or have a `..` part, a backslash or
  a NUL are OMX_E_FORMAT at open; a video file whose folder resolves outside the dataset folder is OMX_E_FORMAT at frames;
- F-227 S1: a file that is itself a symbolic link is read only when it resolves inside the dataset folder, or, for a
  Hugging Face snapshot, into that repo's blobs/: info.json or a Parquet file linked outside is OMX_E_FORMAT at open, a
  video file linked to another dataset's MP4 is OMX_E_FORMAT at frames; a root of `/` is refused;
- a folder that is a link is not entered when the Parquet files are found (a link back up read the same file 41 times);
  the walk is capped in depth and in files;
- a \\u0000 or bad UTF-8 in info.json is OMX_E_FORMAT naming the file;
- data files with the same columns in another order are read (matched by name); a missing or an extra column raises;
- at most 16 video decoders are kept open (one more closes the least recently used), and a call over more files than that
  returns the same frames (needs NVDEC).
"""
import json
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from capi_common import build_lib, so100_root

TOP = "observation.images.top"


@pytest.fixture(scope="module")
def native():
    build_lib()
    from omxcore.robot import _lib as native
    return native


@pytest.fixture(scope="module")
def snap():
    root = so100_root()
    if root is None:
        pytest.skip("LeRobot SO-100 pick-place is not in the Hugging Face cache")
    return root


def info_of(snap):
    return json.loads((snap / "meta" / "info.json").read_text())


def link(src, dst):
    """`dst` a symbolic link to `src`'s real file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.realpath(src), dst)


def place(src, dst):
    """`dst` a hard link to `src`'s real file (a copy across filesystems): a file inside the folder `dst` is in."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(os.path.realpath(src), dst)
    except OSError:
        shutil.copyfile(os.path.realpath(src), dst)


def make(snap, root, info=None, videos=True, data=True):
    """A copy of the snapshot in `root`: real folders, every file placed (hard-linked), info.json written from `info`."""
    (root / "meta").mkdir(parents=True)
    text = info if isinstance(info, (str, bytes)) else json.dumps(info if info is not None else info_of(snap))
    (root / "meta" / "info.json").write_bytes(text.encode() if isinstance(text, str) else text)
    place(snap / "meta" / "tasks.parquet", root / "meta" / "tasks.parquet")
    for f in (snap / "meta" / "episodes").rglob("*.parquet"):
        place(f, root / f.relative_to(snap))
    if data:
        for f in (snap / "data").rglob("*.parquet"):
            place(f, root / f.relative_to(snap))
    if videos:
        for f in (snap / "videos").rglob("*.mp4"):
            place(f, root / f.relative_to(snap))
    return root


def refused(native, path, *words):
    with pytest.raises(native.EngineError) as e:
        native.Dataset(path)
    for w in ("OMX_E_FORMAT",) + words:
        assert w in str(e.value), (w, str(e.value))
    return str(e.value)


def test_the_linked_copy_opens(native, snap, tmp_path):
    ds = native.Dataset(make(snap, tmp_path / "ok"))
    assert (ds.frame_count, ds.episodes, ds.robot, ds.decoders_open) == (19631, 50, "so100", 0)
    ds.close()


@pytest.mark.parametrize("video_path, words", [
    ("../../outside/{video_key}/x.mp4", ["`..` part", "../../outside/observation.images.top/x.mp4"]),
    ("videos/../../{video_key}.mp4", ["`..` part"]),
    ("/etc/{video_key}.mp4", ["is absolute"]),
    ("videos\\..\\{video_key}.mp4", ["backslash"]),
], ids=["dotdot", "inner-dotdot", "absolute", "backslash"])
def test_video_path_must_stay_in_the_folder(native, snap, tmp_path, video_path, words):
    info = info_of(snap)
    info["video_path"] = video_path
    msg = refused(native, make(snap, tmp_path / "d", info), "meta/info.json", *words)
    assert "video_path" in msg


def test_a_camera_key_must_stay_in_the_folder(native, snap, tmp_path):
    info = info_of(snap)
    info["features"]["../../../../tmp/evil"] = info["features"].pop(TOP)
    refused(native, make(snap, tmp_path / "d", info), "camera `../../../../tmp/evil`", "`..` part")


@pytest.mark.parametrize("data_path", ["/abs/file-{file_index:03d}.parquet", "../data/{chunk_index}.parquet"])
def test_data_path_must_stay_in_the_folder(native, snap, tmp_path, data_path):
    info = info_of(snap)
    info["data_path"] = data_path
    refused(native, make(snap, tmp_path / "d", info), "data_path")


def test_a_video_folder_that_resolves_outside_is_refused(native, snap, tmp_path):
    """videos/ a link to a folder outside the dataset: open reads no video, so it opens; frames are OMX_E_FORMAT before
    NVDEC is looked at (the file itself being a link is fine: that is every file of a Hugging Face snapshot)."""
    root = make(snap, tmp_path / "d", videos=False)
    os.symlink(os.path.realpath(snap / "videos"), root / "videos")
    ds = native.Dataset(root)
    for call in (lambda: ds.frames(0, [0.0], TOP), lambda: ds.frame_size(TOP, 0)):
        with pytest.raises(native.EngineError, match="OMX_E_FORMAT") as e:
            call()
        assert "is outside the dataset folder" in str(e.value)
    assert ds.decoders_open == 0
    ds.close()


def test_a_data_folder_that_resolves_outside_is_refused(native, snap, tmp_path):
    root = make(snap, tmp_path / "d", data=False)
    os.symlink(os.path.realpath(snap / "data"), root / "data")
    refused(native, root, "is outside the dataset folder")


def test_linked_folders_are_not_entered(native, snap, tmp_path):
    """data/chunk-000/loop -> data read the same file 41 times (804,871 frames); two links grew as 2^depth (a hang)."""
    root = make(snap, tmp_path / "d")
    os.symlink(root / "data", root / "data" / "chunk-000" / "loop")
    os.symlink(root / "data", root / "data" / "chunk-000" / "loop2")
    os.symlink(root / "meta" / "episodes", root / "meta" / "episodes" / "chunk-000" / "again")
    ds = native.Dataset(root)
    assert (ds.frame_count, ds.episodes) == (19631, 50)
    ds.close()


def test_the_walk_is_capped_in_depth(native, snap, tmp_path):
    root = make(snap, tmp_path / "d")
    deep = root / "data" / "chunk-000"
    for i in range(17):
        deep = deep / f"d{i}"
    link(next((snap / "data").rglob("*.parquet")), deep / "file-000.parquet")
    refused(native, root, "more than 16 folders below")


def test_the_walk_is_capped_in_files(native, snap, tmp_path):
    root = make(snap, tmp_path / "d")
    target = os.path.realpath(next((snap / "data").rglob("*.parquet")))
    many = root / "data" / "chunk-001"
    many.mkdir()
    for i in range(100_001):
        os.symlink(target, many / f"f{i:06d}.parquet")
    refused(native, root, "more than 100000 Parquet files")


def test_a_nul_in_info_json_is_refused(native, snap, tmp_path):
    info = info_of(snap)
    info["robot_type"] = "so\u0000100"                   # json.dumps writes \u0000
    msg = refused(native, make(snap, tmp_path / "d", info), "meta/info.json", "\\u0000")
    assert "NUL" in msg


def test_bad_utf8_in_info_json_names_the_file(native, snap, tmp_path):
    text = json.dumps(info_of(snap)).replace('"so100"', '"so\xff100"').encode("latin-1")
    refused(native, make(snap, tmp_path / "d", text), "meta/info.json", "UTF-8")


def test_malformed_json_names_the_file(native, snap, tmp_path):
    refused(native, make(snap, tmp_path / "d", '{"codebase_version": "v3.0", "fps": '), "meta/info.json", "JSON")


def split_data(snap, root, second):
    """The snapshot's one data file as two: the first 1,000 rows as they are, the rest as `second(table)` makes them."""
    (src,) = sorted((snap / "data").rglob("*.parquet"))
    t = pq.read_table(src)
    out = root / "data" / "chunk-000"
    out.mkdir(parents=True)
    pq.write_table(t.slice(0, 1000), out / "file-000.parquet")
    pq.write_table(second(t.slice(1000)), out / "file-001.parquet")
    return t


def test_data_files_with_columns_in_another_order(native, snap, tmp_path):
    root = make(snap, tmp_path / "d", data=False)
    t = split_data(snap, root, lambda s: s.select(list(reversed(s.column_names))))
    ds = native.Dataset(root)
    fr = ds.table("frames")
    assert fr.num_rows == 19631 and fr.column_names[:len(t.column_names)] == t.column_names
    for c in t.column_names:
        want, got = t.column(c).combine_chunks(), fr.column(c).combine_chunks()
        if pa.types.is_list(want.type) or pa.types.is_fixed_size_list(want.type):
            d = got.type.list_size
            assert np.array_equal(np.asarray(got.flatten()).reshape(-1, d), np.asarray(want.flatten(), np.float32).reshape(-1, d)), c
        else:
            assert got.to_pylist() == want.to_pylist(), c
    ds.close()


def refused_frames(native, path, *words):
    ds = native.Dataset(path)
    try:
        with pytest.raises(native.EngineError) as e:
            ds.table("frames")
        for w in ("OMX_E_FORMAT",) + words:
            assert w in str(e.value), (w, str(e.value))
    finally:
        ds.close()


def test_a_missing_or_extra_data_column_is_refused(native, snap, tmp_path):
    root = make(snap, tmp_path / "a", data=False)
    split_data(snap, root, lambda s: s.drop_columns(["frame_index"]))
    refused_frames(native, root, "file-001.parquet", "has no column `frame_index`")
    root = make(snap, tmp_path / "b", data=False)
    split_data(snap, root, lambda s: s.append_column("extra", pa.array(np.zeros(s.num_rows))))
    refused_frames(native, root, "file-001.parquet", "has a column `extra`")
    root = make(snap, tmp_path / "c", data=False)
    split_data(snap, root, lambda s: s.set_column(s.column_names.index("frame_index"), "frame_index",
                                                  pa.array(np.zeros(s.num_rows))))
    refused_frames(native, root, "file-001.parquet", "column `frame_index` is FLOAT")


def test_open_is_lazy_until_frames_are_read(native, snap, tmp_path):
    """F-244: opening a multi-shard LeRobot dataset reads only file-000.parquet's footer; corrupting file-001.parquet leaves
    open, episode metadata, episodes SQL (with stats/task_index/min), and video metadata intact, and fails on frames."""
    root = make(snap, tmp_path / "lazy", data=False)
    split_data(snap, root, lambda s: s)
    (root / "data" / "chunk-000" / "file-001.parquet").write_bytes(b"not a parquet file")
    ds = native.Dataset(root)
    try:
        assert ds.episodes == 50 and ds.frame_count == 19631
        ep = ds.table("episodes")
        assert ep.num_rows == 50 and ep.column("task").null_count == 0
        q = ds.sql("SELECT count(*) AS n, sum(length) AS total FROM episodes")
        assert q.column("n")[0].as_py() == 50 and q.column("total")[0].as_py() == 19631
        with pytest.raises(native.EngineError) as e:
            ds.table("frames")
        assert "OMX_E_FORMAT" in str(e.value) and "file-001.parquet" in str(e.value)
        with pytest.raises(native.EngineError) as e2:
            ds.sql("SELECT count(*) FROM frames")
        assert "OMX_E_FORMAT" in str(e2.value) and "file-001.parquet" in str(e2.value)
    finally:
        ds.close()


def test_strings_are_one_copy_each(native, snap, tmp_path):
    import ctypes as C
    ds = native.Dataset(make(snap, tmp_path / "d"))
    lib, h = native.lib(), ds._live()
    f = lib.omx_dataset_robot
    old = f.restype
    try:
        f.restype = C.c_void_p
        assert len({f(h) for _ in range(5)}) == 1
        g = lib.omx_dataset_camera
        g.restype = C.c_void_p
        assert len({g(h, 1) for _ in range(5)}) == 1 and g(h, 0) != g(h, 1)
    finally:
        lib.omx_dataset_robot.restype = old
        lib.omx_dataset_camera.restype = C.c_char_p
    assert ds.robot == "so100" and ds.cameras == [TOP, "observation.images.wrist"]
    ds.close()


def test_sql_errors_say_whose_fault(native, snap, tmp_path):
    ds = native.Dataset(make(snap, tmp_path / "d"))
    for q in ("SELEC nonsense", "SELECT nope FROM frames"):
        with pytest.raises(ValueError, match="OMX_E_ARG") as e:           # (the ctypes layer raises OMX_E_ARG as ValueError)
            ds.sql(q)
        assert "SQL error at line" in str(e.value)
    ds.close()


def test_at_most_16_decoders_and_more_files_than_that(native, snap, tmp_path):
    """Episodes spread over 20 MP4 files (each a link to the one real file, so every episode's frames are the same as in
    the snapshot): a call over all 20 files works, returns the snapshot's frames, and never holds more than 16 decoders."""
    if not native.nvdec_available():
        pytest.skip("no NVDEC")
    root = make(snap, tmp_path / "d", videos=False)
    (ep_file,) = sorted((snap / "meta" / "episodes").rglob("*.parquet"))
    ep = pq.read_table(ep_file)
    k = ep.column_names.index(f"videos/{TOP}/file_index")
    files = pa.array([i % 20 for i in range(ep.num_rows)], ep.schema.field(k).type)
    dst = root / ep_file.relative_to(snap)
    os.unlink(dst)
    pq.write_table(ep.set_column(k, ep.schema.field(k), files), dst)
    (mp4,) = sorted((snap / "videos" / TOP).rglob("*.mp4"))
    first = root / "videos" / TOP / "chunk-000" / "file-000.mp4"
    place(mp4, first)                                       # one file inside the copy, the other 19 links to it (inside too)
    for i in range(1, 20):
        os.symlink(first, root / "videos" / TOP / "chunk-000" / f"file-{i:03d}.mp4")
    for cam_mp4 in sorted((snap / "videos" / "observation.images.wrist").rglob("*.mp4")):
        place(cam_mp4, root / cam_mp4.relative_to(snap))
    many = native.Dataset(root)
    one = native.Dataset(snap)
    rows = [(e, 0.3 * (e % 4)) for e in range(40)]
    got = many.frames_at(rows, TOP)
    assert many.decoders_open == 16
    assert np.array_equal(got, one.frames_at(rows, TOP))
    got2 = many.frames_at(rows[::-1], TOP)
    assert many.decoders_open == 16 and np.array_equal(got2, got[::-1])
    assert many.decoders_made == 16, "a file past the 16th takes over another's hardware decoder (F-263)"
    many.close()
    one.close()


# ---- F-227 S1: files that are links ----------------------------------------------------------------------------------

@pytest.mark.parametrize("rel", ["meta/info.json", "meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet",
                                 "data/chunk-000/file-000.parquet"])
def test_a_file_linked_outside_the_folder_is_refused(native, snap, tmp_path, rel):
    """The file a link (here to the cached original, outside the copy; an extracted tarball's link could name any file the user
    can read): OMX_E_FORMAT at open, naming the file."""
    root = make(snap, tmp_path / "d")
    os.unlink(root / rel)
    link(snap / rel, root / rel)
    msg = refused(native, root, "is outside the dataset folder", "refused")
    assert rel in msg, msg


def test_an_outside_parquet_reached_through_a_link_chain_is_refused(native, snap, tmp_path):
    """A link to a link inside the folder that itself points outside: the real path decides, not the first link."""
    root = make(snap, tmp_path / "d")
    rel = "data/chunk-000/file-000.parquet"
    link(snap / rel, tmp_path / "outside.parquet")
    os.unlink(root / rel)
    os.symlink(tmp_path / "outside.parquet", root / "data" / "chunk-000" / "hop.parquet.lnk")
    os.symlink(root / "data" / "chunk-000" / "hop.parquet.lnk", root / rel)
    refused(native, root, "is outside the dataset folder")


def test_a_link_inside_the_folder_is_read(native, snap, tmp_path):
    root = make(snap, tmp_path / "d")
    rel = "data/chunk-000/file-000.parquet"
    os.rename(root / rel, root / "store.parquet")
    os.symlink(root / "store.parquet", root / rel)
    ds = native.Dataset(root)
    assert ds.frame_count == 19631
    ds.close()


def other_mp4():
    from capi_common import libero_mp4
    return libero_mp4()


def test_a_video_linked_to_another_datasets_mp4_is_refused(native, snap, tmp_path):
    """videos/<top>/chunk-000/file-000.mp4 a link to LIBERO's MP4: open reads no video, so it opens; frames and frame_size are
    OMX_E_FORMAT before a decoder is opened (no NVDEC needed)."""
    mp4 = other_mp4()
    if mp4 is None:
        pytest.skip("LeRobot LIBERO is not in the Hugging Face cache")
    root = make(snap, tmp_path / "d", videos=False)
    link(mp4, root / "videos" / TOP / "chunk-000" / "file-000.mp4")
    ds = native.Dataset(root)
    for call in (lambda: ds.frames(0, [0.0], TOP), lambda: ds.frame_size(TOP, 0)):
        with pytest.raises(native.EngineError, match="OMX_E_FORMAT") as e:
            call()
        assert "is outside the dataset folder" in str(e.value) and "file-000.mp4" in str(e.value)
    assert ds.decoders_open == 0
    ds.close()


def hf_layout(snap, hub, name="datasets--test--so100"):
    """`snap` rebuilt as a Hugging Face snapshot under `hub`: every file a link `../../blobs/<n>` into the repo's blobs/, which hold
    the files (placed). Returns the snapshot folder."""
    repo = hub / name
    root = repo / "snapshots" / "rev1"
    (repo / "blobs").mkdir(parents=True)
    n = 0
    for f in sorted(p for p in snap.rglob("*") if p.is_file() and not p.is_dir()):
        rel = f.relative_to(snap)
        if rel.parts[0] not in ("meta", "data", "videos"):
            continue
        n += 1
        place(f, repo / "blobs" / f"b{n:04d}")
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(repo / "blobs" / f"b{n:04d}", dst.parent), dst)
    return root


def test_a_hugging_face_snapshot_layout_opens_and_its_links_are_checked(native, snap, tmp_path):
    """Files linked into the same repo's blobs/ are read (a real snapshot); a file linked into another repo's blobs/ is refused."""
    root = hf_layout(snap, tmp_path / "hub")
    ds = native.Dataset(root)
    assert (ds.frame_count, ds.episodes) == (19631, 50)
    ds.close()
    other = tmp_path / "hub" / "datasets--other--set" / "blobs"
    other.mkdir(parents=True)
    rel = "data/chunk-000/file-000.parquet"
    place(snap / rel, other / "x")
    os.unlink(root / rel)
    os.symlink(os.path.relpath(other / "x", (root / rel).parent), root / rel)
    refused(native, root, "is outside the dataset folder")


def test_the_real_snapshot_opens(native, snap):
    """The Hugging Face cache's own snapshot (each file a link into blobs/, on some installs on into the hub-wide store)."""
    ds = native.Dataset(snap)
    assert (ds.frame_count, ds.episodes, ds.robot) == (19631, 50, "so100")
    ds.close()


def test_a_root_of_slash_is_refused(native, tmp_path):
    os.symlink("/", tmp_path / "slash")
    for p in ("/", tmp_path / "slash"):
        refused(native, p, "root folder")


# F-277: the data files are read side by side; these pin what that must not change

def many_files(snap, root, parts, change=None):
    """The snapshot's data as `parts` files; `change[i](table)` makes file i's table, or returns bytes to write as they are."""
    (src,) = sorted((snap / "data").rglob("*.parquet"))
    t = pq.read_table(src)
    out = root / "data" / "chunk-000"
    out.mkdir(parents=True, exist_ok=True)
    cut = [t.num_rows * i // parts for i in range(parts + 1)]
    for i in range(parts):
        s = t.slice(cut[i], cut[i + 1] - cut[i])
        s = change[i](s) if change and i in change else s
        p = out / f"file-{i:03d}.parquet"
        p.write_bytes(s) if isinstance(s, bytes) else pq.write_table(s, p)
    return t


def set_col(name, f):
    return lambda s: s.set_column(s.column_names.index(name), name, pa.array(f(s.column(name).to_pylist()), s.schema.field(name).type))


def same_frames(native, root, t):
    ds = native.Dataset(root)
    try:
        fr = ds.table("frames")
        assert fr.num_rows == t.num_rows
        for c in ("index", "episode_index", "frame_index", "timestamp"):
            assert fr.column(c).to_pylist() == t.column(c).to_pylist(), c
        for c in ("action", "observation.state"):
            assert np.array_equal(np.asarray(fr.column(c).combine_chunks().flatten()),
                                  np.asarray(t.column(c).combine_chunks().flatten(), np.float32)), c
    finally:
        ds.close()


def test_many_files_keep_their_order(native, snap, tmp_path):
    """More files than one wave holds, each a few rows: every row is there, in the files' order."""
    root = make(snap, tmp_path / "many", data=False)
    same_frames(native, root, many_files(snap, root, 2 * (os.cpu_count() or 8) + 7))


def test_large_row_groups_in_several_files(native, snap, tmp_path):
    """Row groups over the size that is decoded on several threads (32,768 values), while the files are read side by side."""
    root = make(snap, tmp_path / "large", data=False)
    t = many_files(snap, root, 3)
    for p in (root / "data" / "chunk-000").glob("*.parquet"):
        md = pq.ParquetFile(p).metadata.row_group(0)
        assert max(md.column(c).num_values for c in range(md.num_columns)) >= 32_768
    same_frames(native, root, t)


@pytest.mark.parametrize("change, first, words", [
    ({1: lambda s: b"not a parquet file", 3: lambda s: b"nor is this"}, 1, ()),
    ({1: lambda s: s.drop_columns(["frame_index"]), 2: lambda s: b"not a parquet file"}, 1, ("has no column `frame_index`",)),
    ({1: lambda s: b"not a parquet file", 2: lambda s: s.drop_columns(["frame_index"])}, 1, ()),
])
def test_the_first_bad_file_in_order_is_named(native, snap, tmp_path, change, first, words):
    root = make(snap, tmp_path / "bad", data=False)
    many_files(snap, root, 6, change)
    for _ in range(5):                                   # whichever thread finishes first
        ds = native.Dataset(root)
        try:
            with pytest.raises(native.EngineError) as e:
                ds.table("frames")
        finally:
            ds.close()
        for w in ("OMX_E_FORMAT", f"file-{first:03d}.parquet") + words:
            assert w in str(e.value), (w, str(e.value))
        assert not any(f"file-{i:03d}.parquet" in str(e.value) for i in range(6) if i != first), str(e.value)


def test_a_later_data_file_linked_outside_is_refused(native, snap, tmp_path):
    root = make(snap, tmp_path / "in", data=False)
    many_files(snap, root, 6)
    p = root / "data" / "chunk-000" / "file-004.parquet"
    p.rename(tmp_path / "outside.parquet")
    p.symlink_to(tmp_path / "outside.parquet")
    with pytest.raises(native.EngineError) as e:
        native.Dataset(root).table("frames")
    assert "OMX_E_FORMAT" in str(e.value) and "file-004.parquet" in str(e.value)


def test_the_first_of_two_links_outside_is_named_among_many_files(native, snap, tmp_path):
    """Enough files that their paths are checked on several threads, the two bad ones on different ones (F-284)."""
    root = make(snap, tmp_path / "in", data=False)
    many_files(snap, root, 80)
    for i in (37, 70):
        p = root / "data" / "chunk-000" / f"file-{i:03d}.parquet"
        p.rename(tmp_path / f"outside-{i}.parquet")
        p.symlink_to(tmp_path / f"outside-{i}.parquet")
    for _ in range(5):
        with pytest.raises(native.EngineError) as e:
            native.Dataset(root)
        assert "OMX_E_FORMAT" in str(e.value) and "file-037.parquet" in str(e.value) and "file-070" not in str(e.value), str(e.value)


@pytest.mark.parametrize("name, f, words", [
    ("episode_index", lambda v: [-1] + v[1:], "names episode -1"),
    ("episode_index", lambda v: [None] + v[1:], "has no episode_index"),
    ("timestamp", lambda v: v[:5] + [None] + v[6:], "has timestamp NULL"),
    ("timestamp", lambda v: v[:5] + [float("nan")] + v[6:], "has timestamp nan"),
    ("timestamp", lambda v: v[:5] + [float("inf")] + v[6:], "has timestamp inf"),
    ("timestamp", lambda v: v[:5] + [float("-inf")] + v[6:], "has timestamp -inf"),
])
def test_a_bad_frame_row_is_refused(native, snap, tmp_path, name, f, words):
    root = make(snap, tmp_path / "row", data=False)
    many_files(snap, root, 2, {0: set_col(name, f)})
    refused_frames(native, root, "frames row " + ("5" if name == "timestamp" else "0"), words)


def edit_episodes(root, name, f):
    (p,) = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    t = set_col(name, f)(pq.read_table(p))
    p.unlink()                                           # a hard link to the cache's file: never written through
    pq.write_table(t, p)


@pytest.mark.parametrize("start, said", [(None, "NULL"), (float("nan"), "nan"), (float("inf"), "inf")])
def test_an_episode_without_a_video_start_is_refused(native, snap, tmp_path, start, said):
    root = make(snap, tmp_path / "start")
    edit_episodes(root, f"videos/{TOP}/from_timestamp", lambda v: v[:3] + [start] + v[4:])
    refused_frames(native, root, "(episode 3)", f"names a `{TOP}.file` with `{TOP}.ts` {said}")


def test_an_episode_without_a_camera_file(native, snap, tmp_path):
    root = make(snap, tmp_path / "file")
    edit_episodes(root, f"videos/{TOP}/file_index", lambda v: v[:3] + [None] + v[4:])
    fr = native.Dataset(root).table("frames")
    ep, f, ts = (fr.column(c).to_pylist() for c in ("episode_index", TOP + ".file", TOP + ".ts"))
    assert {(e == 3, a is None, b is None) for e, a, b in zip(ep, f, ts)} == {(False, False, False), (True, True, False)}
