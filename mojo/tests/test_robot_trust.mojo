# F-227 S1: which files a dataset may open (omxcore/robot/trust.mojo). A file that is itself a link is read only when its real path is
# inside the dataset folder, or (a Hugging Face snapshot) in that repo's own blobs/ (or the hub-wide store, reached through the repo's
# blobs/); a root of `/` is refused; the file that was opened is checked again by its /proc/self/fd path; the walk is capped in entries.
# Then on a copy of SO-100 pick-place (hard links, so its files are inside the copy): a data file, tasks.parquet or info.json that links
# to an outside Parquet is refused at open, and a video file that links to another dataset's MP4 is refused before a decoder opens it.
# Everything is built in the run's own directory (mojo-test runs each test in a private one).
from omxcore.fdio import fd_of
from std.os import getenv, listdir, makedirs, remove
from std.os.path import exists, isdir, realpath
from std.ffi import external_call
from max.gpu.host import DeviceContext
from omxcore import nvdec_available
from omxcore.robot.trust import FileTrust
from omxcore.robot.errors import code_of, OMX_E_FORMAT
from omxcore.robot.readers.lerobot import open_lerobot, frames, _parquet_files


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def refused(e: Error, what: String) raises:
    expect("is outside the dataset folder" in String(e) and "refused" in String(e), what + ": " + String(e))


def symlink(target: String, at: String) raises:
    var a = String(target)
    var b = String(at)
    var rc = external_call["symlink", Int32](a.as_c_string_span().unsafe_ptr(), b.as_c_string_span().unsafe_ptr())
    _ = a^
    _ = b^
    if rc != 0:
        raise Error("symlink " + at + " -> " + target + " failed")


def setenv(name: String, value: String):
    var a = String(name)
    var b = String(value)
    _ = external_call["setenv", Int32](a.as_c_string_span().unsafe_ptr(), b.as_c_string_span().unsafe_ptr(), Int32(1))
    _ = a^
    _ = b^


def write(path: String, text: String) raises:
    var f = open(path, "w")
    f.write(text)
    f^.close()


def place(src: String, dst: String) raises:
    """`dst` as a hard link to `src`'s real file (a copy when the two are on different filesystems): a file inside the copy."""
    var real = realpath(src)
    var a = String(real)
    var b = String(dst)
    var rc = external_call["link", Int32](a.as_c_string_span().unsafe_ptr(), b.as_c_string_span().unsafe_ptr())
    _ = a^
    _ = b^
    if rc != 0:
        var f = open(real, "r")
        var bytes = f.read_bytes()
        f^.close()
        var g = open(dst, "w")
        g.write_bytes(bytes)
        g^.close()


def test_root_of_slash() raises:
    try:
        _ = FileTrust("/", "x")
        raise Error("FAILED: `/` accepted as a dataset folder")
    except e:
        expect("root folder" in String(e) and "refused" in String(e), "a root of `/`: " + String(e))
    var here = realpath(".")
    symlink("/", here + "/slash")
    try:
        _ = FileTrust(here + "/slash", "slash")
        raise Error("FAILED: a link to `/` accepted as a dataset folder")
    except e:
        expect("root folder" in String(e), "a link to `/`: " + String(e))
    try:
        _ = open_lerobot(here + "/slash")
        raise Error("FAILED: open_lerobot opened `/`")
    except e:
        expect("root folder" in String(e), "open_lerobot of a link to `/`: " + String(e))


def test_plain_folder() raises:
    var base = realpath(".") + "/plain"
    makedirs(base + "/ds/sub")
    write(base + "/ds/a.parquet", "inside")
    write(base + "/outside.parquet", "outside")
    symlink("a.parquet", base + "/ds/in-link")
    symlink("../outside.parquet", base + "/ds/out-link")
    symlink(base + "/ds", base + "/ds-link")
    var t = FileTrust(base + "/ds", "ds")
    t.check(base + "/ds/a.parquet")
    t.check(base + "/ds/in-link")                          # a link inside the folder is fine
    t.check(base + "/ds/missing.parquet")                  # does not resolve: opening it says so
    try:
        t.check(base + "/ds/out-link")
        raise Error("FAILED: a link to an outside file passed")
    except e:
        refused(e, "a link to an outside file")
    try:
        _ = t.open(base + "/ds/out-link")
        raise Error("FAILED: a link to an outside file opened")
    except e:
        refused(e, "open of a link to an outside file")
    var f = t.open(base + "/ds/in-link")
    expect(f.read() == "inside", "the link inside reads its file")
    f^.close()
    var via = FileTrust(base + "/ds-link", "ds")          # the root given through a link: its real path is the rule
    via.check(base + "/ds-link/a.parquet")
    expect(via.real_root == base + "/ds", "the root's real path")
    # the opened file is checked by its own path: a file opened outside (a link swapped after the check) is not allowed
    var g = open(base + "/outside.parquet", "r")
    var opened = realpath("/proc/self/fd/" + String(fd_of(g)))
    expect(opened == base + "/outside.parquet" and not t.allows(opened), "the opened outside file is refused: " + opened)
    g^.close()
    var h = t.open(base + "/ds/a.parquet")
    var rp = t.read_path(h, base + "/ds/a.parquet")
    expect(rp.startswith("/proc/self/fd/") and t.allows(realpath(rp)), "the read path is the open file: " + rp)
    var again = open(rp, "r")
    expect(again.read() == "inside", "reading through the read path")
    again^.close()
    h.close()


def test_hugging_face_layout() raises:
    var hub = realpath(".") + "/hub"
    var repo = hub + "/datasets--org--name"
    var snap = repo + "/snapshots/rev1"
    makedirs(snap + "/data")
    makedirs(repo + "/blobs")
    makedirs(hub + "/datasets--other--set/blobs")
    makedirs(hub + "/blobs/ab")
    write(repo + "/blobs/b1", "repo blob")
    write(hub + "/datasets--other--set/blobs/b2", "another dataset's blob")
    write(hub + "/blobs/ab/abcd12", "hub store blob")
    symlink("../../blobs/ab/abcd12", repo + "/blobs/b3")
    symlink("../../../blobs/b1", snap + "/data/f.parquet")                         # huggingface_hub's layout
    symlink("../../../blobs/b3", snap + "/data/h.parquet")                         # repo blob -> the hub-wide store
    symlink("../../../../datasets--other--set/blobs/b2", snap + "/data/g.parquet")  # another dataset's blob
    symlink("../../../../blobs/ab/abcd12", snap + "/data/k.parquet")               # straight at the store
    # review: the hub-wide store is trusted only for the real Hugging Face cache, so a look-alike layout elsewhere reaches only its repo's blobs
    setenv("HF_HUB_CACHE", realpath(".") + "/not-the-hub")
    var fake = FileTrust(snap, "rev1")
    expect(fake.repo_blobs == repo + "/blobs" and fake.hub_blobs == "", "a look-alike hub is not the real cache: no hub-wide store")
    fake.check(snap + "/data/f.parquet")
    try:
        fake.check(snap + "/data/h.parquet")
        raise Error("FAILED: a look-alike hub reached the hub-wide store")
    except e:
        refused(e, "a look-alike hub's store")
    setenv("HF_HUB_CACHE", hub)                                                     # now it is the cache
    var t = FileTrust(snap, "rev1")
    expect(t.repo_blobs == repo + "/blobs" and t.hub_blobs == hub + "/blobs", "a snapshot root is recognised")
    t.check(snap + "/data/f.parquet")
    t.check(snap + "/data/h.parquet")
    var f = t.open(snap + "/data/h.parquet")
    expect(f.read() == "hub store blob", "through the repo's blob")
    f^.close()
    for bad in [String("g.parquet"), String("k.parquet")]:
        try:
            t.check(snap + "/data/" + bad)
            raise Error("FAILED: " + bad + " passed")
        except e:
            refused(e, bad)
    # the same files under a folder that is not a snapshot: only the folder itself counts
    var plain = FileTrust(repo + "/snapshots", "snapshots")
    try:
        plain.check(snap + "/data/f.parquet")
        raise Error("FAILED: a blob outside a non-snapshot root passed")
    except e:
        refused(e, "a non-snapshot root")


def test_walk_entries_cap() raises:
    var base = realpath(".") + "/walk"
    makedirs(base + "/data/chunk-000")
    makedirs(base + "/data/chunk-001")
    for i in range(3):
        write(base + "/data/chunk-000/x" + String(i) + ".txt", "")
    write(base + "/data/chunk-001/file-000.parquet", "")
    var ok = _parquet_files(base + "/data", base, 10)
    expect(len(ok) == 1, "the walk finds the one Parquet file")
    try:
        _ = _parquet_files(base + "/data", base, 5)
        raise Error("FAILED: a walk of 6 entries passed a cap of 5")
    except e:
        expect("more than 5 entries" in String(e), "the entries cap: " + String(e))


def snapshot(name: String) -> String:
    var hub = getenv("HOME") + "/.cache/huggingface/hub/datasets--lerobot--" + name + "/snapshots"
    if not exists(hub):
        return String()
    try:
        var snaps = listdir(hub)
        if len(snaps) == 0:
            return String()
        return hub + "/" + snaps[0]
    except:
        return String()


def test_dataset_links() raises:
    var src = snapshot("svla_so100_pickplace")
    var other = snapshot("libero")
    if src.byte_length() == 0:
        print("skip: svla_so100_pickplace is not in the Hugging Face cache")
        return
    var root = realpath(".") + "/so100"
    var top = "observation.images.top"
    makedirs(root + "/meta/episodes/chunk-000")
    makedirs(root + "/data/chunk-000")
    makedirs(root + "/videos/" + top + "/chunk-000")
    var files = List[String]()
    files.append("meta/info.json")
    files.append("meta/tasks.parquet")
    files.append("meta/episodes/chunk-000/file-000.parquet")
    files.append("data/chunk-000/file-000.parquet")
    for f in files:
        place(src + "/" + f, root + "/" + f)
    var ds0 = open_lerobot(root)
    expect(ds0.frame_count() == 19631 and ds0.frames_table().rows() == 19631, "the copy opens")
    # a Parquet file or info.json that is a link to a file outside the copy (here the cached original) is refused at open
    for f in files:
        remove(root + "/" + f)
        symlink(src + "/" + f, root + "/" + f)
        try:
            _ = open_lerobot(root)
            raise Error("FAILED: " + f + " linked outside opened")
        except e:
            refused(e, f + " linked outside")
            expect(f in String(e), "the message names the file: " + String(e))
        remove(root + "/" + f)
        place(src + "/" + f, root + "/" + f)
    # a video file that links to another dataset's MP4 (LIBERO's, or the cached SO-100 file outside the copy)
    var mp4 = root + "/videos/" + top + "/chunk-000/file-000.mp4"
    var target = other + "/videos/observation.images.image/chunk-000/file-000.mp4" if other.byte_length() > 0 else src + "/videos/" + top + "/chunk-000/file-000.mp4"
    if not exists(target):
        target = src + "/videos/" + top + "/chunk-000/file-000.mp4"
    symlink(target, mp4)
    var ds = open_lerobot(root)                            # open reads no video
    try:
        ds.check_inside(ds.video_file(top, 0))
        raise Error("FAILED: a video linked to another dataset passed")
    except e:
        refused(e, "a video linked to another dataset")
    if nvdec_available():
        var ctx = DeviceContext()
        var times = List[Float64]()
        times.append(0.0)
        try:
            _ = frames(ds, 0, times, top, ctx)
            raise Error("FAILED: frames decoded a video linked to another dataset")
        except e:
            refused(e, "frames of a video linked to another dataset")
        expect(ds.decoders_open() == 0, "no decoder opened")
    else:
        print("skip frames: no NVDEC")


def test_unresolvable_fails_closed() raises:
    """Review: a path that exists but that realpath cannot resolve (here past PATH_MAX through short links) passed the pre-open check."""
    var base = realpath(".") + "/deep"
    makedirs(base + "/s0")
    var name = String("d") * 200
    for i in range(21):
        makedirs(base + "/s" + String(i) + "/" + name)
        symlink(base + "/s" + String(i) + "/" + name, base + "/s" + String(i + 1))
    write(base + "/s21/v.mp4", "outside")
    makedirs(base + "/ds")
    symlink(base + "/s21/v.mp4", base + "/ds/v.mp4")
    var t = FileTrust(base + "/ds", "ds")
    try:
        t.check(base + "/ds/v.mp4")
        raise Error("FAILED: an unresolvable path passed")
    except e:
        expect("cannot be resolved" in String(e) and "refused" in String(e), "fails closed: " + String(e))
        expect(code_of(e) == OMX_E_FORMAT, "fails closed as OMX_E_FORMAT (review: it had no code, OMX_E_FAILED in a decode): " + String(e))
    t.check(base + "/ds/missing.mp4")                    # truly missing still passes the check (opening it says it is missing)


def main() raises:
    test_root_of_slash()
    test_plain_folder()
    test_hugging_face_layout()
    test_walk_entries_cap()
    test_unresolvable_fails_closed()
    test_dataset_links()
    print("ok")
