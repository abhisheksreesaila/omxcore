# F-227: a LeRobot v3 dataset opened where it sits (omxcore/robot/readers/lerobot.mojo), on the datasets in the Hugging Face cache (each skipped when absent):
# the tables against info.json's totals and the reference's rules, SQL over them (GROUP BY task, a join, nearest-k over state), and frames
# through the dataset equal to a VideoDecoder asked directly for the same file and times. Against the Python reference and DuckDB:
# tests/test_robot_dataset_native.py. Also the JSON reader and the video_path template.
from std.os import getenv, listdir, makedirs
from std.os.path import exists
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from omxcore import Catalog, sql, sql_params, TEXT, FLOAT, INT, VECTOR, nvdec_available, VideoDecoder
from omxcore.table import Table
from omxcore.parquet import write_parquet
from omxcore.robot.readers.lerobot import open_lerobot, frames, frames_at, video_relpath, LeRobotDataset
from omxcore.robot.loader import Loader, LoaderOptions
from omxcore.robot.json import parse_json, J_OBJ, J_ARR, J_STR


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def expect_raises(text: String, needle: String) raises:
    try:
        _ = parse_json(text)
    except e:
        expect(needle in String(e), "JSON error for `" + text + "` mentions `" + needle + "`: " + String(e))
        return
    raise Error("FAILED: parse_json accepted `" + text + "`")


def test_json() raises:
    var d = parse_json('{"a": 1.5, "b": [true, false, null, "x\\u00e9\\ud83d\\ude00\\n"], "c": {"z": -2e3, "y": "q"}, "a": 9}')
    expect(d.kind(0) == J_OBJ and d.number(d.get(0, "a")) == 1.5, "a number (the first member of a repeated name)")
    var b = d.get(0, "b")
    expect(d.kind(b) == J_ARR and d.size(b) == 4 and d.boolean(d.child(b, 0)) and not d.boolean(d.child(b, 1)), "an array")
    expect(d.string(d.child(b, 3)) == "xé😀\n", "escapes and a surrogate pair: " + d.string(d.child(b, 3)))
    var c = d.get(0, "c")
    var keys = d.keys(c)
    expect(len(keys) == 2 and keys[0] == "z" and keys[1] == "y", "keys in the text's order")
    expect(d.number(d.get(c, "z")) == -2000.0 and d.get(c, "nope") < 0, "nested; an absent member is -1")
    expect_raises('{"a": 1', "expected")
    expect_raises('{"a": 01x}', "")
    expect_raises('[1, 2,]', "unexpected")
    expect_raises('"\\ud800"', "surrogate")
    expect_raises('{} x', "text after")
    var deep = String()
    for _ in range(70):
        deep += "["
    expect_raises(deep, "deeper")
    expect_raises('{"robot_type": "so\\u0000100"}', "NUL")       # a C string would end at it (F-227 review)


def test_template() raises:
    var t = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    expect(video_relpath(t, "observation.images.top", 0, 12) == "videos/observation.images.top/chunk-000/file-012.mp4", "the template")
    expect(video_relpath("v/{video_key}-{file_index}.mp4", "c", 3, 1234) == "v/c-1234.mp4", "no width")
    # F-227 review: a template or camera key must not leave the dataset folder
    template_refused("../../outside/{video_key}/x.mp4", "cam", "`..` part")
    template_refused("videos/{video_key}/x.mp4", "../../../tmp/evil", "`..` part")
    template_refused("/etc/{video_key}.mp4", "cam", "is absolute")
    template_refused("videos\\{video_key}.mp4", "cam", "backslash")
    template_refused("{video_key}", "", "is empty")
    expect(video_relpath("videos/{video_key}/a..b.mp4", "x.y", 0, 0) == "videos/x.y/a..b.mp4", "`..` inside a name is fine")


def template_refused(t: String, camera: String, needle: String) raises:
    try:
        _ = video_relpath(t, camera, 0, 0)
    except e:
        expect(needle in String(e), "video_path `" + t + "` camera `" + camera + "` mentions `" + needle + "`: " + String(e))
        return
    raise Error("FAILED: video_relpath accepted `" + t + "` with camera `" + camera + "`")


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


def check_dataset(name: String, robot: String, episodes: Int, frames_n: Int, cameras: Int) raises:
    var root = snapshot(name)
    if root.byte_length() == 0:
        print("skip: " + name + " is not in the Hugging Face cache")
        return
    var t0 = perf_counter_ns()
    var ds = open_lerobot(root)
    var ms = Float64(perf_counter_ns() - t0) / 1e6
    print(name + ": opened in " + String(ms) + " ms (" + String(ds.data_files) + " data files, " + String(ds.frame_count()) + " frames)")
    expect(not ds.frames_loaded(), name + ": open is lazy (frames not materialized yet)")
    expect(ds.robot == robot and ds.episodes_meta().rows() == episodes and ds.frame_count() == frames_n, name + ": robot, episodes, frames")
    expect(ds.total_episodes == episodes and ds.total_frames == frames_n and len(ds.cameras) == cameras, name + ": info.json totals, cameras")
    var e = ds.episodes_table()
    var f = ds.frames_table()
    expect(e.rows() == episodes and f.rows() == frames_n, name + ": materialized row counts")
    expect(e.kind(e.column("task")) == TEXT and e.kind(e.column("seconds")) == FLOAT and e.kind(e.column("robot")) == TEXT, "episodes' columns")
    expect(f.kind(f.column("observation.state")) == VECTOR and f.kind(f.column("action")) == VECTOR, "state and action are VECTOR")
    for k in range(len(ds.cameras)):
        var cam = ds.cameras[k]
        expect(f.kind(f.column(cam + ".file")) == TEXT and f.kind(f.column(cam + ".ts")) == FLOAT, "the reference columns of " + cam)
    # episode_index ascending, unique; seconds = length / fps
    var ei = e.column("episode_index")
    for r in range(1, e.rows()):
        expect(e.get(ei, r) > e.get(ei, r - 1), "episodes sorted by episode_index")
    expect(e.get_float(e.column("seconds"), 3) == Float64(e.get(e.column("length"), 3)) / ds.fps, "seconds")
    # <camera>.ts = from_timestamp + timestamp, <camera>.file = the template's path
    var cam = ds.cameras[0]
    var fe = f.column("episode_index")
    var fts = f.column("timestamp")
    var tsc = f.column(cam + ".ts")
    var filec = f.column(cam + ".file")
    var rr = f.rows() // 2
    var ep = Int(f.get(fe, rr))
    var span = ds.video_span(cam, ep)
    expect(f.get_float(tsc, rr) == f.get_float(fts, rr) + span[0], "ts = from_timestamp + timestamp")
    expect(f.text_of(filec, Int(f.get(filec, rr))) == ds.video_file(cam, ep), "the file column")
    # SQL: per task, a join, nearest-k over the state
    var cat = ds.catalog()
    var r1 = sql(cat, "SELECT task, count(*) AS n, sum(length) AS frames FROM episodes GROUP BY task ORDER BY task")
    var total = 0
    for i in range(r1.table.rows()):
        total += Int(r1.table.get(2, i))
    expect(total == frames_n, "GROUP BY task covers every frame: " + String(total))
    var r2 = sql(cat, "SELECT e.task, count(*) AS n FROM frames f JOIN episodes e ON f.episode_index = e.episode_index GROUP BY e.task ORDER BY e.task")
    expect(r2.table.rows() == r1.table.rows(), "the join gives the same tasks")
    for i in range(r2.table.rows()):
        expect(r2.table.get(1, i) == r1.table.get(2, i), "frames per task through the join")
    var q = List[Float32]()
    var st = f.vector(f.column("observation.state"), 7)
    for k in range(len(st)):
        q.append(st[k])
    var ps = List[List[Float32]]()
    ps.append(q^)
    var r3 = sql_params(cat, "SELECT \"index\", episode_index, dot(\"observation.state\", ?) AS s FROM frames ORDER BY s DESC LIMIT 5", ps)
    expect(r3.table.rows() == 5, "nearest-k over the state")
    # frames through the dataset equal a decoder asked directly
    if not nvdec_available():
        print("skip frames: no NVDEC")
        return
    var ctx = DeviceContext()
    var times = List[Float64]()
    times.append(0.0)
    times.append(0.5)
    times.append(1e9)                                  # clamped to the episode's last frame
    var buf = frames(ds, ep, times, cam, ctx)
    expect(ds.decoders_open() == 1, "one decoder opened")
    var hw = ds.frame_size(cam, ep, ctx)
    var frame = 3 * hw[0] * hw[1]
    var direct = VideoDecoder(ds.video_file(cam, ep), ctx)
    var want = List[Float64]()
    want.append(span[0])
    want.append(span[0] + 0.5)
    want.append(span[0] + max(span[1] - span[0] - 1e-3, 0.0))
    var ref_buf = direct.frames(want)
    var a = List[UInt8](length=3 * frame, fill=0)
    var b = List[UInt8](length=3 * frame, fill=0)
    ctx.enqueue_copy(dst_ptr=a.unsafe_ptr(), src_buf=buf)
    ctx.enqueue_copy(dst_ptr=b.unsafe_ptr(), src_buf=ref_buf)
    ctx.synchronize()
    var same = True
    for i in range(3 * frame):
        if a[i] != b[i]:
            same = False
            break
    expect(same, "frames through the dataset are the decoder's own bytes")
    # many rows over several files, in the order given, and the timing
    var eps = List[Int]()
    var ts = List[Float64]()
    var e_last = Int(e.get(ei, e.rows() - 1))
    for i in range(64):
        eps.append(Int(e.get(ei, (i * 7) % e.rows())))
        ts.append(Float64(i % 5) * 0.4)
    eps[5] = e_last
    var t1 = perf_counter_ns()
    var many = frames_at(ds, eps, ts, cam, ctx)
    ctx.synchronize()
    var sec = Float64(perf_counter_ns() - t1) / 1e9
    print(name + ": 64 frames over " + String(ds.decoders_open()) + " open decoders in " + String(sec * 1000) + " ms (" + String(64.0 / sec) + " frames/s, first call)")
    var one = List[Int]()
    one.append(eps[5])
    var tone = List[Float64]()
    tone.append(ts[5])
    var single = frames_at(ds, one, tone, cam, ctx)
    var x = List[UInt8](length=64 * frame, fill=0)
    var y = List[UInt8](length=frame, fill=0)
    ctx.enqueue_copy(dst_ptr=x.unsafe_ptr(), src_buf=many)
    ctx.enqueue_copy(dst_ptr=y.unsafe_ptr(), src_buf=single)
    ctx.synchronize()
    var ok = True
    for i in range(frame):
        if x[5 * frame + i] != y[i]:
            ok = False
            break
    expect(ok, "row 5 of a batch over many files is the frame asked for alone")
    try:
        _ = frames(ds, 999999, times, cam, ctx)
        raise Error("FAILED: an unknown episode decoded")
    except err:
        expect("no episode 999999" in String(err), "an unknown episode raises: " + String(err))
    try:
        _ = frames(ds, ep, times, "nope", ctx)
        raise Error("FAILED: an unknown camera decoded")
    except err:
        expect("no camera `nope`" in String(err), "an unknown camera raises: " + String(err))


def _batches(mut ds: LeRobotDataset, engines: Int, ctx: DeviceContext[], want_files: Int) raises -> List[UInt8]:
    """Three shuffled batches of two cameras, the loader told that the card has `engines`; `want_files`: how many (file, part) it may have
    opened by then, the same after the first batch as after the third."""
    var o = LoaderOptions()
    o.batch_size = 32
    o.shuffle = True
    o.prefetch = 0
    o.has_cameras = True
    o.cameras = ds.cameras.copy()
    var ldr = Loader(ds, o)
    var path = ldr._dec.video_file(0, 0)
    var d = ldr._dec.open_decoder(path, ctx)
    ldr._dec._open._codecs = [d[]._n()[].codec_id()]
    ldr._dec._open._engines = [engines]
    var all = List[UInt8]()
    var made = 0
    for b in range(3):
        var batch = ldr.next()
        ref got = batch.value()
        for k in range(len(got.tensors)):
            ref t = got.tensors[k]
            if len(t.shape) != 5:
                continue
            var host = List[UInt8](length=len(t.buf), fill=0)
            ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=t.buf)
            ctx.synchronize()
            for i in range(0, len(host), 101):
                all.append(host[i])
        if b == 0:
            made = ldr._dec._open.made()
        expect(len(ldr._dec._open._paths) == want_files, "loader, " + String(engines) + " engines: " + String(len(ldr._dec._open._paths)) + " open, not " + String(want_files))
    expect(ldr._dec._open.made() == made and made <= ds.max_decoders, "loader: no decoder is made after the first batch")
    return all^


def test_loader_engines() raises:
    """F-276: a batch split over several engines is the batch of one engine; the cameras share the decoders kept, so with 4 of them each
    of two cameras uses its own 2 at every batch; the budget and a loader of one batch keep them few."""
    var root = snapshot("svla_so100_pickplace")
    if root.byte_length() == 0 or not nvdec_available():
        print("skip loader engines: no SO-100 in the Hugging Face cache, or no NVDEC")
        return
    var ctx = DeviceContext()
    var ds = open_lerobot(root)
    var one = _batches(ds, 1, ctx, 2)
    var four = _batches(ds, 4, ctx, 8)
    ds.max_decoders = 4
    var shared = _batches(ds, 4, ctx, 4)
    expect(len(one) > 100000 and len(one) == len(four) and len(one) == len(shared), "loader: as many bytes")
    var same = True
    for i in range(len(one)):
        same = same and one[i] == four[i] and one[i] == shared[i]
    expect(same, "loader: the same batches on one engine and on four")
    ds.max_decoders = 16
    var o = LoaderOptions()
    o.prefetch = 0
    var ldr = Loader(ds, o)
    ldr._dec.share_out(2, 10, 1 << 40, 640 * 480, 0)
    expect(ldr._dec.share == 8 and ldr._dec.part_rows == 8, "loader: half of 16 decoders a camera")
    ldr._dec.share_out(2, 1, 0, 640 * 480, 0)
    expect(ldr._dec.share == 1 and ldr._dec._open.limit == 2 and ldr._dec.part_rows == 64, "loader: no room, one batch: one decoder a camera")
    ldr._dec.share_out(1, 10, 45 << 20, 640 * 480, 0)
    expect(ldr._dec.share == 4, "loader: 45 MB hold 4 decoders of 640x480, not " + String(ldr._dec.share))
    ldr._dec._gpu = 45 << 20                                    # (what a CPU loader finds when it first opens a file with NVDEC)
    ldr._dec.share_out(1, 10, 1 << 40, 640 * 480, 0)
    expect(ldr._dec.share == 4, "loader: on the CPU, NVDEC's decoders fit the GPU's memory, not the host's")
    ldr._dec.share_out(1, 10, 1 << 40, 640 * 480, 23 << 20)
    expect(ldr._dec.share == 2, "loader: and leave room there for the frames of one call, not " + String(ldr._dec.share))
    print("ok loader engines")

    # an epoch in order over many files, each split in four: the second epoch opens none of them again
    root = snapshot("libero")
    if root.byte_length() == 0:
        return
    var lib = open_lerobot(root)
    var eps = lib.episodes_table()
    var many = LoaderOptions()
    many.prefetch = 0
    many.has_cameras = True
    many.cameras = [lib.cameras[0]]
    many.has_episodes = True
    for i in range(60):
        many.episodes.append(Int(eps.get(eps.index("episode_index"), i * (eps.rows() // 60))))
    var scan = Loader(lib, many)
    var first = scan._dec.open_decoder(scan._dec.video_file(0, many.episodes[0]), ctx)
    scan._dec._open._codecs = [first[]._n()[].codec_id()]
    scan._dec._open._engines = [4]
    while scan.next():
        pass
    var opened = scan._dec._open._dec.copy()
    scan.set_epoch(1)
    while scan.next():
        pass
    var kept = len(opened) == len(scan._dec._open._dec) and len(opened) > 128
    for i in range(min(len(opened), len(scan._dec._open._dec))):
        kept = kept and opened[i] == scan._dec._open._dec[i]
    expect(kept, "loader: " + String(len(opened)) + " open files (more than 128) stay open for the next epoch")
    print("ok loader keeps its files open")

    # two cameras of many files: a call may have its camera's whole share at work, not half of it
    many.cameras = lib.cameras.copy()
    var both = Loader(lib, many)
    expect(both._dec.decoders_at_once(4) == 8, "loader: " + String(both._dec.decoders_at_once(4)) + " decoders at work for one of two cameras, not 8")
    expect(lib.decoders_at_once(4) == 8 and lib.decoders_at_once(12) == 12, "dataset: half of the 16 kept, or one an engine")


def test_refusals() raises:
    try:
        _ = open_lerobot("/nonexistent/folder")
        raise Error("FAILED: opened a missing folder")
    except e:
        expect("is not a folder" in String(e), "a missing folder: " + String(e))
    try:
        _ = open_lerobot(getenv("HOME"))
        raise Error("FAILED: opened a folder with no meta/info.json")
    except e:
        expect("no meta/info.json" in String(e), "not a dataset: " + String(e))


def test_no_timestamp() raises:
    """Data files without a `timestamp` are refused by `open_lerobot` itself: only `open_dataset` checked, and a caller of this one read
    column -1 (F-284 review). With one, the same folder opens and loads."""
    for with_ts in [False, True]:
        var root = "no_ts_" + String(Int(with_ts))
        makedirs(root + "/meta/episodes", exist_ok=True)
        makedirs(root + "/data", exist_ok=True)
        with open(root + "/meta/info.json", "w") as f:
            f.write('{"codebase_version": "v3.0", "fps": 10, "total_episodes": 1, "total_frames": 2, "features": {}}')
        var tasks = Table.empty()
        tasks.append(tasks.add_column("task_index", INT), 0)
        tasks.append_text(tasks.add_column("task", TEXT), "t")
        write_parquet(root + "/meta/tasks.parquet", tasks)
        var ep = Table.empty()
        ep.append(ep.add_column("episode_index", INT), 0)
        ep.append(ep.add_column("length", INT), 2)
        write_parquet(root + "/meta/episodes/e.parquet", ep)
        var fr = Table.empty()
        var e = fr.add_column("episode_index", INT)
        var k = fr.add_column("task_index", INT)
        var t = fr.add_column("timestamp", FLOAT) if with_ts else -1
        for i in range(2):
            fr.append(e, 0)
            fr.append(k, 0)
            if with_ts:
                fr.append_float(t, Float64(i) / 10)
        write_parquet(root + "/data/d.parquet", fr)
        var said = String("opened")
        try:
            var ds = open_lerobot(root)
            ds.ensure_frames()
        except x:
            said = String(x)
        if with_ts:
            expect(said == "opened", "a folder with timestamps opens: " + said)
        else:
            expect("no timestamp" in said, "a folder without them is refused, not: " + said)
    print("ok no timestamp")


def main() raises:
    test_json()
    test_template()
    test_refusals()
    test_no_timestamp()
    test_loader_engines()
    check_dataset("svla_so100_pickplace", "so100", 50, 19631, 2)
    check_dataset("libero", "panda", 1693, 273465, 2)
    print("ok")
