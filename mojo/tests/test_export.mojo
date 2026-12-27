# F-229: a LeRobot v3 dataset exported by the engine (omxcore/robot/export.mojo) and opened again by the engine's reader: rows, renumbering,
# tasks, info.json totals, stats.json, video files linked byte for byte; the moments form (rows sliced, re-based, frames on the GPU equal the
# source's at the same times); every refusal; and the Parquet writer's pyarrow style read back by the engine. lerobot loading the export and
# equality with the Python reference: tests/test_robot_export_native.py. Datasets come from the Hugging Face cache (skipped when absent).
# F-229 review: info.json paths that would make the export write through a link into the source (a video path onto meta/stats.json, a data
# path onto a camera's video or into meta/) are refused and the source's bytes stay; an error mid-write leaves `out` as it was; the
# per-episode stats are list<double> (exact float64) and the cameras' are the source's, exactly; the reader's exact mode reads (C, 1, 1).
from std.os import getenv, listdir, makedirs, lstat
from std.os.path import exists, isfile, isdir, realpath
from std.ffi import external_call
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from omxcore import Table, INT, TEXT, FLOAT, VECTOR, F32_COLUMN, VEC_F64, VEC_I64, VEC_F64_C11, write_parquet, read_parquet, ParquetStyle, nvdec_available
from omxcore.parquet import read_parquet_exact
from omxcore.robot.readers.lerobot import open_lerobot, frames, LeRobotDataset
from omxcore.robot.export import export, export_moments, ExportResult, _export_ctx
from omxcore.robot.errors import fail, code_of, OMX_E_ARG, OMX_E_IO
from omxcore.robot.json import parse_json, json_string, J_OBJ


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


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


def test_style() raises:
    """The pyarrow style reads back as the same table: FLOAT of 32-bit floats, VECTOR as list<float>, TEXT as list<string>, nulls."""
    var t = Table()
    var a = t.add_column("i", INT)
    var b = t.add_column("ts", FLOAT, scale=F32_COLUMN)
    var c = t.add_vector_column("v", 3)
    var d = t.add_column("tasks", TEXT)
    var e = t.add_column("f", FLOAT)
    for r in range(100):
        if r == 7:
            t.append_null(a)
        else:
            t.append(a, Int64(r * 3))
        t.append_float(b, Float64(Float32(Float64(r) / 30.0)))
        t.append_vector(c, [Float32(r), Float32(-r) / 7.0, 1.5])
        if r == 9:
            t.append_null(d)
        else:
            t.append_text(d, "task " + String(r % 4) + " é")
        t.append_float(e, Float64(r) / 3.0)
    write_parquet("style.parquet", t, style=ParquetStyle.like_pyarrow(["tasks"]))
    var back = read_parquet("style.parquet")
    ref u = back.table
    expect(u.rows() == 100 and u.columns() == 5, "rows and columns back")
    expect(u.kind(1) == FLOAT and u.scale(1) == F32_COLUMN, "the 32-bit float column reads back as one")
    expect(u.kind(2) == VECTOR and u.dim(2) == 3, "the vector reads back as VECTOR(3)")
    expect(u.kind(3) == TEXT, "the list<string> reads back as TEXT")
    for r in range(100):
        expect(u.is_null(0, r) == (r == 7), "INT nulls")
        if r != 7:
            expect(u.get(0, r) == Int64(r * 3), "INT values")
        expect(u.get_float(1, r) == Float64(Float32(Float64(r) / 30.0)), "float32 values exact")
        expect(u.vector(2, r)[1] == Float32(-r) / 7.0, "vector values")
        expect(u.is_null(3, r) == (r == 9), "TEXT list nulls")
        if r != 9:
            expect(u.text_of(3, Int(u.get(3, r))) == "task " + String(r % 4) + " é", "TEXT list values")
        expect(u.get_float(4, r) == Float64(r) / 3.0, "float64 values")
    expect(json_string('a"b\\c\nd\x01') == '"a\\"b\\\\c\\nd\\u0001"', "json_string escapes: " + json_string('a"b\\c\nd\x01'))
    var j = parse_json('{"a": [1.50, 2e3],  "b": {"c" : "x"}}')
    expect(j.raw(j.get(0, "a")) == "[1.50, 2e3]" and j.raw(j.get(0, "b")) == '{"c" : "x"}', "raw text of a node")


def refused(ds: LeRobotDataset, eps: List[Int], dest: String, needle: String) raises:
    try:
        _ = export(ds, eps, dest)
    except e:
        expect(needle in String(e), "export refusal mentions `" + needle + "`: " + String(e))
        return
    raise Error("FAILED: export accepted (" + needle + ")")


def refused_range(ds: LeRobotDataset, ep: Int, a: Float64, b: Float64, needle: String) raises:
    try:
        _ = export_moments(ds, [ep], [a], [b], "never_written")
    except e:
        expect(needle in String(e), "range refusal mentions `" + needle + "`: " + String(e))
        expect(not exists("never_written"), "a refused export writes nothing")
        return
    raise Error("FAILED: export_moments accepted (" + needle + ")")


def same_file(a: String, b: String) raises -> Bool:
    var fa = open(a, "r")
    var fb = open(b, "r")
    var x = fa.read_bytes()
    var y = fb.read_bytes()
    fa^.close()
    fb^.close()
    if len(x) != len(y):
        return False
    for i in range(len(x)):
        if x[i] != y[i]:
            return False
    return True


def check_export(name: String, picked: List[Int]) raises:
    var root = snapshot(name)
    if root.byte_length() == 0:
        print("skip: " + name + " is not in the Hugging Face cache")
        return
    var ds = open_lerobot(root)
    var dest = "out_" + name
    var r = export(ds, picked, dest)
    print(name + ": exported " + String(r.episodes) + " episodes, " + String(r.frames) + " frames, " + String(r.videos_linked) +
          " videos linked, " + String(r.videos_copied) + " copied in " + String(r.seconds * 1000.0) + " ms")
    expect(r.episodes == len(picked), "episodes counted")
    if ds.data_files > len(picked):
        expect(not ds.frames_loaded(), name + ": export pruned shards without loading all frames")
    var got = open_lerobot(dest)
    var got_ep = got.episodes_table()
    var ds_ep = ds.episodes_table()
    expect(got.total_episodes == len(picked) and got_ep.rows() == len(picked), "info.json and the episodes file: the export's episodes")
    var src = ds.frames_table()
    var out = got.frames_table()
    expect(got.total_frames == r.frames and out.rows() == r.frames, "info.json's total_frames")
    expect(got.fps == ds.fps and len(got.cameras) == len(ds.cameras), "fps and cameras kept")
    var s_ei = src.column("episode_index")
    var s_fi = src.column("frame_index")
    var o_ix = out.column("index")
    var o_ei = out.column("episode_index")
    var o_fi = out.column("frame_index")
    var at = 0
    for new in range(len(picked)):
        var e = picked[new]
        var length = Int(ds_ep.get(ds_ep.column("length"), ds.episode_row(e)))
        expect(got_ep.get(got_ep.column("length"), new) == Int64(length), "an episode's length")
        expect(got_ep.text_of(got_ep.column("task"), Int(got_ep.get(got_ep.column("task"), new))) ==
               ds_ep.text_of(ds_ep.column("task"), Int(ds_ep.get(ds_ep.column("task"), ds.episode_row(e)))), "the task")
        var rows = List[Int]()                               # the source rows of e, by frame_index
        for q in range(src.rows()):
            if src.get(s_ei, q) == Int64(e):
                rows.append(q)
        expect(len(rows) == length, "the source's rows of the episode")
        for k in range(length):
            var q = -1
            for w in rows:
                if src.get(s_fi, w) == Int64(k):
                    q = w
            expect(q >= 0, "frame_index " + String(k) + " in the source")
            expect(out.get(o_ix, at) == Int64(at) and out.get(o_ei, at) == Int64(new) and out.get(o_fi, at) == Int64(k), "renumbered")
            for c in range(src.columns() - 2 * len(ds.cameras)):
                var nm = src.name(c)
                if nm == "index" or nm == "episode_index":
                    continue
                var oc = out.column(nm)
                expect(out.kind(oc) == src.kind(c) and out.scale(oc) == src.scale(c), "column `" + nm + "` kind")
                if src.kind(c) == VECTOR:
                    for d in range(src.dim(c)):
                        expect(out.vector(oc, at)[d].to_bits() == src.vector(c, q)[d].to_bits(), "`" + nm + "` bit for bit")
                else:
                    expect(out.get(oc, at) == src.get(c, q), "`" + nm + "` bit for bit")
            at += 1
        for cam in ds.cameras:                               # the same span of the same file
            var gs = got.video_span(cam, new)
            var ss = ds.video_span(cam, e)
            expect(gs[0] == ss[0] and gs[1] == ss[1], "the video span kept")
            var gf = got.video_file(cam, new)
            expect(same_file(gf, ds.video_file(cam, e)), "the video file byte for byte")
    var info = parse_json(open(dest + "/meta/info.json", "r").read())
    var splits = info.get(0, "splits")
    expect(info.string(info.get(splits, "train")) == "0:" + String(len(picked)), "splits")
    expect(info.get(0, "exported_from") >= 0 and info.get(0, "features") >= 0, "info.json's members")
    var st = parse_json(open(dest + "/meta/stats.json", "r").read())
    var act = st.get(0, "action")
    expect(act >= 0 and Int(st.number(st.child(st.get(act, "count"), 0))) == r.frames, "stats.json counts every exported row")
    expect(st.get(0, ds.cameras[0]) >= 0, "the cameras' stats copied")
    # refusals
    refused(ds, picked, dest, "not empty")
    refused(ds, [picked[0], picked[0]], "dup", "listed twice")
    refused(ds, [999999], "unknown", "no episode")
    refused(ds, List[Int](), "none", "no episodes")
    refused(ds, picked, root + "/meta/new_export", "inside the dataset")
    refused(ds, picked, realpath(root + "/meta") + "/../x", "inside the dataset")
    refused(ds, picked, dest + "/meta/info.json", "not a folder")
    refused(ds, picked, "a/b/../../c/../..", "`..` part")
    expect(not exists("dup") and not exists("unknown") and not exists("none"), "a refused export writes nothing")


def check_moments(name: String, ep: Int, a: Float64, b: Float64, ep2: Int) raises:
    var root = snapshot(name)
    if root.byte_length() == 0:
        print("skip: " + name + " is not in the Hugging Face cache")
        return
    var ds = open_lerobot(root)
    var dest = "moments_" + name
    var r = export_moments(ds, [ep, ep2, ep], [a, 0.0, b], [b, 1.0, b + 1.0], dest)
    var got = open_lerobot(dest)
    var got_ep = got.episodes_meta()
    expect(got_ep.rows() == 3, "three ranges, three episodes")
    var src = ds.frames_table()
    var ts_c = src.column("timestamp")
    var ei_c = src.column("episode_index")
    var want = 0
    var first_ts = 1e30
    for q in range(src.rows()):
        if src.get(ei_c, q) == Int64(ep):
            var t = src.get_float(ts_c, q)
            if t >= a and t < b:
                want += 1
                first_ts = min(first_ts, t)
    expect(got_ep.get(got_ep.column("length"), 0) == Int64(want), "the range's rows: t0 <= timestamp < t1")
    var o = got.frames_table()
    var o_ei = o.column("episode_index")
    var o_fi = o.column("frame_index")
    var o_ts = o.column("timestamp")
    expect(o.get(o_ei, 0) == 0 and o.get(o_fi, 0) == 0 and o.get_float(o_ts, 0) == 0.0, "re-based to frame 0 at 0 s")
    expect(o.get(o_fi, want - 1) == Int64(want - 1), "frame_index runs 0..n-1")
    var cam = ds.cameras[0]
    var gs = got.video_span(cam, 0)
    var ss = ds.video_span(cam, ep)
    expect(abs(gs[0] - (ss[0] + first_ts)) < 1e-9 and gs[1] <= ss[1] + 1e-9, "the span starts at the first kept frame")
    if not nvdec_available():
        print("skip moments frames: no NVDEC")
        return
    var ctx = DeviceContext()
    var times = List[Float64]()
    var src_times = List[Float64]()
    for k in [0, want // 2, want - 1]:
        times.append(o.get_float(o_ts, k))
        src_times.append(o.get_float(o_ts, k) + first_ts)
    var x = frames(got, 0, times, cam, ctx)
    var y = frames(ds, ep, src_times, cam, ctx)
    var hw = ds.frame_size(cam, ep, ctx)
    var n = 3 * 3 * hw[0] * hw[1]
    var hx = List[UInt8](length=n, fill=0)
    var hy = List[UInt8](length=n, fill=0)
    ctx.enqueue_copy(dst_ptr=hx.unsafe_ptr(), src_buf=x)
    ctx.enqueue_copy(dst_ptr=hy.unsafe_ptr(), src_buf=y)
    ctx.synchronize()
    var same = True
    for i in range(n):
        if hx[i] != hy[i]:
            same = False
            break
    expect(same, "a range's frames equal the source's at the same times")
    refused_range(ds, ep, b, a, "t1 must be after t0")
    refused_range(ds, ep, a, Float64(from_bits=UInt64(0x7FF8000000000000)), "NaN")
    refused_range(ds, ep, 1e6, 1e6 + 1.0, "holds no frames")
    refused_range(ds, 999999, 0.0, 1.0, "no episode")
    print(name + ": moments exported " + String(r.frames) + " frames in " + String(r.seconds * 1000.0) + " ms")


def time_export(name: String, n: Int) raises:
    var root = snapshot(name)
    if root.byte_length() == 0:
        return
    var ds = open_lerobot(root)
    var ep = ds.episodes_meta()
    var eps = List[Int]()
    for i in range(min(n, ep.rows())):
        eps.append(Int(ep.get(ep.column("episode_index"), i)))
    var r = export(ds, eps, "timed_" + name + "_" + String(n))
    print(name + ": " + String(len(eps)) + " episodes, " + String(r.frames) + " frames exported in " + String(r.seconds * 1000.0) + " ms")


def read_all(path: String) raises -> List[UInt8]:
    var f = open(path, "r")
    var b = f.read_bytes()
    f^.close()
    return b^


def put(path: String, text: String) raises:
    var f = open(path, "w")
    f.write(text)
    f^.close()


def place(src: String, dst: String, link: Bool) raises:
    """`dst` a hard link to the real file of `src` (`link`), else a byte copy (a file the export could write through must be a copy here, so
    a regression cannot reach the Hugging Face cache)."""
    makedirs(dst[byte=:dst.rfind("/").or_else(-1)], exist_ok=True)
    var s = realpath(src)
    var d = dst
    if link and external_call["link", Int32](s.as_c_string_span().ptr(), d.as_c_string_span().ptr()) == 0:
        return
    var b = read_all(s)
    var f = open(dst, "w")
    f.write_bytes(Span(b))
    f^.close()


def so100_copy(root: String, dst: String, video_path: String, data_path: String) raises -> String:
    """A copy of SO-100 pick-place (videos and Parquet hard-linked, meta/stats.json copied) whose info.json names these templates."""
    var files: List[String] = ["meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet", "data/chunk-000/file-000.parquet",
                               "videos/observation.images.top/chunk-000/file-000.mp4", "videos/observation.images.wrist/chunk-000/file-000.mp4"]
    for f in files:
        place(root + "/" + f, dst + "/" + f, True)
    place(root + "/meta/stats.json", dst + "/meta/stats.json", False)
    var info = String(unsafe_from_utf8=Span(read_all(root + "/meta/info.json")))
    info = info.replace('"videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"', '"' + video_path + '"')
    info = info.replace('"data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"', '"' + data_path + '"')
    put(dst + "/meta/info.json", info)
    return dst


def same_bytes(a: List[UInt8], b: List[UInt8]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def test_no_write_through_links() raises:
    """The reviewer's probes: a video path onto meta/stats.json, a data path onto a camera's MP4 or into meta/: refused before anything is
    written, the source's files unchanged; an error mid-write (the data file's folder is a video file) leaves no `out`."""
    var root = snapshot("svla_so100_pickplace")
    if root.byte_length() == 0:
        print("skip: svla_so100_pickplace is not in the Hugging Face cache")
        return
    var std_v = String("videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
    var std_d = String("data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    var cases: List[String] = ["meta/stats.json", std_v, std_v, "videos/./{video_key}//chunk-{chunk_index:03d}/file-{file_index:03d}.mp4", "meta/{video_key}.mp4"]
    var datas: List[String] = [std_d, "videos/observation.images.top/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                               "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "meta/x.parquet", std_d]
    var needles: List[String] = ["not a .mp4 file", "not a .parquet file", "under meta/", "under meta/", "under meta/"]
    for i in range(len(cases)):
        var src = so100_copy(root, "probe_src_" + String(i), cases[i], datas[i])
        var before = read_all(src + "/meta/stats.json")
        var data_before = read_all(src + "/data/chunk-000/file-000.parquet")
        var ds = open_lerobot(src)
        refused(ds, [0], "probe_out_" + String(i), needles[i])
        expect(not exists("probe_out_" + String(i)), "a refused export writes nothing (probe " + String(i) + ")")
        expect(same_bytes(read_all(src + "/meta/stats.json"), before), "the source's meta/stats.json unchanged (probe " + String(i) + ")")
        expect(same_bytes(read_all(src + "/data/chunk-000/file-000.parquet"), data_before), "the source's data file unchanged")
    # `.` and empty parts: the same files, written at the normalised paths
    var src = so100_copy(root, "probe_dots", "videos/./{video_key}//chunk-{chunk_index:03d}/file-{file_index:03d}.mp4", "./data//chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    var r = export(open_lerobot(src), [0, 3], "probe_dots_out")
    expect(r.videos_linked + r.videos_copied == 2 and isfile("probe_dots_out/data/chunk-000/file-000.parquet") and
           isfile("probe_dots_out/videos/observation.images.top/chunk-000/file-000.mp4"), "normalised output paths")
    expect(not exists("probe_dots_out/.omx-export-tmp"), "the staging folder is gone")
    # no {video_key}: both cameras name one file, which is written once
    src = so100_copy(root, "probe_one", "videos/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4", std_d)
    place(root + "/videos/observation.images.top/chunk-000/file-000.mp4", src + "/videos/chunk-000/file-000.mp4", True)
    r = export(open_lerobot(src), [0], "probe_one_out")
    expect(r.videos_linked + r.videos_copied == 1, "two cameras on one file: written once")
    # an error mid-write: the data file's folder would be the top camera's MP4, which is already written. `out` new: gone again;
    # `out` an empty folder: empty again
    src = so100_copy(root, "probe_mid", std_v, "videos/observation.images.top/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4/d.parquet")
    var ds = open_lerobot(src)
    refused(ds, [0], "probe_mid_out/a/b", "OMX_E_IO")
    expect(not exists("probe_mid_out"), "a failed export removes what it wrote, and the folders it made")
    makedirs("probe_mid_empty")
    refused(ds, [0], "probe_mid_empty", "OMX_E_IO")
    expect(isdir("probe_mid_empty") and len(listdir("probe_mid_empty")) == 0, "a failed export into an empty folder leaves it empty")
    # meta/stats.json a link to JSON outside the dataset: refused, not copied (read through the trust rule)
    src = so100_copy(root, "probe_stats", std_v, std_d)
    put("probe_secret.json", '{"observation.images.top": {"secret": [1]}}')
    var target = realpath("probe_secret.json")
    var at = src + "/meta/stats.json"
    _ = external_call["unlink", Int32](at.as_c_string_span().unsafe_ptr())
    expect(external_call["symlink", Int32](target.as_c_string_span().unsafe_ptr(), at.as_c_string_span().unsafe_ptr()) == 0, "symlink")
    refused(open_lerobot(src), [0], "probe_stats_out", "OMX_E_FORMAT")
    expect(not exists("probe_stats_out"), "nothing written")
    print("ok: no write through a link; paths refused; rollback")


def test_exact_stats() raises:
    """Per-episode stats are list<double> (exact float64) and list<int64> counts; the cameras' are the source episode's (C, 1, 1), exact."""
    var root = snapshot("svla_so100_pickplace")
    if root.byte_length() == 0:
        return
    var ds = open_lerobot(root)
    _ = export(ds, [31, 4], "exact_out")
    var names: List[String] = ["episode_index", "stats/action/mean", "stats/action/count", "stats/observation.images.top/mean",
                               "stats/observation.images.top/count"]
    var got = read_parquet_exact("exact_out/meta/episodes/chunk-000/file-000.parquet", names)
    var src = read_parquet_exact(root + "/meta/episodes/chunk-000/file-000.parquet", names)
    ref g = got.table
    ref t = src.table
    expect(g.scale(1) == VEC_F64 and g.scale(2) == VEC_I64 and g.scale(3) == VEC_F64 and g.dim(3) == 3, "list<double>, list<int64>, (3, 1, 1)")
    var picked: List[Int] = [31, 4]
    for i in range(2):
        var sr = -1
        for r in range(t.rows()):
            if t.get(0, r) == Int64(picked[i]):
                sr = r
        for k in range(3):
            expect(g.cols[3].vecs64[i * 3 + k].to_bits() == t.cols[3].vecs64[sr * 3 + k].to_bits(), "camera stats copied exactly")
        expect(g.cols[4].vecs64[i] == t.cols[4].vecs64[sr], "camera count copied")
        var ep = ds.episodes_meta()
        var fr = ds.frames_table()
        var length = Int(ep.get(ep.column("length"), ds.episode_row(picked[i])))
        expect(g.cols[2].vecs64[i] == Float64(length), "count is the rows")
        var a = fr.column("action")                 # the mean of dimension 0 in float64, as the export computes it
        var ei = fr.column("episode_index")
        var sum = 0.0
        var n = 0
        for r in range(fr.rows()):
            if fr.get(ei, r) == Int64(picked[i]):
                sum += Float64(fr.vector(a, r)[0])
                n += 1
        expect(g.cols[1].vecs64[i * 6] == sum / Float64(n), "action mean in float64, not rounded to float32")
    # the writer's three exact list types read back by the exact reader
    var w = Table()
    var c1 = w.add_vector_column("f", 2, VEC_F64)
    var c2 = w.add_vector_column("i", 1, VEC_I64)
    var c3 = w.add_vector_column("c", 3, VEC_F64_C11)
    for r in range(5):
        w.append_vector64(c1, [Float64(r) / 3.0, -1e300])
        w.append_vector64(c2, [Float64(r * 1000003)])
        if r == 2:
            w.append_null(c3)
        else:
            w.append_vector64(c3, [0.1 * Float64(r), 0.2, 1.0 / 7.0])
    write_parquet("exact.parquet", w, style=ParquetStyle.like_pyarrow())
    var back = read_parquet_exact("exact.parquet", ["f", "i", "c"])
    ref b = back.table
    expect(b.rows() == 5 and b.dim(0) == 2 and b.dim(2) == 3 and b.scale(1) == VEC_I64, "exact lists back")
    for r in range(5):
        expect(b.cols[0].vecs64[2 * r] == Float64(r) / 3.0 and b.cols[0].vecs64[2 * r + 1] == -1e300, "float64 exact")
        expect(b.cols[1].vecs64[r] == Float64(r * 1000003), "int64 exact")
        expect(b.is_null(2, r) == (r == 2), "a NULL (C, 1, 1) row")
        if r != 2:
            expect(b.cols[2].vecs64[3 * r + 2] == 1.0 / 7.0, "(C, 1, 1) exact")
    try:
        write_parquet("exact_engine.parquet", w)
        raise Error("FAILED: exact lists written in the engine's layout")
    except e:
        expect("pyarrow style" in String(e), "exact lists: the pyarrow style only: " + String(e))
    print("ok: exact per-episode stats")


def test_export_ctx_keeps_codes() raises:
    """F-229 re-review: a coded refusal raised while writing was re-wrapped as OMX_E_IO with its code twice
    ("OMX_E_IO: export: OMX_E_ARG: export: two outputs at ..."): the code is kept once, an uncoded error gets the default."""
    var kept = _export_ctx(fail(OMX_E_ARG, "two outputs at `x`"), OMX_E_IO)
    expect(code_of(kept) == OMX_E_ARG and String(kept).count("OMX_E_") == 1 and "export: two outputs" in String(kept), "kept: " + String(kept))
    var plain = _export_ctx(Error("Can not create directory: x"), OMX_E_IO)
    expect(code_of(plain) == OMX_E_IO and String(plain).startswith("OMX_E_IO: export: "), "default: " + String(plain))


def main() raises:
    test_export_ctx_keeps_codes()
    test_style()
    test_no_write_through_links()
    test_exact_stats()
    check_export("svla_so100_pickplace", [31, 4, 17])
    check_export("libero", [900, 12])
    check_moments("svla_so100_pickplace", 4, 1.0, 3.0, 17)
    check_moments("libero", 12, 0.5, 2.0, 900)
    time_export("svla_so100_pickplace", 9)
    time_export("libero", 9)
    time_export("libero", 100)
    print("ok")
