# F-229: a LeRobot v3 dataset exported by the engine (omxcore/robot/export.mojo) and opened again by the engine's reader: rows, renumbering,
# tasks, info.json totals, stats.json, video files linked byte for byte; the moments form (rows sliced, re-based, frames on the GPU equal the
# source's at the same times); every refusal; and the Parquet writer's pyarrow style read back by the engine. lerobot loading the export and
# equality with the Python reference: tests/test_robot_export_native.py. Datasets come from the Hugging Face cache (skipped when absent).
from std.os import getenv, listdir, makedirs
from std.os.path import exists, isfile, realpath
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from omxcore import Table, INT, TEXT, FLOAT, VECTOR, F32_COLUMN, write_parquet, read_parquet, ParquetStyle, nvdec_available
from omxcore.robot.readers.lerobot import open_lerobot, frames, LeRobotDataset
from omxcore.robot.export import export, export_moments, ExportResult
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
    fa.close()
    fb.close()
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
    var got = open_lerobot(dest)
    expect(got.total_episodes == len(picked) and got.episodes.rows() == len(picked), "info.json and the episodes file: the export's episodes")
    expect(got.total_frames == r.frames and got.frames.rows() == r.frames, "info.json's total_frames")
    expect(got.fps == ds.fps and len(got.cameras) == len(ds.cameras), "fps and cameras kept")
    var src = ds.frames
    var out = got.frames
    var s_ei = src.column("episode_index")
    var s_fi = src.column("frame_index")
    var o_ix = out.column("index")
    var o_ei = out.column("episode_index")
    var o_fi = out.column("frame_index")
    var at = 0
    for new in range(len(picked)):
        var e = picked[new]
        var length = Int(ds.episodes.get(ds.episodes.column("length"), ds.episode_row(e)))
        expect(got.episodes.get(got.episodes.column("length"), new) == Int64(length), "an episode's length")
        expect(got.episodes.text_of(got.episodes.column("task"), Int(got.episodes.get(got.episodes.column("task"), new))) ==
               ds.episodes.text_of(ds.episodes.column("task"), Int(ds.episodes.get(ds.episodes.column("task"), ds.episode_row(e)))), "the task")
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
    expect(got.episodes.rows() == 3, "three ranges, three episodes")
    var src = ds.frames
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
    expect(got.episodes.get(got.episodes.column("length"), 0) == Int64(want), "the range's rows: t0 <= timestamp < t1")
    var o = got.frames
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
    var eps = List[Int]()
    for i in range(min(n, ds.episodes.rows())):
        eps.append(Int(ds.episodes.get(ds.episodes.column("episode_index"), i)))
    var r = export(ds, eps, "timed_" + name + "_" + String(n))
    print(name + ": " + String(len(eps)) + " episodes, " + String(r.frames) + " frames exported in " + String(r.seconds * 1000.0) + " ms")


def main() raises:
    test_style()
    check_export("svla_so100_pickplace", [31, 4, 17])
    check_export("libero", [900, 12])
    check_moments("svla_so100_pickplace", 4, 1.0, 3.0, 17)
    check_moments("libero", 12, 0.5, 2.0, 900)
    time_export("svla_so100_pickplace", 9)
    time_export("libero", 9)
    time_export("libero", 100)
    print("ok")
