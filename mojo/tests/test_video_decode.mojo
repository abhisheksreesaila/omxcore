# F-226: MP4 demux and NVDEC decode in Mojo. The pixel oracle is PyAV (tests/test_robot_frames_native.py); this test
# checks what needs no Python: the conversion kernel against the formula on the CPU, the demuxer's sample table for a
# known file, and that every route to a frame (one batch, one time at a time, out of order, repeated, dense forward
# decoding) gives the same bytes. Skips cleanly without the LeRobot file in the Hugging Face cache or without NVDEC.
from std.os import getenv, listdir
from std.os.path import exists
from std.math import ceildiv
from max.gpu.host import DeviceContext, DeviceBuffer
from omxcore.robot.video.mp4 import open_mp4_video
from omxcore.robot.video.nvdec import VideoDecoder, nvdec_available
from omxcore.robot.video.decode import decode_frames
from omxcore.robot.video.decoder import FrameDecoder, OpenDecoders, DecoderSource, frames_side_by_side, engine_context
from omxcore.robot.plugins import decoder_entries, decodes
from omxcore.robot.video.convert import nv12_to_rgb_kernel


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def _so100() -> String:
    var hub = getenv("HOME") + "/.cache/huggingface/hub/datasets--lerobot--svla_so100_pickplace/snapshots/728583b5eaf9e739a7f119e2def466fa1d552402"
    return hub + "/videos/observation.images.top/chunk-000/file-000.mp4"


def _host(ctx: DeviceContext, buf: DeviceBuffer[DType.uint8], n: Int) raises -> List[UInt8]:
    var out = List[UInt8](length=n, fill=0)
    ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=buf)
    ctx.synchronize()
    return out^


def _frame(xs: List[UInt8], i: Int, size: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=size)
    for k in range(i * size, (i + 1) * size):
        out.append(xs[k])
    return out^


def _same(a: List[UInt8], b: List[UInt8]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def test_kernel(ctx: DeviceContext) raises:
    """NV12 with a pitch wider than the picture, BT.601 limited range, against the same formula on the CPU."""
    var w = 6
    var h = 4
    var pitch = 8
    var nv12 = List[UInt8](length=pitch * h * 3 // 2, fill=0)
    for y in range(h):
        for x in range(w):
            nv12[y * pitch + x] = UInt8((y * 61 + x * 37 + 16) % 236 + 16)
    for y in range(h // 2):
        for x in range(w // 2):
            nv12[pitch * h + y * pitch + 2 * x] = UInt8((x * 90 + y * 50 + 30) % 225 + 16)
            nv12[pitch * h + y * pitch + 2 * x + 1] = UInt8((x * 40 + y * 120 + 200) % 225 + 16)
    var src = ctx.enqueue_create_buffer[DType.uint8](len(nv12))
    ctx.enqueue_copy(dst_buf=src, src_ptr=nv12.unsafe_ptr())
    var dst = ctx.enqueue_create_buffer[DType.uint8](3 * w * h)
    ctx.enqueue_function[nv12_to_rgb_kernel](Int64(Int(src.unsafe_ptr())), Int64(pitch), Int64(pitch * h),
                                             Int64(Int(dst.unsafe_ptr())), Int64(w), Int64(h), Int64(0), Int64(0),
                                             grid_dim=1, block_dim=256)
    var got = _host(ctx, dst, 3 * w * h)            # synchronizes: the upload from `nv12` is done, and nv12 is read below
    var worst = 0
    for y in range(h):
        for x in range(w):
            var l = (Float64(nv12[y * pitch + x]) - 16.0) * 1.164383
            var c = pitch * h + (y // 2) * pitch + (x // 2) * 2
            var u = Float64(nv12[c]) - 128.0
            var v = Float64(nv12[c + 1]) - 128.0
            var want = List[Float64]()
            want.append(l + 1.596027 * v)
            want.append(l - 0.391762 * u - 0.812968 * v)
            want.append(l + 2.017232 * u)
            for ch in range(3):
                var e = Int(min(max(want[ch], 0.0), 255.0))
                var g = Int(got[ch * w * h + y * w + x])
                worst = max(worst, abs(e - g))
    expect(worst <= 1, "kernel: NV12 -> RGB within 1 of the CPU formula (worst " + String(worst) + ")")
    print("ok kernel (worst difference", worst, ")")


def test_demux(path: String) raises:
    var v = open_mp4_video(path)
    expect(v.codec == "av01" and v.width == 640 and v.height == 480, "demux: av01 640x480")
    expect(v.timescale == 15360, "demux: timescale 15360")
    expect(v.samples() == 19631, "demux: 19631 samples, got " + String(v.samples()))
    expect(v.keyframes() == 9829, "demux: 9829 keyframes, got " + String(v.keyframes()))
    expect(len(v.config) == 13 and v.config[0] == 0x0A, "demux: av1C holds one sequence header OBU (13 bytes)")
    expect(v.offset[0] == 48 and v.size[0] == 30393 and v.pts[0] == 0 and v.key[0], "demux: sample 0")
    expect(v.offset[1] == 30441 and v.size[1] == 40 and v.pts[1] == 512 and not v.key[1], "demux: sample 1")
    expect(v.played_at(0.0) == 0 and v.played_at(-3.0) == 0, "played_at: before the first frame -> the first")
    expect(v.played_at(512.0 / 15360.0) == 1 and v.played_at(1023.0 / 15360.0) == 1, "played_at: the frame whose interval holds t")
    expect(v.seconds(v.end) > 654.36 and v.seconds(v.end) < 654.37, "demux: the video ends at 654.37 s")
    expect(v.played_at(v.seconds(v.end) - 1e-3) == v.samples() - 1, "played_at: just before the end -> the last")
    var late = False
    try:
        _ = v.played_at(v.seconds(v.end) + 0.01)
    except e:
        late = "past the end" in String(e)
    expect(late, "played_at: past the end raises (no silent clamping)")
    var nan = False
    var inf = Float64.MAX * 2.0
    try:
        _ = v.played_at(inf - inf)
    except e:
        nan = "NaN" in String(e)
    expect(nan, "played_at: NaN raises")
    expect(v.key_before(1) == 0 and v.key_before(2) == 2, "key_before")
    var refused = False
    try:
        _ = open_mp4_video("test_video_decode_not_mp4.txt")
    except e:
        refused = "couldn't open" in String(e)
    expect(refused, "demux: a missing file raises a clear error")
    with open("not_mp4.bin", "w") as f:
        f.write("this is not a video file at all, just text")
    refused = False
    try:
        _ = open_mp4_video("not_mp4.bin")
    except e:
        refused = "not an MP4" in String(e)
    expect(refused, "demux: a non-MP4 file raises 'not an MP4'")
    print("ok demux")


def test_decode(path: String, ctx: DeviceContext) raises:
    var dec = VideoDecoder(path, ctx)
    var w = dec.width()
    var h = dec.height()
    var size = 3 * w * h
    expect(w == 640 and h == 480, "decode: 640x480")
    # a batch with repeats, out of order, before the start and past the end
    var times: List[Float64] = [2.25, 0.5, 0.0, 10.0, 0.5, -1.0, 654.3, 3.0 + 1.0 / 30.0]
    var batch = _host(ctx, dec.frames(times), len(times) * size)
    # each time alone (a fresh seek every call)
    for i in range(len(times)):
        var one: List[Float64] = [times[i]]
        var alone = _host(ctx, dec.frames(one), size)
        expect(_same(_frame(batch, i, size), alone), "decode: frame " + String(i) + " in a batch equals the same time alone")
    expect(_same(_frame(batch, 1, size), _frame(batch, 4, size)), "decode: a repeated time gives the same frame")
    expect(_same(_frame(batch, 2, size), _frame(batch, 5, size)), "decode: a time before the start gives the first frame")
    # dense forward decoding (no seeks) reaches the same bytes as a seek to a non-keyframe
    var dense = List[Float64]()
    for k in range(0, 120):
        dense.append(Float64(k) / 30.0)
    var seeks0 = dec.seeks
    var run = _host(ctx, dec.frames(dense), len(dense) * size)
    expect(dec.seeks - seeks0 == 1, "decode: one forward run seeks once, got " + String(dec.seeks - seeks0))
    expect(_same(_frame(run, 15, size), _frame(batch, 1, size)), "decode: 0.5 s by a forward run equals 0.5 s by a seek")
    expect(_same(_frame(run, 91, size), _frame(batch, 7, size)), "decode: frame 91 (not a keyframe) by a run equals by a seek")
    # not all one colour (a decoder that returned blank frames would pass the comparisons above)
    var lo = 255
    var hi = 0
    for k in range(0, size, 997):
        lo = min(lo, Int(batch[k]))
        hi = max(hi, Int(batch[k]))
    expect(hi - lo > 64, "decode: frames have content (range " + String(lo) + ".." + String(hi) + ")")
    # a time past the end raises before anything is decoded, and the session goes on working
    var refused = False
    try:
        _ = dec.frames([Float64(0.5), Float64(1e9)])
    except e:
        refused = "past the end" in String(e)
    expect(refused, "decode: a time past the end raises")
    var again = _host(ctx, dec.frames([Float64(0.5)]), size)
    expect(_same(again, _frame(batch, 1, size)), "decode: the session works after a refused batch")
    var once = _host(ctx, decode_frames(path, [Float64(2.25)], ctx), size)
    expect(_same(once, _frame(batch, 0, size)), "decode_frames equals the session")
    print("ok decode (seeks", dec.seeks, "samples fed", dec.fed, ")")


struct Counting(DecoderSource):
    """Decoders kept as a dataset keeps them, counting how many are in the middle of a batch whenever one more is asked for."""
    var open: OpenDecoders
    var limit: Int
    var most: Int                # with the one about to start
    var midway: Int              # the most that had sent samples of their batch and not finished it, at such a moment

    var decoder: String
    var serial: Bool             # its plugin is not thread safe

    def __init__(out self, limit: Int, decoder: String = "auto"):
        self.decoder = decoder
        self.serial = False
        self.open = OpenDecoders(limit)
        self.limit = limit
        self.most = 0
        self.midway = 0

    def busy(self) -> Int:
        var n = 0
        for a in self.open._dec:
            n += Int(UnsafePointer[FrameDecoder, MutAnyOrigin](unsafe_from_address=a)[].busy())
        return n

    def open_decoder(mut self, path: String, ctx: DeviceContext, part: Int = 0) raises -> UnsafePointer[FrameDecoder, MutAnyOrigin]:
        self.most = max(self.most, self.busy() + 1)
        if self.decoder != "auto":
            var kept = self.open.find(path, part)
            var p = kept.value() if kept else self.open.keep(path, FrameDecoder(path, ctx, self.decoder), part)
            p[]._p()[].safe = not self.serial
            return p
        var midway = 0
        for a in self.open._dec:
            midway += Int(UnsafePointer[FrameDecoder, MutAnyOrigin](unsafe_from_address=a)[]._n()[]._at > 0)
        self.midway = max(self.midway, midway)
        var d = self.open.find(path, part)
        if d:
            return d.value()
        return self.open.keep(path, FrameDecoder(path, ctx), part)

    def nvdec_engines(mut self, d: FrameDecoder) -> Int:
        return self.open.engines(d)

    def decoders_at_once(self, engines: Int) -> Int:
        return min(self.limit, max(self.limit // 2, engines))

    def size_error(self, path: String, camera: String, have_w: Int, have_h: Int, w: Int, h: Int) -> Error:
        return Error("another size")


def test_side_by_side(path: String, ctx: DeviceContext) raises:
    """F-269: with several engines, several decoders have a batch under way at the same time (counted; this card's own number of engines
    does not matter), and every frame is the one a decoder alone gives, whatever the number of engines, files and decoders kept."""
    var alone = VideoDecoder(path, ctx)
    var h = alone.height()
    var w = alone.width()
    var size = 3 * h * w
    # one file under six names, rows of all of them mixed, dense and scattered, some repeated
    var names = List[String]()
    for i in range(6):
        names.append(path.replace("/chunk-000/", "/" * (i + 1) + "chunk-000/"))
    var which = List[Int]()
    var at = List[Float64]()
    for i in range(90):
        which.append((i * 5) % 6)
        at.append(Float64((i * 37) % 700) / 30.0 + 0.01)
    var want = _host(ctx, alone.frames(at), len(at) * size)
    var files = (names^, which^)
    # (engines, decoders kept, how many must be at work together)
    var cases: List[List[Int]] = [[1, 16, 1], [3, 16, 6], [4, 3, 3], [2, 2, 2], [7, 16, 6], [7, 4, 4], [0, 16, 0]]
    for c in cases:
        var src = Counting(c[1])
        for round in range(2):                            # the second with the decoders the first left
            var buf = ctx.enqueue_create_buffer[DType.uint8](len(at) * size)
            _ = frames_side_by_side(src, files, at, "cam", h, w, buf, ctx, c[0])
            expect(_same(_host(ctx, buf, len(at) * size), want), "side by side: the frames of one decoder alone")
        expect(c[2] == 0 or src.most == c[2], "side by side: " + String(src.most) + " decoders at work together, not " + String(c[2]))
        # three at a time, six files: when the fourth starts, the other two are midway (one after another, neither has begun)
        expect(c[1] != 3 or src.midway == 2, "side by side: " + String(src.midway) + " decoders midway when another starts")
        expect(src.busy() == 0 and len(src.open) <= c[1], "side by side: none left at work, no more kept than allowed")

    # one long file: parts on several decoders, cut at keyframes (no picture is decoded twice), rows in any order
    var ts = List[Float64]()
    for i in range(300):
        ts.append(Float64((i * 7) % 300) / 30.0 + 0.01)
    var fed0 = alone.fed
    var long = _host(ctx, alone.frames(ts), len(ts) * size)
    var fed = alone.fed - fed0
    var one = (List[String](length=1, fill=path), List[Int](length=len(ts), fill=0))
    var src = Counting(16)
    var buf = ctx.enqueue_create_buffer[DType.uint8](len(ts) * size)
    _ = frames_side_by_side(src, one, ts, "cam", h, w, buf, ctx, 4)
    expect(_same(_host(ctx, buf, len(ts) * size), long), "one file on four decoders: the same frames")
    expect(src.most == 4 and len(src.open) == 4, "one file on four decoders: " + String(src.most) + " at work together")
    var sent = 0
    for a in src.open._dec:
        sent += UnsafePointer[FrameDecoder, MutAnyOrigin](unsafe_from_address=a)[].fed()
    expect(sent == fed, "one file on four decoders: " + String(sent) + " samples sent, one alone sends " + String(fed))

    # a loader's batch: 32 rows in a row, or anywhere in the file and in any order, in parts of 8
    for step in [1, 9, 37]:
        var bt = List[Float64]()
        for i in range(32):
            bt.append(Float64(100 + i * step % 331) / 30.0 + 0.01)
        var br = (List[String](length=1, fill=path), List[Int](length=32, fill=0))
        var small = ctx.enqueue_create_buffer[DType.uint8](32 * size)
        var few = Counting(16)
        _ = frames_side_by_side(few, br, bt, "cam", h, w, small, ctx, 4, part_rows=8)
        expect(few.most == 4, "a batch of 32 in parts of 8: " + String(few.most) + " at work together")
        expect(_same(_host(ctx, small, 32 * size), _host(ctx, alone.frames(bt), 32 * size)), "a batch of 32 in parts of 8: the same frames")
        var made = few.open.made()
        _ = frames_side_by_side(few, br, bt, "cam", h, w, small, ctx, 4, part_rows=8)
        expect(made == 4 and few.open.made() == made, "the next batch makes no decoder")
    # not split: 15 rows in parts of 8, 32 rows for a caller that is no loader, 32 rows on a card with one engine
    var plain: List[List[Int]] = [[15, 4, 8], [32, 4, 64], [32, 1, 8]]
    for c in plain:
        var pt = List[Float64]()
        for i in range(c[0]):
            pt.append(Float64(i) / 30.0 + 0.01)
        var pr = (List[String](length=1, fill=path), List[Int](length=c[0], fill=0))
        var pb = ctx.enqueue_create_buffer[DType.uint8](c[0] * size)
        var lone = Counting(16)
        _ = frames_side_by_side(lone, pr, pt, "cam", h, w, pb, ctx, c[1], part_rows=c[2])
        expect(lone.most == 1, String(c[0]) + " rows, " + String(c[1]) + " engines, parts of " + String(c[2]) + ": not split")

    # a file that fails while others are at work: the error comes out, nothing stays at work, and the next call is right
    buf = ctx.enqueue_create_buffer[DType.uint8](len(at) * size)
    var bad = at.copy()
    bad[89] = 1e9
    var refused = False
    try:
        _ = frames_side_by_side(src, files, bad, "cam", h, w, buf, ctx, 4)
    except e:
        refused = "past the end" in String(e)
    expect(refused and src.busy() == 0, "side by side: a time past the end raises and leaves nothing at work")
    _ = frames_side_by_side(src, files, at, "cam", h, w, buf, ctx, 4)
    expect(_same(_host(ctx, buf, len(at) * size), want), "side by side: right again after a refused call")
    refused = False
    try:
        _ = frames_side_by_side(src, files, at, "cam", h, w - 2, buf, ctx, 4)
    except e:
        refused = "another size" in String(e)
    expect(refused and src.busy() == 0, "side by side: pictures of another size are refused")
    print("ok side by side (", src.open.made(), "decoders made )")


def test_different_files(so100: String, ctx: DeviceContext) raises:
    """F-269: files with pictures of their own side by side (each frame from its file), two files on four engines split as well, and a
    file that fails while the others have pictures mapped: nothing stays at work and their decoders are handed on, not made again."""
    var hub = getenv("HOME") + "/.cache/huggingface/hub/datasets--lerobot--libero/snapshots"
    var names = List[String]()
    if exists(hub):
        for snap in listdir(hub):
            for i in range(6):
                var p = hub + "/" + String(snap) + "/videos/observation.images.image/chunk-000/file-00" + String(i) + ".mp4"
                if exists(p):
                    names.append(p)
            break
    if len(names) < 6:
        print("skip different files: LIBERO's videos are not in the Hugging Face cache")
        return
    comptime H = 256
    comptime W = 256
    var size = 3 * H * W
    var which = List[Int]()
    var at = List[Float64]()
    for i in range(6 * 40):
        which.append((i * 5) % 6)
        at.append(Float64((i * 37) % 700) / 10.0 + 0.01)
    var want = List[List[UInt8]]()                         # per file, its rows in order, from a decoder alone
    for f in range(6):
        var ts = List[Float64]()
        for i in range(len(at)):
            if which[i] == f:
                ts.append(at[i])
        want.append(_host(ctx, decode_frames(names[f], ts, ctx), len(ts) * size))
    var files = (names.copy(), which.copy())
    var src = Counting(3)
    var buf = ctx.enqueue_create_buffer[DType.uint8](len(at) * size)
    _ = frames_side_by_side(src, files, at, "cam", H, W, buf, ctx, 4)
    var got = _host(ctx, buf, len(at) * size)
    var seen = List[Int](length=6, fill=0)
    for i in range(len(at)):
        var f = which[i]
        expect(_same(_frame(got, i, size), _frame(want[f], seen[f], size)), "different files: row " + String(i) + " is from its own file")
        seen[f] += 1

    # two files on four engines: two parts each
    var two = List[Int]()
    var ts = List[Float64]()
    for i in range(2 * 150):
        two.append(i % 2)
        ts.append(Float64((i * 7) % 300) / 10.0 + 0.01)
    var pair: List[String] = [names[0], names[1]]
    var pairs = (pair^, two^)
    var one = Counting(16)
    var single = ctx.enqueue_create_buffer[DType.uint8](len(ts) * size)
    _ = frames_side_by_side(one, pairs, ts, "cam", H, W, single, ctx, 1)
    var split = Counting(16)
    var parts = ctx.enqueue_create_buffer[DType.uint8](len(ts) * size)
    _ = frames_side_by_side(split, pairs, ts, "cam", H, W, parts, ctx, 4)
    expect(one.most == 1 and split.most == 4 and len(split.open) == 4, "two files on four engines: four at work, " + String(split.most))
    expect(_same(_host(ctx, single, len(ts) * size), _host(ctx, parts, len(ts) * size)), "two files on four engines: the same frames")

    # the first file is short; the fourth, which starts when it ends, has pictures of another size: the second and third are midway
    var mixed: List[String] = [names[0], names[1], names[2], so100]
    var rows: List[Int] = [0, 3]
    var mt: List[Float64] = [0.01, 0.51]
    for i in range(200):
        rows.append(1 + i % 2)
        mt.append(Float64(i) / 10.0 + 0.01)
    var bad = Counting(3)
    var room = ctx.enqueue_create_buffer[DType.uint8](len(mt) * size)
    var refused = False
    try:
        _ = frames_side_by_side(bad, (mixed^, rows^), mt, "cam", H, W, room, ctx, 4)
    except e:
        refused = "another size" in String(e)
    expect(refused and bad.busy() == 0, "a file of another size: refused, nothing left at work")
    expect(bad.midway == 2, "a file of another size: the other two were midway, not " + String(bad.midway))
    var made = bad.open.made()
    var later: List[String] = [names[3], names[4]]
    var lw: List[Int] = [0, 1]
    var lt: List[Float64] = [1.01, 2.01]
    _ = frames_side_by_side(bad, (later^, lw^), lt, "cam", H, W, room, ctx, 4)
    expect(bad.open.made() == made, "the decoders of the files that did not fail are handed on (" + String(bad.open.made() - made) + " made again)")
    print("ok different files side by side")


def test_a_plugins_sessions_side_by_side(path: String, ctx: DeviceContext, name: String) raises:
    """F-279: a decoder plugin's sessions on threads of their own give the frames of one alone, over many files, parts of one, fewer
    decoders kept than files, and a call that fails for one file leaves every decoder free."""
    var alone = FrameDecoder(path, ctx, name)
    var h = alone.height()
    var w = alone.width()
    var size = 3 * h * w
    var names = List[String]()
    for i in range(6):
        names.append(path.replace("/chunk-000/", "/" * (i + 1) + "chunk-000/"))
    var which = List[Int]()
    var at = List[Float64]()
    for i in range(90):
        which.append((i * 5) % 6)
        at.append(Float64((i * 37) % 700) / 30.0 + 0.01)
    var want = _host(ctx, alone.frames(at), len(at) * size)
    var files = (names^, which^)
    var cases: List[List[Int]] = [[1, 16], [4, 16], [4, 3], [8, 2]]               # sessions, decoders kept
    for c in cases:
        var src = Counting(c[1], name)
        for _ in range(2):
            var buf = ctx.enqueue_create_buffer[DType.uint8](len(at) * size)
            _ = frames_side_by_side(src, files, at, "cam", h, w, buf, ctx, c[0], spare=1 << 26)
            expect(_same(_host(ctx, buf, len(at) * size), want), "plugin side by side: the frames of one decoder alone")
        expect(src.busy() == 0 and len(src.open) <= c[1], "plugin side by side: none left at work, no more kept than allowed")
        expect(c[0] == 1 or src.most > 1, "plugin side by side: several sessions at work together")
        expect(c[0] > 1 or src.most == 1, "plugin side by side: one session at a time when asked")
    var one = (List[String](length=1, fill=path), List[Int](length=len(at), fill=0))
    var src = Counting(16, name)
    var buf = ctx.enqueue_create_buffer[DType.uint8](len(at) * size)
    _ = frames_side_by_side(src, one, at, "cam", h, w, buf, ctx, 4, part_rows=8)
    expect(_same(_host(ctx, buf, len(at) * size), want), "plugin side by side: parts of one file")
    expect(src.most > 1, "plugin side by side: one file, several sessions")
    src = Counting(16, name)
    src.serial = True
    _ = frames_side_by_side(src, files, at, "cam", h, w, buf, ctx, 4)
    expect(src.most == 1, "plugin side by side: a plugin that is not thread safe has one session at work")
    expect(_same(_host(ctx, buf, len(at) * size), want), "plugin side by side: and its frames are right")
    # the third file's time is past its end: that error, whichever thread sees it first, and the next call works
    var bad = at.copy()
    for i in range(len(at)):
        if files[1][i] == 2:
            bad[i] = 1e9
            break
    src = Counting(16, name)
    var refused = String()
    try:
        _ = frames_side_by_side(src, files, bad, "cam", h, w, buf, ctx, 4)
    except e:
        refused = String(e)
    expect("past the end" in refused, "plugin side by side: a time past the end raises, got: " + refused)
    expect(src.busy() == 0, "plugin side by side: none left at work after a failure")
    # another size than the pictures': decoders that have decoded, new ones, a call for smaller and for larger pictures than they are
    for fresh in [False, True]:
        for dw in [-16, 16]:
            if fresh:
                src = Counting(16, name)
            refused = String()
            var room = ctx.enqueue_create_buffer[DType.uint8](len(at) * 3 * h * (w + 16))
            try:
                _ = frames_side_by_side(src, files, at, "cam", h, w + dw, room, ctx, 4)
            except e:
                refused = String(e)
            expect(refused == "another size", "plugin side by side: another size is the source's error, got: " + refused)
    # two files that fail, each its own way: the first in order is told, however the threads run
    for i in range(len(at)):
        if files[1][i] == 4:
            bad[i] = Float64(0) / Float64(0)
            break
    for _ in range(5):
        refused = String()
        try:
            _ = frames_side_by_side(src, files, bad, "cam", h, w, buf, ctx, 4)
        except e:
            refused = String(e)
        expect("past the end" in refused, "plugin side by side: the first file's error, got: " + refused)
    _ = frames_side_by_side(src, files, at, "cam", h, w, buf, ctx, 4)
    expect(_same(_host(ctx, buf, len(at) * size), want), "plugin side by side: works after a failure")
    # one kept decoder, frames on the GPU, then on the CPU, then on the GPU again: a dataset's calls take turns like this on a Mac
    if ctx.api() != "cpu":
        var cpu = DeviceContext(api="cpu")
        for _ in range(2):
            for one_ctx in [ctx, cpu]:
                alone.use(one_ctx)
                expect(_same(_host(one_ctx, alone.frames(at), len(at) * size), want), "a decoder that changes between GPU and CPU: the same frames")
    print("ok plugin side by side", name)


def test_a_plugins_different_files(ctx: DeviceContext, name: String) raises:
    """Files with pictures of their own on a plugin's sessions: each frame from its file."""
    var hub = getenv("HOME") + "/.cache/huggingface/hub/datasets--lerobot--libero/snapshots"
    var names = List[String]()
    if exists(hub):
        for snap in listdir(hub):
            for i in range(6):
                var p = hub + "/" + String(snap) + "/videos/observation.images.image/chunk-000/file-00" + String(i) + ".mp4"
                if exists(p):
                    names.append(p)
            break
    if len(names) < 6:
        print("skip a plugin's different files: LIBERO's videos are not in the Hugging Face cache")
        return
    var size = 3 * 256 * 256
    var which = List[Int]()
    var at = List[Float64]()
    for i in range(6 * 10):
        which.append((i * 5) % 6)
        at.append(Float64((i * 37) % 200) / 10.0 + 0.01)
    var files = (names^, which^)
    var src = Counting(3, name)
    var buf = ctx.enqueue_create_buffer[DType.uint8](len(at) * size)
    _ = frames_side_by_side(src, files, at, "cam", 256, 256, buf, ctx, 3)
    var got = _host(ctx, buf, len(at) * size)
    for f in range(6):
        var alone = FrameDecoder(files[0][f], ctx, name)
        for i in range(len(at)):
            if files[1][i] == f:
                expect(_same(_frame(got, i, size), _host(ctx, alone.frames([at[i]]), size)), "plugin side by side: row " + String(i) + " is not its file's")
    print("ok a plugin's different files", name)


def test_nvdec_keeps_to_the_gpu(path: String, ctx: DeviceContext) raises:
    """Frames for the CPU's memory never go to an NVDEC session: side by side stops before its file, and a kept decoder says so."""
    var dec = FrameDecoder(path, ctx, "nvdec")
    var refused = String()
    try:
        dec.use(DeviceContext(api="cpu"))
    except e:
        refused = String(e)
    expect("NVDEC" in refused, "an NVDEC decoder refuses the CPU's context, got: " + refused)
    var size = 3 * dec.height() * dec.width()
    var src = Counting(4)
    _ = src.open.keep(path, dec^)
    var cpu = DeviceContext(api="cpu")
    var buf = cpu.enqueue_create_buffer[DType.uint8](size)
    var done = frames_side_by_side(src, (List[String](length=1, fill=path), List[Int](length=1, fill=0)), [Float64(0.5)], "cam", 480, 640, buf, cpu)
    expect(done == 0 and src.busy() == 0, "side by side for the CPU stops before NVDEC's file")
    print("ok NVDEC keeps to the GPU")


def main() raises:
    var path = _so100()
    if not exists(path):
        print("skip: the SO-100 video is not in the Hugging Face cache")
        return
    test_demux(path)
    for e in decoder_entries():
        if e.table and decodes(e.codecs, open_mp4_video(path).codec):
            test_a_plugins_sessions_side_by_side(path, engine_context(), e.name)
            test_a_plugins_sessions_side_by_side(path, DeviceContext(api="cpu"), e.name)
            test_a_plugins_different_files(engine_context(), e.name)
    if not nvdec_available():
        print("skip decode: no NVDEC on this machine")
        return
    var ctx = DeviceContext()
    test_kernel(ctx)
    test_decode(path, ctx)
    test_side_by_side(path, ctx)
    test_different_files(path, ctx)
    test_nvdec_keeps_to_the_gpu(path, ctx)
