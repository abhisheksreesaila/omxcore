"""An MP4 (ISO BMFF) demuxer for one video track (F-226): each sample's byte range, presentation time and keyframe flag.

    var v = open_mp4_video(path)            # reads only the `moov` box, never the media data
    v.samples(); v.offset[i]; v.size[i]; v.pts[i]; v.key[i]; v.seconds(v.pts[i])
    v.config                                # the codec's setup bytes (AV1: the av1C box's configOBUs, a sequence header)

What it reads: ftyp / moov / trak / mdia (mdhd: the timescale; hdlr: the first `vide` track) / minf / stbl: stsd (the
sample entry's codec, width and height, and for AV1 its av1C), stts (decode times), ctts (composition offsets, if
present), stsz, stsc + stco / co64 (byte offsets), stss (keyframes; none = every sample is one). An edit list (elst)
of one edit (optionally after an empty one) shifts every time the way FFmpeg's demuxer does; anything else raises
instead of giving times that would differ from PyAV's. Fragmented MP4 (moof) is refused with a message: LeRobot writes
plain files. Times stay integers in the track's timescale (`pts`); `seconds` turns one into seconds.

Checked against PyAV's packet list (pts, size, keyframe) in tests/test_robot_frames_native.py.
"""
from std.collections import List


comptime CODEC_AV1 = "av01"


struct Mp4Video(Movable):
    """One video track's sample table, in decode order (the order of the bytes)."""
    var path: String
    var codec: String           # the sample entry's four characters: "av01", "avc1", "hvc1", ...
    var width: Int
    var height: Int
    var timescale: Int          # ticks per second of `pts` / `dts`
    var config: List[UInt8]     # AV1: av1C's configOBUs (the sequence header OBU); empty for other codecs
    var offset: List[Int]       # each sample's byte offset in the file
    var size: List[Int]         # and its byte length
    var dts: List[Int]          # decode time (ticks)
    var pts: List[Int]          # presentation time (ticks): dts + ctts - the edit list's shift
    var key: List[Bool]         # a sync sample (decoding may start here)
    var display: List[Int]      # sample indexes in presentation order (sorted by pts)

    def __init__(out self, path: String):
        self.path = path
        self.codec = String()
        self.width = 0
        self.height = 0
        self.timescale = 0
        self.config = List[UInt8]()
        self.offset = List[Int]()
        self.size = List[Int]()
        self.dts = List[Int]()
        self.pts = List[Int]()
        self.key = List[Bool]()
        self.display = List[Int]()

    def samples(self) -> Int:
        return len(self.offset)

    def seconds(self, ticks: Int) -> Float64:
        return Float64(ticks) / Float64(self.timescale)

    def keyframes(self) -> Int:
        var n = 0
        for k in self.key:
            if k:
                n += 1
        return n

    def played_at(self, t: Float64) -> Int:
        """The sample shown at time `t` seconds: the last one (in presentation order) whose time is <= t (+1 us, as the
        reference decode compares). Before the first frame: the first. Returns a sample index (decode order)."""
        var want = t * Float64(self.timescale) + 1e-6 * Float64(self.timescale)
        var lo = 0
        var hi = len(self.display)          # first display position whose pts > want
        while lo < hi:
            var mid = (lo + hi) // 2
            if Float64(self.pts[self.display[mid]]) <= want:
                lo = mid + 1
            else:
                hi = mid
        return self.display[max(lo - 1, 0)]

    def key_before(self, sample: Int) -> Int:
        """The last sync sample at or before `sample` in decode order (decoding starts there)."""
        var s = sample
        while s > 0 and not self.key[s]:
            s -= 1
        return s


# ---- bytes ---------------------------------------------------------------------------------------------------------

@always_inline
def _u32(b: List[UInt8], i: Int) -> Int:
    return (Int(b[i]) << 24) | (Int(b[i + 1]) << 16) | (Int(b[i + 2]) << 8) | Int(b[i + 3])


@always_inline
def _u16(b: List[UInt8], i: Int) -> Int:
    return (Int(b[i]) << 8) | Int(b[i + 1])


@always_inline
def _u64(b: List[UInt8], i: Int) -> Int:
    return (_u32(b, i) << 32) | _u32(b, i + 4)


@always_inline
def _i32(b: List[UInt8], i: Int) -> Int:
    var v = _u32(b, i)
    return v - (1 << 32) if v >= (1 << 31) else v


def _fourcc(b: List[UInt8], i: Int) -> String:
    var s = String()
    for k in range(4):
        s += chr(Int(b[i + k]))
    return s


struct _Box(Copyable, Movable):
    var kind: String
    var start: Int      # the box's first byte (its header)
    var body: Int       # the first byte after the header
    var end: Int        # one past its last byte

    def __init__(out self, var kind: String, start: Int, body: Int, end: Int):
        self.kind = kind^
        self.start = start
        self.body = body
        self.end = end


def _boxes(b: List[UInt8], start: Int, end: Int) raises -> List[_Box]:
    """The boxes laid end to end in b[start:end]."""
    var out = List[_Box]()
    var i = start
    while i + 8 <= end:
        var size = _u32(b, i)
        var hdr = 8
        if size == 1:
            if i + 16 > end:
                raise Error("mp4: a box header runs past its parent (corrupt file)")
            size = _u64(b, i + 8)
            hdr = 16
        elif size == 0:
            size = end - i
        if size < hdr or i + size > end:
            raise Error("mp4: a box runs past its parent (corrupt file)")
        out.append(_Box(_fourcc(b, i + 4), i, i + hdr, i + size))
        i += size
    return out^


def _find(b: List[UInt8], parent: _Box, kind: String) raises -> Int:
    """The index of the first child box of `kind` in `parent`'s body, -1 if there is none."""
    var kids = _boxes(b, parent.body, parent.end)
    for k in range(len(kids)):
        if kids[k].kind == kind:
            return k
    return -1


def _child(b: List[UInt8], parent: _Box, kind: String) raises -> _Box:
    var kids = _boxes(b, parent.body, parent.end)
    for k in range(len(kids)):
        if kids[k].kind == kind:
            return kids[k].copy()
    raise Error("mp4: no `" + kind + "` box inside `" + parent.kind + "`")


def _has(b: List[UInt8], parent: _Box, kind: String) raises -> Bool:
    return _find(b, parent, kind) >= 0


# ---- the file --------------------------------------------------------------------------------------------------------

def _read_at(mut f: FileHandle, offset: Int, n: Int) raises -> List[UInt8]:
    _ = f.seek(offset)
    var got = f.read_bytes(n)
    if len(got) != n:
        raise Error("mp4: the file ends inside a box (truncated file)")
    return got^


def _moov_bytes(path: String) raises -> List[UInt8]:
    """The `moov` box's bytes (header included), found by walking the top-level boxes without reading the others."""
    var f: FileHandle
    try:
        f = open(path, "r")
    except:
        raise Error("couldn't open `" + path + "`: no such file, or no permission to read it")
    var size = Int(f.seek(0, 2))
    var i = 0
    var seen_ftyp = False
    while i + 8 <= size:
        var h = _read_at(f, i, min(16, size - i))
        var n = _u32(h, 0)
        var kind = _fourcc(h, 4)
        if n == 1:
            n = _u64(h, 8)
        elif n == 0:
            n = size - i
        if n < 8 or i + n > size:
            raise Error("`" + path + "` is not an MP4 file (bad top-level box)")
        if kind == "ftyp":
            seen_ftyp = True
        if kind == "moof":
            raise Error("`" + path + "`: fragmented MP4 (moof) is not supported yet")
        if kind == "moov":
            var got = _read_at(f, i, n)
            f.close()
            return got^
        if not seen_ftyp and i == 0 and kind != "ftyp":
            raise Error("`" + path + "` is not an MP4 file (no ftyp box)")
        i += n
    f.close()
    raise Error("`" + path + "`: no `moov` box (not an MP4 file, or truncated)")


def open_mp4_video(path: String) raises -> Mp4Video:
    """The sample table of the first video track of the MP4 file at `path`."""
    var b = _moov_bytes(path)
    var moov = _boxes(b, 0, len(b))[0].copy()
    var mvhd = _child(b, moov, "mvhd")
    var movie_scale = _u32(b, mvhd.body + 20) if b[mvhd.body] == 1 else _u32(b, mvhd.body + 12)
    var traks = _boxes(b, moov.body, moov.end)
    for t in range(len(traks)):
        if traks[t].kind != "trak":
            continue
        var mdia = _child(b, traks[t], "mdia")
        var hdlr = _child(b, mdia, "hdlr")
        if _fourcc(b, hdlr.body + 8) != "vide":
            continue
        return _video_track(b, traks[t], mdia, movie_scale, path)
    raise Error("`" + path + "`: no video track")


def _video_track(b: List[UInt8], trak: _Box, mdia: _Box, movie_scale: Int, path: String) raises -> Mp4Video:
    var v = Mp4Video(path)
    var mdhd = _child(b, mdia, "mdhd")
    v.timescale = _u32(b, mdhd.body + 20) if b[mdhd.body] == 1 else _u32(b, mdhd.body + 12)
    if v.timescale <= 0:
        raise Error("mp4: the video track has no timescale")
    var stbl = _child(b, _child(b, mdia, "minf"), "stbl")

    # stsd: one sample entry (a VisualSampleEntry: width at +32, height at +34; its own boxes from +86)
    var stsd = _child(b, stbl, "stsd")
    if _u32(b, stsd.body + 4) != 1:
        raise Error("mp4: a video track with " + String(_u32(b, stsd.body + 4)) + " sample descriptions is not supported")
    var entry = _boxes(b, stsd.body + 8, stsd.end)[0].copy()
    v.codec = entry.kind
    v.width = _u16(b, entry.start + 32)
    v.height = _u16(b, entry.start + 34)
    if v.codec == CODEC_AV1:
        var kids = _boxes(b, entry.start + 86, entry.end)
        for k in range(len(kids)):
            if kids[k].kind == "av1C":
                # av1C: 4 bytes (marker + version, profile / level, tier / depth / chroma, delay), then configOBUs
                for i in range(kids[k].body + 4, kids[k].end):
                    v.config.append(b[i])

    # stsz: sizes
    var stsz = _child(b, stbl, "stsz")
    var uniform = _u32(b, stsz.body + 4)
    var n = _u32(b, stsz.body + 8)
    v.size = List[Int](capacity=n)
    for i in range(n):
        v.size.append(uniform if uniform != 0 else _u32(b, stsz.body + 12 + 4 * i))

    # stco / co64 + stsc: offsets
    var chunks = List[Int]()
    if _has(b, stbl, "stco"):
        var stco = _child(b, stbl, "stco")
        for i in range(_u32(b, stco.body + 4)):
            chunks.append(_u32(b, stco.body + 8 + 4 * i))
    else:
        var co64 = _child(b, stbl, "co64")
        for i in range(_u32(b, co64.body + 4)):
            chunks.append(_u64(b, co64.body + 8 + 8 * i))
    var stsc = _child(b, stbl, "stsc")
    var runs = _u32(b, stsc.body + 4)
    v.offset = List[Int](capacity=n)
    var s = 0
    for r in range(runs):
        var first = _u32(b, stsc.body + 8 + 12 * r) - 1
        var per = _u32(b, stsc.body + 8 + 12 * r + 4)
        var last = len(chunks) if r + 1 == runs else _u32(b, stsc.body + 8 + 12 * (r + 1)) - 1
        for c in range(first, min(last, len(chunks))):
            var off = chunks[c]
            for _ in range(per):
                if s >= n:
                    break
                v.offset.append(off)
                off += v.size[s]
                s += 1
    if s != n:
        raise Error("mp4: the chunk table covers " + String(s) + " of " + String(n) + " samples (corrupt file)")

    # stts (+ ctts): times
    var stts = _child(b, stbl, "stts")
    v.dts = List[Int](capacity=n)
    var t = 0
    for r in range(_u32(b, stts.body + 4)):
        var count = _u32(b, stts.body + 8 + 8 * r)
        var delta = _u32(b, stts.body + 12 + 8 * r)
        for _ in range(count):
            if len(v.dts) < n:
                v.dts.append(t)
            t += delta
    if len(v.dts) != n:
        raise Error("mp4: the time table covers " + String(len(v.dts)) + " of " + String(n) + " samples (corrupt file)")
    v.pts = v.dts.copy()
    if _has(b, stbl, "ctts"):
        var ctts = _child(b, stbl, "ctts")
        var signed = b[ctts.body] == 1
        var i = 0
        for r in range(_u32(b, ctts.body + 4)):
            var count = _u32(b, ctts.body + 8 + 8 * r)
            var off = _i32(b, ctts.body + 12 + 8 * r) if signed else _u32(b, ctts.body + 12 + 8 * r)
            for _ in range(count):
                if i < n:
                    v.pts[i] += off
                i += 1

    # elst: one edit, optionally after an empty one (an initial delay); anything else is refused
    if _has(b, trak, "edts"):
        var edts = _child(b, trak, "edts")
        if _has(b, edts, "elst"):
            var elst = _child(b, edts, "elst")
            var v1 = b[elst.body] == 1
            var count = _u32(b, elst.body + 4)
            var w = 20 if v1 else 12
            var delay = 0
            var shift = 0
            var used = 0
            for e in range(count):
                var p = elst.body + 8 + w * e
                var dur = _u64(b, p) if v1 else _u32(b, p)
                var media = _u64(b, p + 8) if v1 else _i32(b, p + 4)     # signed: -1 is an empty edit (Int wraps 2^64-1 to -1)
                if media == -1:
                    if used > 0:
                        raise Error("mp4: an edit list with a gap after media is not supported")
                    delay += dur * v.timescale // max(movie_scale, 1)
                else:
                    used += 1
                    shift = media
            if used > 1:
                raise Error("mp4: an edit list with " + String(used) + " media edits is not supported")
            for i in range(n):
                v.pts[i] += delay - shift
                v.dts[i] += delay - shift

    # stss: keyframes
    v.key = List[Bool](length=n, fill=not _has(b, stbl, "stss"))
    if _has(b, stbl, "stss"):
        var stss = _child(b, stbl, "stss")
        for i in range(_u32(b, stss.body + 4)):
            var k = _u32(b, stss.body + 8 + 4 * i) - 1
            if k >= 0 and k < n:
                v.key[k] = True

    # presentation order
    v.display = List[Int](capacity=n)
    var sorted_already = True
    for i in range(n):
        v.display.append(i)
        if i > 0 and v.pts[i] < v.pts[i - 1]:
            sorted_already = False
    if not sorted_already:
        _sort_by(v.display, v.pts)
    return v^


def _sort_by(mut idx: List[Int], key: List[Int]):
    """Sort `idx` by key[idx] (a bottom-up merge sort: stable, n log n; B-frame streams are nearly sorted)."""
    var n = len(idx)
    var tmp = List[Int](length=n, fill=0)
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = min(lo + width, n)
            var hi = min(lo + 2 * width, n)
            var a = lo
            var c = mid
            var o = lo
            while a < mid and c < hi:
                if key[idx[c]] < key[idx[a]]:
                    tmp[o] = idx[c]
                    c += 1
                else:
                    tmp[o] = idx[a]
                    a += 1
                o += 1
            while a < mid:
                tmp[o] = idx[a]
                a += 1
                o += 1
            while c < hi:
                tmp[o] = idx[c]
                c += 1
                o += 1
            lo += 2 * width
        for i in range(n):
            idx[i] = tmp[i]
        width *= 2
