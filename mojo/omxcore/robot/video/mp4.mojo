"""An MP4 (ISO BMFF) demuxer for one video track (F-226): each sample's byte range, presentation time and keyframe flag.

    var v = open_mp4_video(path)            # reads only the `moov` box, never the media data
    v.samples(); v.offset[i]; v.size[i]; v.pts[i]; v.key[i]; v.seconds(v.pts[i])
    v.config                                # the codec's setup bytes (AV1: the av1C box's configOBUs, a sequence header)

What it reads: ftyp / moov / trak / mdia (mdhd: the timescale; hdlr: the first `vide` track) / minf / stbl: stsd (the
sample entry's codec, width and height, and for AV1 its av1C), stts (decode times), ctts (composition offsets, if
present), stsz, stsc + stco / co64 (byte offsets), stss (keyframes; none = every sample is one). An edit list (elst)
of one edit (optionally after an empty one) shifts every time the way FFmpeg's demuxer does (including its move of the
earliest presentation time to 0 when composition offsets make it later); anything else raises
instead of giving times that would differ from PyAV's. Fragmented MP4 (moof) is refused with a message: LeRobot writes
plain files. Times stay integers in the track's timescale (`pts`); `seconds` turns one into seconds.

A malformed or truncated file raises a clear error ("mp4: ... (corrupt file)"), never reads past a buffer: every field
read is bounds-checked, every table's count is checked against its box before the loop (and before any allocation), the
chunk map (stsc) must start at chunk 1 and increase, and every sample's byte range must lie inside the file (a file
cut short inside its media data is refused when it is opened, not when the decoder reaches the missing bytes).

Checked against PyAV's packet list (pts, size, keyframe) in tests/test_robot_frames_native.py.
"""
from ...fdio import fd_of
from ...addr import ptr_at
from ...mapped import file_seek
from ..errors import fail, OMX_E_ARG, OMX_E_IO, OMX_E_FORMAT, OMX_E_UNSUPPORTED
from std.collections import List
from std.memory import unsafe_memcpy


comptime CODEC_AV1 = "av01"
comptime CODEC_H264 = "avc1"
comptime CODEC_AVC3 = "avc3"
comptime CODEC_HEVC = "hvc1"
comptime CODEC_HEV1 = "hev1"


def is_h264(codec: String) -> Bool:
    return codec == CODEC_H264 or codec == CODEC_AVC3


def is_hevc(codec: String) -> Bool:
    return codec == CODEC_HEVC or codec == CODEC_HEV1


comptime MP4_MAX_SAMPLES = 1 << 22     # samples a track may hold (19 h at 60 fps; LeRobot files hold 10-20 thousand)
comptime MP4_MAX_SIDE = 8192            # NVDEC's largest AV1/HEVC picture on Ampere (cuvidGetDecoderCaps)

struct Mp4Video(Movable):
    """One video track's sample table, in decode order (the order of the bytes)."""
    var path: String
    var codec: String           # the sample entry's four characters: "av01", "avc1", "avc3", "hvc1", "hev1", ...
    var width: Int
    var height: Int
    var timescale: Int          # ticks per second of `pts` / `dts`
    var config: List[UInt8]     # AV1: av1C's configOBUs; H.264 / HEVC: the avcC / hvcC box payload (for omx_decoder.open)
    var annexb_config: List[UInt8]  # H.264 / HEVC: 00 00 00 01-prefixed VPS/SPS/PPS/SPSExt parameter sets for Annex-B parsers
    var nal_length_size: Int    # H.264 / HEVC: bytes per sample NAL length prefix (1, 2, or 4); 0 for AV1 / non-NAL streams
    var offset: List[Int]       # each sample's byte offset in the file
    var size: List[Int]         # and its byte length
    var dts: List[Int]          # decode time (ticks)
    var pts: List[Int]          # presentation time (ticks): dts + ctts - the edit list's shift
    var key: List[Bool]         # a sync sample (decoding may start here)
    var display: List[Int]      # sample indexes in presentation order (sorted by pts)
    var end: Int                # when the last frame's interval ends (ticks): max(pts + duration)
    var file_size: Int          # bytes in the file when it was read

    def __init__(out self, path: String):
        self.path = path
        self.codec = String()
        self.width = 0
        self.height = 0
        self.timescale = 0
        self.config = List[UInt8]()
        self.annexb_config = List[UInt8]()
        self.nal_length_size = 0
        self.offset = List[Int]()
        self.size = List[Int]()
        self.dts = List[Int]()
        self.pts = List[Int]()
        self.key = List[Bool]()
        self.display = List[Int]()
        self.end = 0
        self.file_size = 0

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

    def played_at(self, t: Float64) raises -> Int:
        """The sample shown at time `t` seconds: the last one (in presentation order) whose time is <= t (+1 us, as the
        reference decode compares). Before the first frame: the first. Returns a sample index (decode order).
        Raises for NaN and for a time past the end of the last frame's interval (more than 1 us past `end`): no
        silent clamping; a caller that wants the last frame for late times clamps first (as robot/decode.py does)."""
        if not (t == t):
            raise fail(OMX_E_ARG, "video: a requested time is NaN")
        if len(self.display) == 0:
            raise fail(OMX_E_FORMAT, "video: `" + self.path + "` has no video samples")
        var want = t * Float64(self.timescale) + 1e-6 * Float64(self.timescale)
        if want > Float64(self.end) + 2e-6 * Float64(self.timescale):
            raise fail(OMX_E_ARG, "video: time " + String(t) + " s is past the end of `" + self.path + "` (" +
                        String(self.seconds(self.end)) + " s)")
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
        """The last sync sample at or before `sample` in decode order whose presentation time does not follow `sample`'s
        (an open-GOP CRA keyframe has `pts > sample`'s for its leading RASL B-frames, which need the previous GOP)."""
        var want_pts = self.pts[sample]
        var s = sample
        while s > 0 and (not self.key[s] or self.pts[s] > want_pts):
            s -= 1
        return s


# ---- bytes ---------------------------------------------------------------------------------------------------------

def _past(b: List[UInt8], i: Int, n: Int) raises:
    if i < 0 or i + n > len(b):
        raise fail(OMX_E_FORMAT, "mp4: a field lies past the end of its box (corrupt or truncated file)")


@always_inline
def _u8(b: List[UInt8], i: Int) raises -> Int:
    _past(b, i, 1)
    return Int(b.unsafe_ptr()[i])


@always_inline
def _u32(b: List[UInt8], i: Int) raises -> Int:
    _past(b, i, 4)
    var p = b.unsafe_ptr() + i
    return (Int(p[0]) << 24) | (Int(p[1]) << 16) | (Int(p[2]) << 8) | Int(p[3])


@always_inline
def _u16(b: List[UInt8], i: Int) raises -> Int:
    _past(b, i, 2)
    var p = b.unsafe_ptr() + i
    return (Int(p[0]) << 8) | Int(p[1])


@always_inline
def _u64(b: List[UInt8], i: Int) raises -> Int:
    """A 64-bit field; values past 2^63 - 1 (negative as an Int) are left to the caller (elst's -1 is one)."""
    return (_u32(b, i) << 32) | _u32(b, i + 4)


@always_inline
def _i32(b: List[UInt8], i: Int) raises -> Int:
    var v = _u32(b, i)
    return v - (1 << 32) if v >= (1 << 31) else v


def _need(box: _Box, at: Int, n: Int) raises:
    """`box` holds the n bytes at `at` (a fixed-size header field)."""
    if at < box.body or at + n > box.end:
        raise fail(OMX_E_FORMAT, "mp4: the `" + box.kind + "` box is too short (corrupt file)")


def _table(box: _Box, at: Int, count: Int, entry: Int) raises:
    """`box` holds `count` entries of `entry` bytes from `at`: checked before any loop over them or any allocation."""
    if count < 0 or at + count * entry > box.end:
        raise fail(OMX_E_FORMAT, "mp4: the `" + box.kind + "` box says it holds " + String(count) + " entries but has room for " +
                    String(max(box.end - at, 0) // entry) + " (corrupt file)")


def _fourcc(b: List[UInt8], i: Int) raises -> String:
    _past(b, i, 4)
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
                raise fail(OMX_E_FORMAT, "mp4: a box header runs past its parent (corrupt file)")
            size = _u64(b, i + 8)
            hdr = 16
        elif size == 0:
            size = end - i
        if size < hdr or size > end - i:                 # (subtraction: `i + size` overflows for a 64-bit size near 2^63)
            raise fail(OMX_E_FORMAT, "mp4: a box runs past its parent (corrupt file)")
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
    raise fail(OMX_E_FORMAT, "mp4: no `" + kind + "` box inside `" + parent.kind + "`")


def _has(b: List[UInt8], parent: _Box, kind: String) raises -> Bool:
    return _find(b, parent, kind) >= 0


# ---- the file --------------------------------------------------------------------------------------------------------

def _read_at(mut f: FileHandle, offset: Int, n: Int) raises -> List[UInt8]:
    if file_seek(fd_of(f), offset, 0) != offset:
        raise fail(OMX_E_FORMAT, "mp4: the file ends inside a box (truncated file)")
    var got = f.read_bytes(n)
    if len(got) != n:
        raise fail(OMX_E_FORMAT, "mp4: the file ends inside a box (truncated file)")
    return got^


def _moov_bytes(path: String, mut file_size: Int) raises -> List[UInt8]:
    """The `moov` box's bytes (header included), found by walking the top-level boxes without reading the others.
    `file_size` is set to the file's length."""
    var f: FileHandle
    try:
        f = open(path, "r")
    except:
        raise fail(OMX_E_IO, "couldn't open `" + path + "`: no such file, or no permission to read it")
    var size = file_seek(fd_of(f), 0, 2)
    file_size = size
    var i = 0
    var seen_ftyp = False
    while i + 8 <= size:
        var h = _read_at(f, i, min(16, size - i))
        var n = _u32(h, 0)
        var kind = _fourcc(h, 4)
        if n == 1:
            if len(h) < 16:
                raise fail(OMX_E_FORMAT, "`" + path + "` is not an MP4 file (bad top-level box)")
            n = _u64(h, 8)
        elif n == 0:
            n = size - i
        if n < 8 or n > size - i:                        # (subtraction: `i + n` overflows for a 64-bit size near 2^63)
            raise fail(OMX_E_FORMAT, "`" + path + "` is not an MP4 file (bad top-level box)")
        if kind == "ftyp":
            seen_ftyp = True
        if kind == "moof":
            raise fail(OMX_E_UNSUPPORTED, "`" + path + "`: fragmented MP4 (moof) is not supported yet")
        if kind == "moov":
            var got = _read_at(f, i, n)
            f^.close()
            return got^
        if not seen_ftyp and i == 0 and kind != "ftyp":
            raise fail(OMX_E_FORMAT, "`" + path + "` is not an MP4 file (no ftyp box)")
        i += n
    f^.close()
    raise fail(OMX_E_FORMAT, "`" + path + "`: no `moov` box (not an MP4 file, or truncated)")


def open_mp4_video(path: String) raises -> Mp4Video:
    """The sample table of the first video track of the MP4 file at `path`."""
    var file_size = 0
    var b = _moov_bytes(path, file_size)
    var top = _boxes(b, 0, len(b))
    if len(top) == 0:
        raise fail(OMX_E_FORMAT, "mp4: the `moov` box is too short (corrupt file)")
    var moov = top[0].copy()
    var mvhd = _child(b, moov, "mvhd")
    var mv1 = _u8(b, mvhd.body) == 1
    _need(mvhd, mvhd.body, 24 if mv1 else 16)
    var movie_scale = _u32(b, mvhd.body + 20) if mv1 else _u32(b, mvhd.body + 12)
    var traks = _boxes(b, moov.body, moov.end)
    for t in range(len(traks)):
        if traks[t].kind != "trak":
            continue
        var mdia = _child(b, traks[t], "mdia")
        var hdlr = _child(b, mdia, "hdlr")
        _need(hdlr, hdlr.body, 12)
        if _fourcc(b, hdlr.body + 8) != "vide":
            continue
        return _video_track(b, traks[t], mdia, movie_scale, path, file_size)
    raise fail(OMX_E_FORMAT, "`" + path + "`: no video track")


def _video_track(b: List[UInt8], trak: _Box, mdia: _Box, movie_scale: Int, path: String,
                 file_size: Int) raises -> Mp4Video:
    var v = Mp4Video(path)
    v.file_size = file_size
    var mdhd = _child(b, mdia, "mdhd")
    var md1 = _u8(b, mdhd.body) == 1
    _need(mdhd, mdhd.body, 24 if md1 else 16)
    v.timescale = _u32(b, mdhd.body + 20) if md1 else _u32(b, mdhd.body + 12)
    if v.timescale <= 0:
        raise fail(OMX_E_FORMAT, "mp4: the video track has no timescale")
    var stbl = _child(b, _child(b, mdia, "minf"), "stbl")

    # stsd: one sample entry (a VisualSampleEntry: width at +32, height at +34; its own boxes from +86)
    var stsd = _child(b, stbl, "stsd")
    _need(stsd, stsd.body, 8)
    if _u32(b, stsd.body + 4) != 1:
        raise fail(OMX_E_UNSUPPORTED, "mp4: a video track with " + String(_u32(b, stsd.body + 4)) + " sample descriptions is not supported")
    var entries = _boxes(b, stsd.body + 8, stsd.end)
    if len(entries) == 0:
        raise fail(OMX_E_FORMAT, "mp4: the `stsd` box holds no sample description (corrupt file)")
    var entry = entries[0].copy()
    if entry.end - entry.start < 86:
        raise fail(OMX_E_FORMAT, "mp4: the `" + entry.kind + "` sample description is too short for a video track (corrupt file)")
    v.codec = entry.kind
    v.width = _u16(b, entry.start + 32)
    v.height = _u16(b, entry.start + 34)
    if v.width > MP4_MAX_SIDE or v.height > MP4_MAX_SIDE:
        raise fail(OMX_E_FORMAT, "mp4: the sample description says " + String(v.width) + "x" + String(v.height) +
                    ", past the decoder's " + String(MP4_MAX_SIDE) + "x" + String(MP4_MAX_SIDE) + " (corrupt file)")
    if v.codec == CODEC_AV1:
        var kids = _boxes(b, entry.start + 86, entry.end)
        for k in range(len(kids)):
            if kids[k].kind == "av1C":
                # av1C: 4 bytes (marker + version, profile / level, tier / depth / chroma, delay), then configOBUs
                _need(kids[k], kids[k].body, 4)
                for i in range(kids[k].body + 4, kids[k].end):
                    v.config.append(b[i])
    elif is_h264(v.codec):
        var kids = _boxes(b, entry.start + 86, entry.end)
        var found_avcc = False
        for k in range(len(kids)):
            if kids[k].kind == "avcC":
                _parse_avcc(b, kids[k], v)
                found_avcc = True
                break
        if not found_avcc:
            raise fail(OMX_E_FORMAT, "mp4: no `avcC` box inside `" + v.codec + "` (corrupt file)")
    elif is_hevc(v.codec):
        var kids = _boxes(b, entry.start + 86, entry.end)
        var found_hvcc = False
        for k in range(len(kids)):
            if kids[k].kind == "hvcC":
                _parse_hvcc(b, kids[k], v)
                found_hvcc = True
                break
        if not found_hvcc:
            raise fail(OMX_E_FORMAT, "mp4: no `hvcC` box inside `" + v.codec + "` (corrupt file)")

    # stsz: sizes. Every sample lies inside the file, so a uniform size bounds the count by the file's length
    var stsz = _child(b, stbl, "stsz")
    _need(stsz, stsz.body, 12)
    var uniform = _u32(b, stsz.body + 4)
    var n = _u32(b, stsz.body + 8)
    if n > MP4_MAX_SAMPLES:              # before any per-sample list: a few hundred bytes must not ask for gigabytes
        raise fail(OMX_E_FORMAT, "mp4: the `stsz` box says " + String(n) + " samples, more than this reader takes (" +
                    String(MP4_MAX_SAMPLES) + ", ~19 hours at 60 fps): corrupt file, or split it")
    if uniform == 0:
        _table(stsz, stsz.body + 12, n, 4)
    elif n > file_size // uniform:
        raise fail(OMX_E_FORMAT, "mp4: the `stsz` box says " + String(n) + " samples of " + String(uniform) +
                    " bytes, more than the file holds (corrupt file)")
    v.size = List[Int](capacity=n)
    for i in range(n):
        v.size.append(uniform if uniform != 0 else _u32(b, stsz.body + 12 + 4 * i))

    # stco / co64 + stsc: offsets
    var chunks = List[Int]()
    if _has(b, stbl, "stco"):
        var stco = _child(b, stbl, "stco")
        _need(stco, stco.body, 8)
        var nc = _u32(b, stco.body + 4)
        _table(stco, stco.body + 8, nc, 4)
        chunks.reserve(nc)
        for i in range(nc):
            chunks.append(_u32(b, stco.body + 8 + 4 * i))
    else:
        var co64 = _child(b, stbl, "co64")
        _need(co64, co64.body, 8)
        var nc = _u32(b, co64.body + 4)
        _table(co64, co64.body + 8, nc, 8)
        chunks.reserve(nc)
        for i in range(nc):
            chunks.append(_u64(b, co64.body + 8 + 8 * i))
    var stsc = _child(b, stbl, "stsc")
    _need(stsc, stsc.body, 8)
    var runs = _u32(b, stsc.body + 4)
    _table(stsc, stsc.body + 8, runs, 12)
    v.offset = List[Int](capacity=n)
    var s = 0
    var prev = 0
    for r in range(runs):
        var first = _u32(b, stsc.body + 8 + 12 * r)
        if first < 1 or first > len(chunks) or first <= prev or (r == 0 and first != 1):
            raise fail(OMX_E_FORMAT, "mp4: the `stsc` box names chunk " + String(first) + " (of " + String(len(chunks)) +
                        ") out of order (corrupt file)")
        prev = first
        var per = _u32(b, stsc.body + 8 + 12 * r + 4)
        var last = len(chunks) if r + 1 == runs else min(_u32(b, stsc.body + 8 + 12 * (r + 1)) - 1, len(chunks))
        for c in range(first - 1, last):
            var off = chunks[c]
            for _ in range(per):
                if s >= n:
                    break
                v.offset.append(off)
                off += v.size[s]
                s += 1
    if s != n:
        raise fail(OMX_E_FORMAT, "mp4: the chunk table covers " + String(s) + " of " + String(n) + " samples (corrupt file)")

    # stts (+ ctts): times. Counts past the sample count are ignored (never looped over); times stay below 2^52 ticks
    comptime TOO_LATE = 1 << 52
    var stts = _child(b, stbl, "stts")
    _need(stts, stts.body, 8)
    var nt = _u32(b, stts.body + 4)
    _table(stts, stts.body + 8, nt, 8)
    v.dts = List[Int](capacity=n)
    var dur = List[Int](capacity=n)
    var t = 0
    for r in range(nt):
        var count = min(_u32(b, stts.body + 8 + 8 * r), n - len(v.dts))
        var delta = _u32(b, stts.body + 12 + 8 * r)
        for _ in range(count):
            v.dts.append(t)
            dur.append(delta)
            t += delta
        if t > TOO_LATE:
            raise fail(OMX_E_FORMAT, "mp4: the `stts` box gives times past 2^52 ticks (corrupt file)")
    if len(v.dts) != n:
        raise fail(OMX_E_FORMAT, "mp4: the time table covers " + String(len(v.dts)) + " of " + String(n) + " samples (corrupt file)")
    v.pts = v.dts.copy()
    if _has(b, stbl, "ctts"):
        var ctts = _child(b, stbl, "ctts")
        _need(ctts, ctts.body, 8)
        var signed = _u8(b, ctts.body) == 1
        var nr = _u32(b, ctts.body + 4)
        _table(ctts, ctts.body + 8, nr, 8)
        var i = 0
        for r in range(nr):
            var count = min(_u32(b, ctts.body + 8 + 8 * r), n - i)
            var off = _i32(b, ctts.body + 12 + 8 * r) if signed else _u32(b, ctts.body + 12 + 8 * r)
            for _ in range(count):
                v.pts[i] += off
                i += 1

    # elst: one edit, optionally after an empty one (an initial delay); anything else is refused
    if _has(b, trak, "edts"):
        var edts = _child(b, trak, "edts")
        if _has(b, edts, "elst"):
            var elst = _child(b, edts, "elst")
            _need(elst, elst.body, 8)
            var v1 = _u8(b, elst.body) == 1
            var count = _u32(b, elst.body + 4)
            var w = 20 if v1 else 12
            _table(elst, elst.body + 8, count, w)
            var delay = 0
            var shift = 0
            var used = 0
            for e in range(count):
                var p = elst.body + 8 + w * e
                var edur = _u64(b, p) if v1 else _u32(b, p)
                var media = _u64(b, p + 8) if v1 else _i32(b, p + 4)     # signed: -1 is an empty edit (Int wraps 2^64-1 to -1)
                if media < -1 or media > TOO_LATE:
                    raise fail(OMX_E_FORMAT, "mp4: the `elst` box has a media time of " + String(media) + " (corrupt file)")
                if media == -1:
                    if used > 0:
                        raise fail(OMX_E_UNSUPPORTED, "mp4: an edit list with a gap after media is not supported")
                    if edur < 0 or edur > TOO_LATE // v.timescale:
                        raise fail(OMX_E_FORMAT, "mp4: the `elst` box has an empty edit of " + String(edur) + " ticks (corrupt file)")
                    delay += edur * v.timescale // max(movie_scale, 1)
                    if delay > TOO_LATE:                         # each step: many empty edits must not overflow the sum
                        raise fail(OMX_E_FORMAT, "mp4: the `elst` box delays the track past 2^52 ticks (corrupt file)")
                else:
                    used += 1
                    shift = media
            if used > 1:
                raise fail(OMX_E_UNSUPPORTED, "mp4: an edit list with " + String(used) + " media edits is not supported")
            if delay > TOO_LATE:
                raise fail(OMX_E_FORMAT, "mp4: the `elst` box delays the track past 2^52 ticks (corrupt file)")
            # FFmpeg (mov_fix_index) then moves every time back so the earliest presentation time in the edit is 0
            # (min_corrected_pts): with composition offsets the first sample shown need not be the first decoded
            var first_shown = 0
            if used == 1 and n > 0:
                first_shown = v.pts[0] - shift
                for i in range(n):
                    first_shown = min(first_shown, v.pts[i] - shift)
                first_shown = max(first_shown, 0)
            for i in range(n):
                v.pts[i] += delay - shift - first_shown
                v.dts[i] += delay - shift - first_shown

    # stss: keyframes
    var has_stss = _has(b, stbl, "stss")
    v.key = List[Bool](length=n, fill=not has_stss)
    if has_stss:
        var stss = _child(b, stbl, "stss")
        _need(stss, stss.body, 8)
        var nk = _u32(b, stss.body + 4)
        _table(stss, stss.body + 8, nk, 4)
        for i in range(nk):
            var k = _u32(b, stss.body + 8 + 4 * i) - 1
            if k < 0 or k >= n:
                raise fail(OMX_E_FORMAT, "mp4: the `stss` box names sample " + String(k + 1) + " of " + String(n) + " (corrupt file)")
            v.key[k] = True

    # every sample's bytes inside the file (checked last, so a broken table above reports itself first)
    for i in range(n):
        if v.offset[i] < 0 or v.size[i] < 0 or v.offset[i] > file_size or v.size[i] > file_size - v.offset[i]:   # no overflow
            raise fail(OMX_E_FORMAT, "mp4: sample " + String(i) + " (bytes " + String(v.offset[i]) + ".." +
                        String(v.offset[i] + v.size[i]) + ") lies past the end of the file (" + String(file_size) +
                        " bytes): the file is truncated or corrupt")

    # where the last frame's interval ends
    for i in range(n):
        v.end = max(v.end, v.pts[i] + dur[i])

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


# ---- H.264 (avcC) and HEVC (hvcC) Annex-B framing (ISO/IEC 14496-15, F-248) ------------------------------------------

def _append_annexb_nal(b: List[UInt8], at: Int, n: Int, mut out: List[UInt8]):
    var cur = len(out)
    out.resize(cur + 4 + n, 0)
    out.unsafe_ptr()[cur + 3] = 1
    unsafe_memcpy(dest=out.unsafe_ptr() + cur + 4, src=b.unsafe_ptr() + at, count=n)
    _ = len(b)


def _parse_avcc(b: List[UInt8], box: _Box, mut v: Mp4Video) raises:
    """AVCDecoderConfigurationRecord (ISO 14496-15 5.2.4.1.1): bounds-checked SPS/PPS/SPSExt into Annex-B + raw payload."""
    _need(box, box.body, 7)
    var ver = _u8(b, box.body)
    if ver != 1:
        raise fail(OMX_E_FORMAT, "mp4: unsupported `avcC` version " + String(ver) + " (corrupt file)")
    var profile_idc = _u8(b, box.body + 1)
    var nal_len = (_u8(b, box.body + 4) & 3) + 1
    if nal_len == 3:
        raise fail(OMX_E_FORMAT, "mp4: invalid NAL length size 3 in `avcC` (corrupt file)")
    var num_sps = _u8(b, box.body + 5) & 0x1F
    var p = box.body + 6
    for _ in range(num_sps):
        _need(box, p, 2)
        var slen = _u16(b, p)
        p += 2
        if slen <= 0 or slen > box.end - p:
            raise fail(OMX_E_FORMAT, "mp4: an SPS in `avcC` runs past its box (corrupt file)")
        _append_annexb_nal(b, p, slen, v.annexb_config)
        p += slen
    _need(box, p, 1)
    var num_pps = _u8(b, p)
    p += 1
    for _ in range(num_pps):
        _need(box, p, 2)
        var plen = _u16(b, p)
        p += 2
        if plen <= 0 or plen > box.end - p:
            raise fail(OMX_E_FORMAT, "mp4: a PPS in `avcC` runs past its box (corrupt file)")
        _append_annexb_nal(b, p, plen, v.annexb_config)
        p += plen
    if (profile_idc == 100 or profile_idc == 110 or profile_idc == 122 or profile_idc == 144) and box.end - p >= 4:
        var num_ext = _u8(b, p + 3)
        p += 4
        for _ in range(num_ext):
            _need(box, p, 2)
            var elen = _u16(b, p)
            p += 2
            if elen <= 0 or elen > box.end - p:
                raise fail(OMX_E_FORMAT, "mp4: an SPS extension in `avcC` runs past its box (corrupt file)")
            _append_annexb_nal(b, p, elen, v.annexb_config)
            p += elen
    if v.codec == CODEC_H264 and (num_sps == 0 or num_pps == 0):
        raise fail(OMX_E_FORMAT, "mp4: the `avcC` box holds no SPS/PPS for `avc1` (corrupt file)")
    v.nal_length_size = nal_len
    v.config = List[UInt8](capacity=box.end - box.body)
    for i in range(box.body, box.end):
        v.config.append(b[i])


def _parse_hvcc(b: List[UInt8], box: _Box, mut v: Mp4Video) raises:
    """HEVCDecoderConfigurationRecord (ISO 14496-15 8.3.3.1.2): bounds-checked VPS/SPS/PPS/SEI arrays into Annex-B + raw payload."""
    _need(box, box.body, 23)
    var ver = _u8(b, box.body)
    if ver != 1:
        raise fail(OMX_E_FORMAT, "mp4: unsupported `hvcC` version " + String(ver) + " (corrupt file)")
    var nal_len = (_u8(b, box.body + 21) & 3) + 1
    if nal_len == 3:
        raise fail(OMX_E_FORMAT, "mp4: invalid NAL length size 3 in `hvcC` (corrupt file)")
    var num_arrays = _u8(b, box.body + 22)
    var p = box.body + 23
    for _ in range(num_arrays):
        _need(box, p, 3)
        var num_nalus = _u16(b, p + 1)
        p += 3
        for _ in range(num_nalus):
            _need(box, p, 2)
            var nlen = _u16(b, p)
            p += 2
            if nlen <= 0 or nlen > box.end - p:
                raise fail(OMX_E_FORMAT, "mp4: a NAL unit in `hvcC` runs past its box (corrupt file)")
            _append_annexb_nal(b, p, nlen, v.annexb_config)
            p += nlen
    if v.codec == CODEC_HEVC and len(v.annexb_config) == 0:
        raise fail(OMX_E_FORMAT, "mp4: the `hvcC` box holds no parameter sets for `hvc1` (corrupt file)")
    v.nal_length_size = nal_len
    v.config = List[UInt8](capacity=box.end - box.body)
    for i in range(box.body, box.end):
        v.config.append(b[i])


def sample_to_annexb(addr: Int, size: Int, nal_length_size: Int, mut out: List[UInt8]) raises:
    """Convert a length-prefixed MP4 H.264/HEVC sample at `addr` (`size` bytes) into `00 00 00 01` Annex-B NAL units in `out`."""
    out.clear()
    if size <= 0:
        raise fail(OMX_E_FORMAT, "mp4: an H.264/HEVC sample is empty (corrupt file)")
    var src = ptr_at[Pointer[UInt8, MutAnyOrigin]](addr)
    var pos = 0
    while pos < size:
        if size - pos < nal_length_size:
            raise fail(OMX_E_FORMAT, "mp4: truncated NAL length field in sample (corrupt file)")
        var nal_len: Int
        if nal_length_size == 4:
            nal_len = (Int(src[pos]) << 24) | (Int(src[pos + 1]) << 16) | (Int(src[pos + 2]) << 8) | Int(src[pos + 3])
        elif nal_length_size == 2:
            nal_len = (Int(src[pos]) << 8) | Int(src[pos + 1])
        else:
            nal_len = Int(src[pos])
        pos += nal_length_size
        if nal_len <= 0 or nal_len > size - pos:
            raise fail(OMX_E_FORMAT, "mp4: NAL unit of " + String(nal_len) + " bytes runs past sample of " + String(size) + " bytes (corrupt file)")
        var cur = len(out)
        out.resize(cur + 4 + nal_len, 0)
        out.unsafe_ptr()[cur + 3] = 1
        unsafe_memcpy(dest=out.unsafe_ptr() + cur + 4, src=src + pos, count=nal_len)
        pos += nal_len

