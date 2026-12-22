# F-232: the decoder ceiling of a card, raw NVDEC: the first 2,000 pictures of one file are decoded again and again, none is converted or copied (only the last is mapped, so
# the clock stops when the hardware is done). One session; scripts/bench/robotics/ceiling.py runs several processes at once, one a decoder engine.
# Usage: nvdec_ceiling <file.mp4> <start, unix seconds> <seconds>     Prints: <pictures decoded> <start> <end> (unix seconds)
from std.sys import argv
from std.time import sleep
from std.ffi import external_call
from max.gpu.host import DeviceContext
from omxcore.robot.video.nvdec import VideoDecoder, _unmap_all


def _now() -> Float64:
    var t: List[Int64] = [0, 0]
    _ = external_call["clock_gettime", Int32](Int32(0), t.unsafe_ptr())
    return Float64(t[0]) + Float64(t[1]) / 1e9


comptime PICTURES = 2000


def _stretch(mut d: VideoDecoder) raises:
    """Decode the first PICTURES samples in order; the last picture shown is the only one wanted."""
    var n = min(d.video.samples(), PICTURES)
    var last = 0
    for i in range(n):
        if d.video.pts[i] > d.video.pts[last]:
            last = i
    var st = d._state()
    var frame = 3 * d.width() * d.height()
    var out = d.ctx.enqueue_create_buffer[DType.uint8](frame)
    st[].want_pts = [d.video.pts[last]]
    st[].want_slot = [0]
    st[].filled = [False]
    st[].out = Int(out.unsafe_ptr())
    st[].out_len = frame
    st[].frame_w = d.width()
    st[].frame_h = d.height()
    with d.ctx.push_context():
        if d._parser == 0:
            d._new_parser()
        d._seek(0)
        for i in range(1, n):
            d._feed(i, False)
        d._flush()
        if _unmap_all(st) == 0:
            raise Error(st[].err)
    if not st[].filled[0]:
        raise Error("the last picture never came out")
    st[].want_pts = List[Int]()
    st[].want_slot = List[Int]()
    _ = out^


def main() raises:
    var ctx = DeviceContext()
    var d = VideoDecoder(String(argv()[1]), ctx)
    _stretch(d)                                          # the decoder is made, the stretch is in memory
    var start = Float64(String(argv()[2]))
    var seconds = Float64(String(argv()[3]))
    if _now() > start:
        raise Error("not ready at the start time: give the sessions longer to open")
    while _now() < start:
        sleep(0.001)
    var before = d._state()[].decoded
    var t0 = _now()
    while _now() < start + seconds:
        _stretch(d)
    print(d._state()[].decoded - before, t0, _now())
