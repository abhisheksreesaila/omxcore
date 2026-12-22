# F-232: the decoder ceiling of a card, raw NVDEC: the first 5,000 pictures of one file are decoded again and again without a pause, none is
# mapped, converted or copied. One session; scripts/bench/robotics/ceiling.py runs several processes at once.
# Usage: nvdec_ceiling <file.mp4>     Prints "ready" once decoding runs, then reads one line "<from> <to>" (unix seconds) and keeps decoding until
# half a second past `to`. Prints: <pictures shown between the two moments> <the first moment> <the second> as they were really read.
# The count is of pictures that left the decoder's queue in a steady state: what is still queued at `from` and at `to` is the same amount.
from std.sys import argv
from std.ffi import external_call
from max.gpu.host import DeviceContext
from omxcore.robot.video.nvdec import VideoDecoder

comptime PICTURES = 5000


def _now() -> Float64:
    var t: List[Int64] = [0, 0]
    _ = external_call["clock_gettime", Int32](Int32(0), t.unsafe_ptr())
    return Float64(t[0]) + Float64(t[1]) / 1e9


struct Loop(Movable):
    """The file's first pictures in a circle, fed one at a time."""
    var d: VideoDecoder
    var n: Int
    var i: Int

    def __init__(out self, var d: VideoDecoder):
        self.n = min(d.video.samples(), PICTURES)
        self.d = d^
        self.i = 0

    def step(mut self) raises:
        if self.i == 0:
            if self.d.video.nal_length_size > 0 and self.d.fed > 0:
                self.d._flush()                              # H.264 / HEVC hold pictures back; AV1 starts again on the same parser
            self.d._seek(0)
        else:
            self.d._feed(self.i, False)
        self.i = (self.i + 1) % self.n

    def shown(self) -> Int:
        return self.d._state()[].shown


def main() raises:
    var ctx = DeviceContext()
    var loop = Loop(VideoDecoder(String(argv()[1]), ctx))
    with ctx.push_context():
        for _ in range(1000):
            loop.step()
        print("ready", flush=True)
        var ask = input().split(" ")
        var start = Float64(String(ask[0]))
        var stop = Float64(String(ask[1]))
        if _now() > start:
            raise Error("the window began before this session was told of it")
        var t = _now()
        while t < start:
            loop.step()
            t = _now()
        var from_t = t
        var before = loop.shown()
        while t < stop:
            loop.step()
            t = _now()
        var count = loop.shown() - before
        var to_t = t
        while t < stop + 0.5:                                # the other sessions' windows end under the same load
            loop.step()
            t = _now()
        print(count, from_t, to_t)
