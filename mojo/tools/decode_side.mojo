# F-269: frames of many files side by side on several NVDEC sessions (frames_side_by_side).
# Usage: decode_side <list: one line a file: path t t t ...> <height> <width> <engines>:<sessions at most>[:<fewest rows a part>] ...   (engines 0: ask the card)
# Prints per setting the first call, the best of five and a sum over the pixels (the same for every setting).
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from omxcore.robot.errors import fail
from omxcore.robot.video.decoder import FrameDecoder, OpenDecoders, DecoderSource, frames_side_by_side

struct Src(DecoderSource):
    var o: OpenDecoders
    var k: Int
    def __init__(out self, k: Int):
        self.o = OpenDecoders(max(k, 1))
        self.k = k
    def open_decoder(mut self, path: String, ctx: DeviceContext, part: Int = 0) raises -> UnsafePointer[FrameDecoder, MutAnyOrigin]:
        var d = self.o.find(path, part)
        if d:
            return d.value()
        return self.o.keep(path, FrameDecoder(path, ctx), part)
    def nvdec_engines(mut self, d: FrameDecoder) -> Int:
        return self.o.engines(d)
    def decoders_at_once(self, engines: Int) -> Int:
        return self.k
    def size_error(self, path: String, camera: String, have_w: Int, have_h: Int, w: Int, h: Int) -> Error:
        return Error("size")

def main() raises:
    var ctx = DeviceContext()
    var files = List[String]()
    var which = List[Int]()
    var at = List[Float64]()
    with open(String(argv()[1]), "r") as f:
        for line in f.read().split("\n"):
            var p = String(line).split(" ")
            if len(p) < 2:
                continue
            for i in range(1, len(p)):
                which.append(len(files))
                at.append(atof(String(p[i])))
            files.append(String(p[0]))
    var fw = (files^, which^)
    var h = atol(argv()[2])
    var w = atol(argv()[3])
    for a in range(4, len(argv())):
        var pair = String(argv()[a]).split(":")
        var eng = atol(String(pair[0]))
        var part_rows = atol(String(pair[2])) if len(pair) > 2 else 64
        var src = Src(atol(String(pair[1])))
        var first = 0.0
        var best = 1e18
        var sum = 0
        for rep in range(5):
            var t0 = perf_counter_ns()
            var out = ctx.enqueue_create_buffer[DType.uint8](len(at) * 3 * h * w)
            _ = frames_side_by_side(src, fw, at, "cam", h, w, out, ctx, eng, part_rows)
            var ms = Float64(perf_counter_ns() - t0) / 1e6
            if rep == 0:
                first = ms
            best = min(best, ms)
            if rep == 4:
                var host = ctx.enqueue_create_host_buffer[DType.uint8](len(out))
                ctx.enqueue_copy(host, out)
                ctx.synchronize()
                for i in range(0, len(out), 97):
                    sum = (sum * 31 + Int(host[i])) % 1000000007
        print("engines", eng, "limit", src.k, "part rows", part_rows, "first ms", first, "best ms", best, "frames", len(at), "sum", sum)
