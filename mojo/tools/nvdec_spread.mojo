# F-275: which NVDEC engine each decoder of a process lands on, and whether it stays there. The driver does not say, so two decoders
# are run together: on one engine the pair takes about twice as long as on two.
# Usage: nvdec_spread <video> <height> <width> <frames> <decoders> <how made: turn | together> [rounds]
# `turn`: each decoder is made and used before the next; `together`: all are fed side by side from the start.
# Prints a line a round: a letter a decoder (same letter: same engine), the slowest and fastest pair ratios on each side of the cut,
# and the time of all of them together against one alone.
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer
from omxcore.robot.video.decoder import FrameDecoder
from omxcore.robot.video.plan import want_frames

comptime SAME = 1.5                      # a pair this much slower than one alone shares an engine


def run(mut decs: List[FrameDecoder], ids: List[Int], at: List[Float64], h: Int, w: Int, dst: DeviceBuffer[DType.uint8], ctx: DeviceContext[]) raises -> Float64:
    var t0 = perf_counter_ns()
    var rows = List[Int]()
    for i in range(len(at)):
        rows.append(i)
    var work = ids.copy()
    var one = len(at) * 3 * h * w
    with ctx.push_context():
        for k in range(len(ids)):
            ref nv = decs[ids[k]]._n()[]
            nv.start(want_frames(nv.video, at), rows, Int(dst.unsafe_ptr()) + ids[k] * one, one, w, h)
        while len(work) > 0:
            var k = 0
            while k < len(work):
                if decs[work[k]]._n()[].step():
                    k += 1
                else:
                    _ = work.pop(k)
        ctx.synchronize()
    return Float64(perf_counter_ns() - t0) / 1e6


def best(mut decs: List[FrameDecoder], ids: List[Int], at: List[Float64], h: Int, w: Int, dst: DeviceBuffer[DType.uint8], ctx: DeviceContext[]) raises -> Float64:
    var b = 1e18
    for _ in range(3):
        b = min(b, run(decs, ids, at, h, w, dst, ctx))
    return b


def main() raises:
    var ctx = DeviceContext()
    var h = atol(argv()[2])
    var w = atol(argv()[3])
    var n = atol(argv()[4])
    var k = atol(argv()[5])
    var together = String(argv()[6]) == "together"
    var rounds = atol(argv()[7]) if len(argv()) > 7 else 3
    var dst = ctx.enqueue_create_buffer[DType.uint8](k * n * 3 * h * w)
    var decs = List[FrameDecoder]()
    var all = List[Int]()
    for i in range(k):
        decs.append(FrameDecoder(String(argv()[1]), ctx))
        all.append(i)
    var at = List[Float64]()
    for i in range(n):
        at.append(Float64(i) * decs[0].duration() / Float64(decs[0].samples()))
    if together:
        _ = run(decs, all, at, h, w, dst, ctx)
    else:
        for i in range(k):
            _ = run(decs, [i], at, h, w, dst, ctx)
    print("engines", decs[0]._n()[].engines(), "decoders", k, String(argv()[6]))
    for r in range(rounds):
        var one = best(decs, [0], at, h, w, dst, ctx)
        var firsts: List[Int] = [0]
        var line = String("A")
        var apart = 0.0
        var shared = 1e18
        for i in range(1, k):
            var on = -1
            for e in range(len(firsts)):
                var ratio = best(decs, [firsts[e], i], at, h, w, dst, ctx) / one
                if ratio > SAME:
                    on = e
                    shared = min(shared, ratio)
                    break
                apart = max(apart, ratio)
            if on < 0:
                on = len(firsts)
                firsts.append(i)
            line += chr(ord("A") + on)
        print("round", r, line, "| one alone ms", one, "| pairs apart at most", apart, "sharing at least", shared, "| all together", best(decs, all, at, h, w, dst, ctx) / one)
