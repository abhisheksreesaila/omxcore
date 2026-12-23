# F-275: many decoders fed by one thread or several. Each thread steps its own decoders in turn (NVDEC calls, kernel launches and waits of one
# decoder stay on one thread); the pictures must be the same bytes whatever the number of threads.
# Usage: nvdec_threads <video> <height> <width> <frames> <decoders> [rounds]
# Prints a line a round: microseconds a picture with 1, 2, 4 and 8 threads, taken in turn.
from std.sys import argv
from std.time import perf_counter_ns
from std.memory import Pointer, UnsafePointer
from max.gpu.host import DeviceContext, DeviceBuffer
from omxcore.kernels._fpenv import par_n
from omxcore.robot.video.decoder import FrameDecoder
from omxcore.robot.video.plan import want_frames


def run(mut decs: List[FrameDecoder], at: List[Float64], h: Int, w: Int, dst: DeviceBuffer[DType.uint8], ctx: DeviceContext, threads: Int) raises -> Float64:
    var t0 = perf_counter_ns()
    var rows = List[Int]()
    for i in range(len(at)):
        rows.append(i)
    var n = len(decs)
    var one = len(at) * 3 * h * w
    var errs = List[String](length=threads, fill=String())
    var ea = Int(errs.unsafe_ptr())
    var da = Int(decs.unsafe_ptr())
    with ctx.push_context():
        for k in range(n):
            ref nv = decs[k]._n()[]
            nv.start(want_frames(nv.video, at), rows, Int(dst.unsafe_ptr()) + k * one, one, w, h)

    def feed(t: Int) {imm}:
        var work = List[Int]()
        for k in range(t, n, threads):
            work.append(k)
        try:
            with ctx.push_context():
                while len(work) > 0:
                    var k = 0
                    while k < len(work):
                        ref d = (Pointer[FrameDecoder, MutUntrackedOrigin](unsafe_from_address=da) + work[k])[]
                        if d._n()[].step():
                            k += 1
                        else:
                            _ = work.pop(k)
        except e:
            (Pointer[String, MutUntrackedOrigin](unsafe_from_address=ea) + t)[] = String(e)

    if threads == 1:
        feed(0)
    else:
        par_n(feed, threads, threads)
    ctx.synchronize()
    var us = Float64(perf_counter_ns() - t0) / 1e3
    for e in errs:
        if e.byte_length() > 0:
            raise Error(e)
    return us / Float64(n * len(at))


def main() raises:
    var ctx = DeviceContext()
    var h = atol(argv()[2])
    var w = atol(argv()[3])
    var n = atol(argv()[4])
    var k = atol(argv()[5])
    var rounds = atol(argv()[6]) if len(argv()) > 6 else 20
    var bytes = k * n * 3 * h * w
    var dst = ctx.enqueue_create_buffer[DType.uint8](bytes)
    var decs = List[FrameDecoder]()
    for _ in range(k):
        decs.append(FrameDecoder(String(argv()[1]), ctx))
    var at = List[Float64]()
    for i in range(n):
        at.append(Float64(i) * decs[0].duration() / Float64(decs[0].samples()))
    var want = ctx.enqueue_create_host_buffer[DType.uint8](bytes)
    var got = ctx.enqueue_create_host_buffer[DType.uint8](bytes)
    _ = run(decs, at, h, w, dst, ctx, 1)
    ctx.enqueue_copy(want, dst)
    ctx.synchronize()
    print("engines", decs[0]._n()[].engines(), "decoders", k, "pictures each", n, "| us a picture with 1, 2, 4, 8 threads")
    for r in range(rounds):
        var line = String()
        for t in [1, 2, 4, 8]:
            var us = run(decs, at, h, w, dst, ctx, t)
            line += String(Int(us * 10) / 10) + " "
            if r == 0 or r == rounds - 1:
                ctx.enqueue_copy(got, dst)
                ctx.synchronize()
                for b in range(bytes):
                    if want[b] != got[b]:
                        raise Error("byte " + String(b) + " differs with " + String(t) + " threads")
        print(perf_counter_ns() // 1_000_000, line)
    print("same bytes")
