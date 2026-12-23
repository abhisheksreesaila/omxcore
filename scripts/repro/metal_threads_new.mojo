"""F-280 on Mojo 1.3 / MAX 26.8: threads with a DeviceContext each crash on an Apple GPU (https://github.com/modular/modular/issues/8165).

    mojo build --target-accelerator metal:4 metal_threads_new.mojo -o race && ./race 4 10000
"""
from max.gpu.host import DeviceContext
from max.algorithm import sync_parallelize
from std.sys import argv


def round_trip(value: UInt8) raises -> Bool:
    var ctx = DeviceContext()  # this thread's own
    var src = ctx.enqueue_create_host_buffer[DType.uint8](1 << 20)
    var dev = ctx.enqueue_create_buffer[DType.uint8](1 << 20)
    var dst = ctx.enqueue_create_host_buffer[DType.uint8](1 << 20)
    src.unsafe_ptr()[unsafe_offset=7] = value
    dst.unsafe_ptr()[unsafe_offset=7] = value + 1
    ctx.enqueue_copy(dev, src)
    ctx.enqueue_copy(dst, dev)
    ctx.synchronize()
    var ok = dst.unsafe_ptr()[unsafe_offset=7] == value
    _ = src^  # everything stays alive past synchronize()
    _ = dev^
    _ = dst^
    _ = ctx^
    return ok


def main() raises:
    var threads = Int(atol(argv()[1]))
    var rounds = Int(atol(argv()[2]))
    var wrong = List[Int](length=threads, fill=0)
    var p = wrong.unsafe_ptr()

    def work(t: Int) {imm p, imm threads, imm rounds}:
        for i in range(rounds):
            try:
                if not round_trip(UInt8((i * threads + t) % 251)):
                    p.unsafe_store(t, p[unsafe_offset=t] + 1)
            except e:
                print(e)
                p.unsafe_store(t, p[unsafe_offset=t] + 1)

    sync_parallelize(work, threads)
    var total = 0
    for w in wrong:
        total += w
    print(threads, "threads:", total, "of", threads * rounds, "round trips wrong")
