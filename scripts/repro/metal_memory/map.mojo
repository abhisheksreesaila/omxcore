# F-262: what one copy, and map_to_host, of 14.7 MB cost through MAX on Metal. mojo build --target-accelerator metal:1 map.mojo
from max.gpu.host import DeviceContext
from std.time import perf_counter_ns

def main() raises:
    var ctx = DeviceContext(api="metal")
    var n = 16 * 640 * 480 * 3
    var src = ctx.enqueue_create_host_buffer[DType.uint8](n)
    for q in range(n): src.unsafe_ptr()[q] = 7
    var dst = ctx.enqueue_create_buffer[DType.uint8](n)
    var back = ctx.enqueue_create_host_buffer[DType.uint8](n)
    ctx.synchronize()
    for i in range(5):
        var a = perf_counter_ns()
        ctx.enqueue_copy(dst, src); ctx.synchronize()
        var b = perf_counter_ns()
        ctx.enqueue_copy(back, dst); ctx.synchronize()
        var c = perf_counter_ns()
        with dst.map_to_host() as h:
            var d = perf_counter_ns()
            for q in range(n): h.unsafe_ptr()[q] = UInt8(i + 1)
            var e = perf_counter_ns()
            print("  map", Int(d - c) // 1000, "fill", Int(e - d) // 1000, "map ptr", Int(h.unsafe_ptr()), "dev ptr", Int(dst.unsafe_ptr()))
        var f = perf_counter_ns()
        var back2 = ctx.enqueue_create_host_buffer[DType.uint8](n)
        ctx.enqueue_copy(back2, dst); ctx.synchronize()
        print("up", Int(b - a) // 1000, "down", Int(c - b) // 1000, "map+fill+unmap", Int(f - c) // 1000, "seen", back2.unsafe_ptr()[n - 1])
